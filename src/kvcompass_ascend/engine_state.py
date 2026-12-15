"""Loopback-only, epoch-scoped engine metadata. No NPU reads, cache allocation or inferred tokens."""

import copy
import hashlib
import json
import threading
import time
import uuid
from collections import OrderedDict, deque
from itertools import islice

import msgpack
import zmq

from .events import hash_id
from .index import token_bytes
from .store_media import LOCAL, media_scope

SCHEMA = "kvcompass-engine-state-v1"
LAYOUT_SCHEMA = "engine-layout-v2"
MAX_MESSAGE = 16 * 1024 * 1024
ANCESTOR_BATCH = 64


def validate_replacement(replacement):
    if not isinstance(replacement, dict) or set(replacement) != {"policy", "protected_fraction"}:
        raise ValueError("invalid cache replacement contract")
    policy, fraction = replacement["policy"], replacement["protected_fraction"]
    if policy == "native" and fraction is None:
        return
    if policy != "reuse_priority" or type(fraction) not in (int, float) or not 0 < fraction <= 0.5:
        raise ValueError("invalid cache replacement policy or protected fraction")


def layout_contract(layout):
    offload = layout.get("engine_state_offload", False)
    if type(offload) is not bool:
        raise ValueError("engine_state_offload layout flag must be boolean")
    tiers = layout.get("ssd_enabled", False)
    if type(tiers) is not bool or (tiers and not offload):
        raise ValueError("storage tier evidence requires offload EngineState")
    native = layout.get("native_hbm", False)
    if type(native) is not bool or (native and offload):
        raise ValueError("native HBM layout cannot have a connector")
    granularity = layout.get("cache_transfer_granularity")
    if tiers and (type(granularity) is not int or granularity <= 0):
        raise ValueError("tier observer requires native cache transfer granularity")
    if "store_hbm_prefix_alignment" in layout and (
        type(layout["store_hbm_prefix_alignment"]) is not int
        or layout["store_hbm_prefix_alignment"] <= 0
        or type(layout.get("store_use_eagle")) is not bool
    ):
        raise ValueError("invalid AscendStore HBM alignment or EAGLE setting")
    groups = []
    seen = set()
    for group in layout["groups"]:
        index, kind, block = group["group_idx"], group["kind"], group["block_size"]
        if (
            type(index) is not int
            or index < 0
            or index in seen
            or kind not in ("full_attention", "mamba")
            or type(block) is not int
            or block <= 0
        ):
            raise ValueError("unsupported or duplicate cache group")
        seen.add(index)
        groups.append(
            {
                k: copy.deepcopy(group.get(k))
                for k in (
                    "group_idx",
                    "kind",
                    "block_size",
                    "layers",
                    "page_size_bytes",
                    "dtype",
                    "state_dtypes",
                    "state_content_size_bytes",
                    "prefill_checkpoint_alignment",
                    "num_prefill_checkpoint_blocks",
                )
            }
        )
    if "store_key_prefixes" in layout:
        prefixes = layout["store_key_prefixes"]
        if not offload or not isinstance(prefixes, dict) or set(prefixes) != {str(g) for g in seen}:
            raise ValueError("calibration requires every physical group in the store key contract")
        for keys in prefixes.values():
            if (
                not isinstance(keys, list)
                or not keys
                or not all(isinstance(k, str) and k.endswith("@") for k in keys)
                or len(keys) != len(set(keys))
            ):
                raise ValueError("invalid physical shard prefixes in store key contract")
    if tiers or native:
        eagle_ids = layout.get("eagle_full_group_ids")
        full_ids = {g["group_idx"] for g in groups if g["kind"] == "full_attention"}
        if not isinstance(eagle_ids, list) or any(type(i) is not int or i not in full_ids for i in eagle_ids):
            raise ValueError("tier observer requires verified EAGLE full attention groups")
    if not groups or not layout.get("enable_prefix_caching"):
        raise ValueError("engine state requires prefix caching and known groups")
    geometry = layout["cache_geometry"]
    for key in ("hash_block_size", "scheduler_block_size", "hit_alignment_tokens"):
        if type(geometry.get(key)) is not int or geometry[key] <= 0:
            raise ValueError("missing actual cache geometry")
    replacement = layout.get("cache_replacement")
    if not isinstance(replacement, dict) or replacement.get("policy") not in ("native", "reuse_priority"):
        raise ValueError("missing actual cache replacement policy")
    policy = replacement["policy"]
    if replacement.get("enabled") is not (policy == "reuse_priority"):
        raise ValueError("cache replacement policy differs from enabled state")
    replacement = dict(
        policy=policy,
        protected_fraction=replacement.get("protected_fraction") if policy == "reuse_priority" else None,
    )
    validate_replacement(replacement)
    return dict(
        schema=LAYOUT_SCHEMA,
        groups=sorted(groups, key=lambda g: g["group_idx"]),
        geometry={
            k: geometry[k] for k in ("hash_block_size", "scheduler_block_size", "hit_alignment_tokens")
        },
        mamba_cache_mode=layout.get("mamba_cache_mode"),
        enable_prefix_caching=True,
        model_identity=copy.deepcopy(layout.get("model_identity")),
        runtime_limits=copy.deepcopy(layout.get("runtime_limits")),
        pool_blocks=layout.get("capacity", {}).get("num_blocks"),
        retention={
            key: layout.get("checkpoint_retention", {}).get(key)
            for key in (
                "mode",
                "contract_revision",
                "configured_interval",
                "resolved_interval",
                "effective_after",
            )
        },
        replacement=replacement,
        # mp can rewrite EngineCore's data_parallel_size to one. It is not a global count.
        workers=layout.get("global_dp_size"),
        tensor_parallel_size=layout.get("tp_size"),
        **({"vllm_abi": layout["vllm_abi"]} if layout.get("vllm_abi") else {}),
        **({"engine_state_offload": True} if offload else {}),
        **(dict(native_hbm=True, eagle_full_group_ids=sorted(set(eagle_ids))) if native else {}),
        **(
            {"store_checkpoint_split": copy.deepcopy(layout["store_checkpoint_split"])}
            if "store_checkpoint_split" in layout
            else {}
        ),
        **({"store_key_prefixes": copy.deepcopy(prefixes)} if "store_key_prefixes" in layout else {}),
        **(
            dict(
                ssd_enabled=True,
                cache_transfer_granularity=granularity,
                eagle_full_group_ids=sorted(set(eagle_ids)),
                **(
                    {
                        "store_hbm_prefix_alignment": layout["store_hbm_prefix_alignment"],
                        "store_use_eagle": layout["store_use_eagle"],
                    }
                    if "store_hbm_prefix_alignment" in layout
                    else {}
                ),
            )
            if tiers
            else {}
        ),
    )


def contract_digest(contract):
    return hashlib.sha256(json.dumps(contract, sort_keys=True, allow_nan=False).encode()).hexdigest()


class LayoutContractMismatch(ValueError):
    """A live EngineCore contract cannot be used by this configuration."""


def contract_difference(expected, actual):
    """First mismatched field and scalar values, without dumping a large key directory."""
    path = "contract"
    missing = object()
    while True:
        if isinstance(expected, dict) and isinstance(actual, dict):
            key = next(
                k
                for k in sorted(expected.keys() | actual.keys())
                if expected.get(k, missing) != actual.get(k, missing)
            )
            path += "." + str(key)
            expected, actual = expected.get(key, missing), actual.get(key, missing)
        elif isinstance(expected, list) and isinstance(actual, list):
            if len(expected) != len(actual):
                return f"{path}.length: expected={len(expected)}, actual={len(actual)}"
            i = next(i for i, (left, right) in enumerate(zip(expected, actual)) if left != right)
            path += f"[{i}]"
            expected, actual = expected[i], actual[i]
        else:

            def short(value):
                if value is missing:
                    return "<missing>"
                if isinstance(value, (list, dict)):
                    return f"<{type(value).__name__} length={len(value)}>"
                return repr(value)[:128]

            return f"{path}: expected={short(expected)}, actual={short(actual)}"


def reported_contract_errors(status):
    return [
        row["state_error"]
        for row in status.get("discovery", {}).get("ranks", [])
        if row.get("state_error_kind") == "contract_mismatch" and row.get("state_error")
    ]


def validate_contract(contract, cfg):
    if isinstance(contract, dict) and contract.get("schema") == "engine-layout-v1":
        raise ValueError("engine-layout-v1 omits actual replacement settings; regenerate from rank layouts")
    if not isinstance(contract, dict) or contract.get("schema") != LAYOUT_SCHEMA:
        raise ValueError("invalid engine layout contract")
    if contract.get("engine_state_offload", False) is not cfg.engine_state_offload:
        raise ValueError("engine_state_offload contract differs from configuration")
    if contract.get("ssd_enabled", False) is not cfg.ssd_enabled:
        raise ValueError("storage tier observer differs from configuration")
    native = contract.get("native_hbm", False)
    if type(native) is not bool or (
        native
        and (
            not cfg.engine_state_enabled
            or cfg.engine_state_offload
            or cfg.cpu_enabled
            or cfg.migration_enabled
            or cfg.index_backend != "exact"
            or cfg.hbm_load_mode != "off"
        )
    ):
        raise ValueError("native HBM requires standalone exact EngineState without external tiers")
    if "store_checkpoint_split" in contract:
        split = contract["store_checkpoint_split"]
        if (
            not cfg.engine_state_offload
            or not isinstance(split, dict)
            or set(split) != {"transfer_granularity", "tail_tokens"}
            or any(type(v) is not int or v <= 0 for v in split.values())
            or (
                cfg.ssd_enabled
                and split["transfer_granularity"] != contract.get("cache_transfer_granularity")
            )
        ):
            raise ValueError("invalid AscendStore Mamba checkpoint split contract")
    if cfg.ssd_enabled:
        granularity = contract.get("cache_transfer_granularity")
        if type(granularity) is not int or granularity <= 0:
            raise ValueError("tier observer contract lacks native transfer granularity")
        alignment = contract.get("store_hbm_prefix_alignment", 1)
        if type(alignment) is not int or alignment <= 0:
            raise ValueError("invalid scheduler alignment for local hits passed to AscendStore")
        if "store_hbm_prefix_alignment" in contract and type(contract.get("store_use_eagle")) is not bool:
            raise ValueError("invalid AscendStore EAGLE setting")
    validate_replacement(contract.get("replacement"))
    modes = {}
    for group in contract.get("groups", []):
        index = group.get("group_idx")
        if type(index) is not int or index < 0 or index in modes:
            raise ValueError("duplicate or invalid contracted group")
        if group.get("kind") not in ("full_attention", "mamba"):
            raise ValueError("unsupported contracted group")
        if type(group.get("block_size")) is not int or group["block_size"] <= 0:
            raise ValueError("invalid actual group block size")
        modes[index] = "full" if group["kind"] == "full_attention" else "checkpoint"
    if cfg.ssd_enabled or native:
        eagle_ids = contract.get("eagle_full_group_ids")
        if not isinstance(eagle_ids, list) or any(
            type(i) is not int or modes.get(i) != "full" for i in eagle_ids
        ):
            raise ValueError("invalid EAGLE groups in tier observer contract")
    if modes != cfg.group_modes:
        raise ValueError("actual required cache groups differ from configuration")
    if not contract.get("enable_prefix_caching"):
        raise ValueError("actual engine prefix cache disabled")
    geometry = contract.get("geometry", {})
    if any(
        type(geometry.get(key)) is not int or geometry[key] <= 0
        for key in ("hash_block_size", "scheduler_block_size", "hit_alignment_tokens")
    ):
        raise ValueError("invalid actual geometry")
    workers = contract.get("workers")
    if workers is not None and (type(workers) is not int or workers != cfg.workers):
        raise ValueError("engine DP topology differs")
    if "checkpoint" in modes.values() and contract.get("mamba_cache_mode") != "align":
        raise ValueError("hybrid state requires align mode")
    contract_digest(contract)


class EngineRegistry:
    """Descriptors retained while resident states need them; bounded revision log and snapshot leases."""

    def __init__(
        self,
        layout,
        *,
        max_nodes=262144,
        log_bytes=32 * 1024 * 1024,
        log_entries=8192,
        max_token_ids=8 * 1024 * 1024,
    ):
        self.layout = copy.deepcopy(layout)
        self.contract = layout_contract(layout)
        self.local_scope = media_scope() if self.contract.get("native_hbm") else {}
        if self.contract.get("native_hbm") and self.local_scope.get("store_media_mode") != LOCAL:
            raise ValueError("native HBM requires the local HBM configuration receipt")
        self.epoch = layout["engine_epoch"]
        self.rank = layout["rank"]
        self.max_nodes, self.log_bytes, self.log_entries = max_nodes, log_bytes, log_entries
        self.nodes, self.log, self.leases = {}, deque(), OrderedDict()
        self.revision, self.log_size = 0, 0
        self.error = None
        self.tier_observer = None
        self.clear_generation = 0
        self.removals_since_compact = 0
        self.token_ids, self.max_token_ids = 0, max_token_ids
        self.progress = {"available": False, "reason": "not yet sampled"}
        self.lock = threading.RLock()

    def fail(self, exc):
        with self.lock:
            self.error = type(exc).__name__ + ": " + str(exc)

    def _apply(self, event):
        kind = event.get("type")
        if kind == "AllBlocksCleared":
            self.clear_generation += 1
            self.nodes.clear()
            self.token_ids = 0
            return
        group, medium = event.get("group_idx"), event.get("medium")
        if group not in {g["group_idx"] for g in self.contract["groups"]}:
            raise ValueError("event cache group outside actual layout")
        if kind == "BlockRemoved":
            for raw in event["block_hashes"]:
                key = (group, hash_id(raw))
                if key in self.nodes:
                    node = self.nodes[key]
                    self.nodes[key] = {**node, "media": [m for m in node["media"] if m != medium]}
            return
        if kind != "BlockStored":
            raise ValueError("unsupported engine cache event")
        if (
            event.get("lora_id") not in (None, 0)
            or event.get("lora_name")
            or any(event.get("extra_keys") or [])
        ):
            return
        hashes, tokens, block = event["block_hashes"], event["token_ids"], event["block_size"]
        if type(block) is not int or block <= 0 or len(tokens) != block * len(hashes):
            raise ValueError("invalid normalized cache range")
        token_bytes(tokens)
        parent = event.get("parent_block_hash")
        for index, raw in enumerate(hashes):
            key = (group, hash_id(raw))
            if key[1] is None or key[1] == hash_id(parent):
                raise ValueError("invalid engine hash chain")
            node = dict(
                group=group,
                hash=raw,
                parent=parent,
                tokens=tuple(tokens[index * block : (index + 1) * block]),
                media=[medium],
            )
            old = self.nodes.get(key)
            if old and any(old[k] != node[k] for k in ("parent", "tokens")):
                raise ValueError("ambiguous engine descriptor")
            if old:
                node["tokens"] = old["tokens"]
                node["media"] = sorted(set(old["media"]) | {medium})
            else:
                self.token_ids += len(node["tokens"])
            self.nodes[key] = node
            parent = raw

    def compact(self):
        """Keep nonresident ancestors; never reconstruct a token sequence from a hash."""
        by_hash = {}
        for key, node in self.nodes.items():
            by_hash.setdefault(key[1], []).append(node)
        needed = {key[1] for key, node in self.nodes.items() if node["media"]}
        pending = list(needed)
        while pending:
            for node in by_hash.get(pending.pop(), ()):
                parent = hash_id(node["parent"])
                if parent is not None and parent not in needed:
                    needed.add(parent)
                    pending.append(parent)
        self.nodes = {key: node for key, node in self.nodes.items() if key[1] in needed}
        self.token_ids = sum(len(node["tokens"]) for node in self.nodes.values())

    def ingest(self, events):
        # Native queues can include connector notifications unrelated to local admission.
        # Filter before journaling as snapshots and incremental clients must agree.
        self._ingest(
            [
                event
                for event in events
                if (event["type"] == "AllBlocksCleared" or event.get("medium") == "GPU")
                and event.get("locality") != "REMOTE"
                and not event.get("ownership")
            ]
        )

    def ingest_tiers(self, events):
        """Only the verified MemCache reader publishes external tier observations."""
        if not self.contract.get("ssd_enabled") or any(
            event.get("medium") not in ("CPU", "SSD")
            or event.get("type") not in ("BlockStored", "BlockRemoved")
            for event in events
        ):
            raise ValueError("unexpected external tier observation")
        self._ingest(events)

    def _ingest(self, events):
        if not events:
            return
        with self.lock:
            if self.error:
                return
            try:
                for event in events:
                    self._apply(event)
                self.removals_since_compact += sum(
                    len(e["block_hashes"]) for e in events if e["type"] == "BlockRemoved"
                )
                if (
                    len(self.nodes) > self.max_nodes
                    or self.token_ids > self.max_token_ids
                    or self.removals_since_compact >= max(256, len(self.nodes) // 4)
                ):
                    self.compact()
                    self.removals_since_compact = 0
                if len(self.nodes) > self.max_nodes:
                    raise ValueError("resident descriptor capacity exceeded")
                if self.token_ids > self.max_token_ids:
                    raise ValueError("resident descriptor token budget exceeded")
                batch, size = [], 0
                for event in self.fragments(events):
                    event_size = len(msgpack.packb(event, use_bin_type=True))
                    if batch and size + event_size > 1024 * 1024:
                        self.append_log(batch)
                        batch, size = [], 0
                    batch.append(event)
                    size += event_size
                if batch:
                    self.append_log(batch)
                while self.log and (len(self.log) > self.log_entries or self.log_size > self.log_bytes):
                    self.log_size -= len(self.log.popleft()[1])
            except Exception as exc:
                self.fail(exc)

    def append_log(self, events):
        packed = msgpack.packb(events, use_bin_type=True)
        self.revision += 1
        self.log.append((self.revision, packed))
        self.log_size += len(packed)

    @staticmethod
    def fragments(events):
        for event in events:
            if event["type"] != "BlockStored":
                yield event
                continue
            parent, size = event.get("parent_block_hash"), event["block_size"]
            for index, raw in enumerate(event["block_hashes"]):
                extra = event.get("extra_keys")
                yield {
                    **event,
                    "block_hashes": [raw],
                    "parent_block_hash": parent,
                    "token_ids": event["token_ids"][index * size : (index + 1) * size],
                    "extra_keys": extra[index : index + 1] if extra else None,
                }
                parent = raw

    def request(self, body):
        response = self._capture(body)
        if "updates" in response:
            # The log owns immutable bytes and progress is published by replacement.
            # Expensive decoding must not hold the scheduler's admission lock.
            response["updates"] = [
                [revision, msgpack.unpackb(packed, raw=False)] for revision, packed in response["updates"]
            ]
        return response

    def _capture(self, body):
        with self.lock:
            now = time.monotonic()
            self.leases = OrderedDict((k, v) for k, v in self.leases.items() if now - v["time"] < 15)
            result = dict(
                schema=SCHEMA,
                rank=self.rank,
                engine_epoch=self.epoch,
                revision=self.revision,
                error=self.error,
                coverage="complete" if not self.error else "unavailable",
                registry=dict(
                    descriptors=len(self.nodes),
                    token_ids=self.token_ids,
                    token_budget=self.max_token_ids,
                    revision_log_bytes=self.log_size,
                    revision_log_entries=len(self.log),
                    snapshot_leases=len(self.leases),
                ),
            )
            if self.contract.get("ssd_enabled") and (
                self.tier_observer is None or not self.tier_observer.fresh()
            ):
                return {**result, "coverage": "unavailable", "error": self.error or "tier_evidence_stale"}
            if self.contract.get("ssd_enabled"):
                # EngineCore and the API share the same host monotonic clock.
                result["tier_valid_until"] = self.tier_observer.deadline
                result["store_identity"] = getattr(self.tier_observer, "store_identity", None)
                ttl = getattr(self.tier_observer, "ttl", None)
                result["tier_observed_at"] = self.tier_observer.deadline - ttl if ttl else 0.0
                if hasattr(self.tier_observer, "stats"):
                    result["registry"]["tier_refresh"] = self.tier_observer.stats()
                result["registry"].update(
                    tier_observation_limit=self.tier_observer.limit,
                    tier_blocks_queried=len(self.tier_observer.shards),
                    tier_blocks_readable=len(self.tier_observer.published),
                )
            if body.get("epoch") not in (None, self.epoch):
                return {**result, "error": "epoch_changed"}
            kind = body.get("op")
            if kind == "placement" and self.contract.get("ssd_enabled"):
                group, raw = body.get("group"), body.get("hash")
                if type(group) is not int or not isinstance(raw, bytes) or not raw:
                    return {**result, "error": "expected_group_and_binary_block_hash"}
                name = hash_id(raw)
                node = self.nodes.get((group, name))
                return {
                    **result,
                    "observed": node is not None,
                    "local_hbm": node is not None and "GPU" in node["media"],
                    "external_shard_media": self.tier_observer.placements(group, name),
                }
            if kind == "hello":
                return {
                    **result,
                    **self.local_scope,
                    **getattr(self.tier_observer, "media_scope", {}),
                    "execution": self.layout.get("execution"),
                    "contract": self.contract,
                    "contract_sha256": contract_digest(self.contract),
                }
            if kind == "snapshot":
                self.compact()
                token = uuid.uuid4().hex
                self.leases[token] = dict(time=now, revision=self.revision, nodes=list(self.nodes.values()))
                while len(self.leases) > 4:
                    self.leases.popitem(last=False)
                return {**result, "snapshot_id": token, "nodes": len(self.nodes)}
            if kind == "page":
                lease = self.leases.get(body.get("snapshot_id"))
                offset = body.get("offset", 0)
                if lease is None or type(offset) is not int or not 0 <= offset <= len(lease["nodes"]):
                    return {**result, "error": "snapshot_expired_or_invalid"}
                rows = lease["nodes"][offset : offset + 64]
                return {
                    **result,
                    "snapshot_revision": lease["revision"],
                    "nodes": rows,
                    "next_offset": offset + len(rows),
                    "done": offset + len(rows) == len(lease["nodes"]),
                }
            if kind == "poll":
                after = body.get("after")
                if type(after) is not int or not 0 <= after <= self.revision:
                    return {**result, "error": "invalid_revision"}
                if after < self.revision and (not self.log or self.log[0][0] > after + 1):
                    return {**result, "error": "revision_gap"}
                rows, size = [], 0
                # Usually no new events, or a short tail of the ring. Walk backwards
                # from the newest revision only as far as the requested window.
                pending = self.revision - after
                if pending:
                    window = self.log
                    if pending <= 128:
                        window = reversed(list(islice(reversed(self.log), pending)))
                    for revision, packed in window:
                        if revision <= after:
                            continue
                        if rows and size + len(packed) > 2 * 1024 * 1024:
                            break
                        rows.append((revision, packed))
                        size += len(packed)
                        if len(rows) == 128:
                            break
                caught_up = not rows or rows[-1][0] == self.revision
                if caught_up and "ancestor_hashes" in body:
                    names = body["ancestor_hashes"]
                    if (
                        not (self.contract.get("ssd_enabled") or self.local_scope)
                        or not isinstance(names, list)
                        or not 0 < len(names) <= ANCESTOR_BATCH
                        or not all(isinstance(name, str) for name in names)
                    ):
                        return {**result, "error": "invalid_ancestor_query"}
                    # Same lock, epoch and revision as the update watermark.
                    # Only recover evicted descriptors. Residency must always
                    # come through ordinary admissions and tier observations.
                    result["ancestors"] = [
                        node
                        for name in names
                        for group in self.contract["groups"]
                        if (node := self.nodes.get((group["group_idx"], name))) and not node["media"]
                    ]
                return {
                    **result,
                    "updates": rows,
                    "caught_up": caught_up,
                    "progress": self.progress,
                }
            if kind == "measure_receive" and hasattr(self, "measure_receive"):
                # The isolated calibration service publishes one detached receipt by
                # replacement. Never read scheduler objects in the state server.
                row = self.measure_receive
                if body.get("epoch") != self.epoch or not body.get("request_id"):
                    return {**result, "error": "missing_receive_identity"}
                if row is not None:
                    if row["request_id"] != body["request_id"] or row["generation"] != self.clear_generation:
                        return {**result, "error": "stale_or_unrelated_receive"}
                    if row.get("error"):
                        return {**result, "error": row["error"]}
                return {**result, "receive": row}
            return {**result, "error": "unsupported_operation"}


class EngineStateServer:
    """Thread reads immutable host metadata, never scheduler objects or device tensors."""

    def __init__(self, registry, port):
        self.registry, self.port = registry, port
        self.stop_event, self.ready = threading.Event(), threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._serve, name="kvcompass-engine-state", daemon=True)

    def start(self):
        self.thread.start()
        if not self.ready.wait(3) or self.error:
            raise RuntimeError("engine state server failed: " + str(self.error))

    def _serve(self):
        context = zmq.Context()
        socket = context.socket(zmq.REP)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.MAXMSGSIZE, MAX_MESSAGE)
        socket.setsockopt(zmq.SNDTIMEO, 1000)
        try:
            socket.bind(f"tcp://127.0.0.1:{self.port}")
            self.ready.set()
            while not self.stop_event.is_set():
                if not socket.poll(100):
                    continue
                try:
                    body = msgpack.unpackb(socket.recv(), raw=False)
                    if not isinstance(body, dict):
                        raise ValueError("request must be a map")
                    result = msgpack.packb(self.registry.request(body), use_bin_type=True)
                    if len(result) > MAX_MESSAGE:
                        raise ValueError("state response exceeds limit")
                except Exception as exc:
                    result = msgpack.packb({"error": type(exc).__name__ + ": " + str(exc)}, use_bin_type=True)
                socket.send(result)
        except Exception as exc:
            self.error = str(exc)
            self.ready.set()
        finally:
            socket.close()
            context.destroy(linger=0)

    def close(self):
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=2)
