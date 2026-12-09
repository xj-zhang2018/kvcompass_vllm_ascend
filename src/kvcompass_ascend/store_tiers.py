"""Read MemCache 1.2 replica states for observed vLLM blocks, outside the scheduler thread."""

import itertools
import logging
import math
import os
import threading
import time
from collections import Counter, OrderedDict
from functools import partial, wraps
from urllib.parse import quote, urlsplit

import httpx

LOG = logging.getLogger(__name__)
READABLE = 1  # MemCache v1.2.x mmc_blob_state.h. ALLOCATED=0, REMOVING=2.


def _endpoint():
    def read(path):
        values = {}
        with open(path, encoding="utf-8") as config:
            for line in config:
                key, sep, value = line.strip().partition("=")
                if sep and key.strip() in {"ock.mmc.meta_service_url", "ock.mmc.meta_service.metrics_url"}:
                    values[key.strip()] = value.strip()
        return values

    local = read(os.environ["MMC_LOCAL_CONFIG_PATH"])
    meta = read(os.environ["MMC_META_CONFIG_PATH"])
    rpc = local.get("ock.mmc.meta_service_url")
    if not rpc or rpc != meta.get("ock.mmc.meta_service_url"):
        raise ValueError("MemCache local and meta configs must refer to the same MetaService RPC endpoint")
    endpoint = urlsplit(meta["ock.mmc.meta_service.metrics_url"])
    if (
        endpoint.scheme not in ("http", "https")
        or not endpoint.hostname
        or endpoint.username
        or endpoint.password
        or endpoint.query
        or endpoint.fragment
        or endpoint.path not in ("", "/")
    ):
        raise ValueError("invalid MemCache HTTP metrics URL")
    return f"{endpoint.scheme}://{endpoint.netloc}/batch_query_keys"


def _readable_media(keys, reply):
    if reply.get("success") is not True or len(reply.get("data", ())) != len(keys):
        raise ValueError("incomplete MemCache batch query")
    result = {}
    for key, row in zip(keys, reply["data"]):
        if row["key"] != key or type(row["valid"]) is not bool:
            raise ValueError("MemCache key or validity mismatch")
        media = set()
        if row["valid"]:
            blobs = row["blobs"]
            if len(blobs) != row["numBlobs"] or row["size"] <= 0:
                raise ValueError("invalid MemCache object description")
            for blob in blobs:
                # A remote HBM replica in the store is not a native NPU prefix hit.
                if type(blob["state"]) is not int:
                    raise ValueError("MemCache blob omits the numeric lifecycle state")
                if blob["state"] == READABLE:
                    label = {"DRAM": "CPU", "SSD": "SSD", "HBM": "STORE_HBM"}.get(blob["medium"])
                    if label:
                        media.add(label)
        result[key] = media
    return result


def query_media(client, endpoint, keys):
    encoded = ",".join(quote(key, safe="@:") for key in keys)
    response = client.get(f"{endpoint}?keys={encoded}")
    response.raise_for_status()
    return _readable_media(keys, response.json())


def _block_media(shards):
    shards = [media & {"CPU", "SSD"} for media in shards]
    if not shards or not all(shards):
        return set()
    common = set.intersection(*shards)
    # If every shard is readable but they span tiers, restoration requires SSD.
    return common or {"SSD"}


def _key_batches(keys, max_length=3600):
    batch, size = [], 0
    for key in keys:
        if "," in key:
            raise ValueError("MemCache batch API cannot encode keys containing a comma")
        encoded = quote(key, safe="@:")
        if len(encoded) > max_length:
            raise ValueError("MemCache store key exceeds HTTP query budget")
        if size + len(encoded) + 1 > max_length and batch:
            yield batch
            batch, size = [], 0
        batch.append(key)
        size += len(encoded) + 1
    if batch:
        yield batch


class StoreTierObserver:
    def __init__(self, registry, keys_for, query, *, limit, period, ttl):
        if limit <= 0 or not (math.isfinite(ttl) and 0 < period < ttl):
            raise ValueError("require positive MMC_MAX_BLOCKS and 0 < MMC_POLL_S < MMC_TTL_S")
        self.registry = registry
        self.close_query = None
        self.keys_for = keys_for
        self.query = query
        self.limit, self.period, self.ttl = limit, period, ttl
        self.deadline = 0.0
        self.published = {}
        self.generation = None
        self.shards = {}
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True, name="kvcompass-mmc-tiers")

    def fresh(self):
        return (
            not self.stop.is_set()
            and self.generation == self.registry.clear_generation
            and time.monotonic() < self.deadline
        )

    def placements(self, group, name):
        """Fresh physical shard histogram. NONE is an unconfirmed shard."""
        with self.registry.lock:
            if not self.fresh():
                return None
            result = self.shards.get((group, name))
            return result.copy() if result is not None else None

    def close(self):
        self.stop.set()

    def refresh(self):
        registry = self.registry
        started = time.monotonic()
        with registry.lock:
            generation = registry.clear_generation
            # Bounded metadata work. An omitted block loses its advisory external claim.
            candidates = list(itertools.islice(reversed(registry.nodes.items()), self.limit))
        by_block = {}
        for ident, node in candidates:
            keys = self.keys_for(node)
            if keys:
                by_block[ident] = (node, keys)
        all_keys = dict.fromkeys(key for _, keys in by_block.values() for key in keys)
        checked = {}
        # Readiness on a cold engine also verifies that the configured MetaService is reachable.
        for batch in _key_batches(all_keys or ("__kvcompass_metadata_health__",)):
            if self.stop.is_set() or time.monotonic() >= started + self.ttl:
                raise TimeoutError("MemCache metadata refresh exceeded TTL")
            checked.update(self.query(batch))
        with registry.lock:
            if self.stop.is_set() or generation != registry.clear_generation:
                self.deadline = 0.0
                return
            if time.monotonic() >= started + self.ttl:
                raise TimeoutError("expired MemCache observation")
            if self.generation != generation:
                self.published = {}
                self.generation = generation
            new, changes, shards = {}, [], {}
            for ident, (node, keys) in by_block.items():
                current = registry.nodes.get(ident)
                if (
                    current is None
                    or current["tokens"] != node["tokens"]
                    or current["parent"] != node["parent"]
                ):
                    continue
                shard_media = [checked[key] for key in keys]
                shards[ident] = dict(Counter("+".join(sorted(m)) if m else "NONE" for m in shard_media))
                media = _block_media(shard_media)
                if media:
                    new[ident] = (node["hash"], media)
                old = self.published.get(ident, (None, set()))[1]
                for medium in sorted(media - old):
                    changes.append(
                        dict(
                            type="BlockStored",
                            group_idx=node["group"],
                            medium=medium,
                            block_hashes=[node["hash"]],
                            parent_block_hash=node["parent"],
                            token_ids=node["tokens"],
                            block_size=len(node["tokens"]),
                        )
                    )
            for ident, (raw, old) in self.published.items():
                for medium in sorted(old - new.get(ident, (None, set()))[1]):
                    changes.append(
                        dict(type="BlockRemoved", group_idx=ident[0], medium=medium, block_hashes=[raw])
                    )
            registry.ingest_tiers(changes)
            self.shards = shards
            self.published = new
            self.deadline = started + self.ttl

    def _run(self):
        last_error = ""
        while not self.stop.is_set():
            try:
                self.refresh()
                last_error = ""
            except Exception as exc:
                self.deadline = 0.0
                # Do not log the HTTP request URL (it contains cache keys).
                error = type(exc).__name__
                if error != last_error:
                    LOG.warning("MemCache tier metadata unavailable (%s)", error)
                    last_error = error
            self.stop.wait(self.period)
        if self.close_query:
            self.close_query()


def connector_keys(pool, groups, unit, get_block_hashes, replace_key_field, node, checkpoints=None):
    raw, group = node["hash"], node["group"]
    size = groups[group]["block_size"]
    if not isinstance(raw, bytes):
        return []
    if len(raw) == 32 * (size // unit):
        # vLLM v0.23 concatenates the native SHA256 units. AscendStore rehashes them.
        units = [raw[i : i + 32] for i in range(0, len(raw), 32)]
    elif len(raw) == 32 and size > unit and groups[group]["kind"] == "mamba" and checkpoints is not None:
        # Partial checkpoint events carry only the final hash unit. Resolve
        # the exact aligned group from the original request's own block hashes.
        units = checkpoints.get((size, raw))
        if not units:
            return []
    else:
        return []
    storage_hash = get_block_hashes(units, size, unit)[0]
    keys = pool._generate_store_query_keys([storage_hash], kv_cache_group_id=group)[0]
    if groups[group]["kind"] == "mamba" and pool.put_step > 1:
        # Aligned-state groups have one shard for *every* TP rank, even in GQA/MLA.
        keys = [
            replace_key_field(key, "head_or_tp_rank", tp)
            for key in keys
            if "@head_or_tp_rank:0@" in key
            for tp in range(pool.tp_size)
        ]
    return keys


def observe_checkpoint_hashes(pool, groups, unit, limit):
    strides = {
        g["block_size"] // unit for g in groups.values() if g["kind"] == "mamba" and g["block_size"] > unit
    }
    table = OrderedDict()
    if not strides:
        return table
    original = pool.get_num_new_matched_tokens

    @wraps(original)
    def observe(request, num_computed_tokens):
        result = original(request, num_computed_tokens)
        try:
            # Bounded immutable hash references only. The observer never retains a request.
            hashes = request.block_hashes
            prompt_units = min(len(hashes), len(request.prompt_token_ids) // unit)
            for stride in strides:
                stop = min(prompt_units // stride, limit) * stride
                for end in range(stride, stop + 1, stride):
                    key = (stride * unit, hashes[end - 1])
                    if key in table:
                        table.move_to_end(key)
                    else:
                        table[key] = tuple(hashes[end - stride : end])
                        if len(table) > limit:
                            table.popitem(last=False)
        except Exception as exc:
            # Never fail a dispatched request because diagnostics cannot describe a block.
            LOG.warning("Unavailable KV checkpoint hash units (%s)", type(exc).__name__)
        return result

    pool.get_num_new_matched_tokens = observe
    return table


def install_store_tier_observer(scheduler, registry):
    from vllm import envs
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.config_data import get_block_hashes
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker

    pool = scheduler.connector.connector_scheduler
    geometry = registry.contract["geometry"]
    unit = geometry["hash_block_size"]
    groups = {g["group_idx"]: g for g in registry.contract["groups"]}
    if (
        envs.VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES
        or pool.use_compress
        or pool.pcp_size != 1
        or pool.dcp_size != 1
        or pool.hash_block_size != unit
        or set(pool.kv_cache_group_ids) != set(groups)
        or scheduler.vllm_config.cache_config.prefix_caching_hash_algo not in ("sha256", "sha256_cbor")
    ):
        raise ValueError(
            "MemCache tier observations require full SHA256 event hashes, uncompressed groups and CP=1"
        )
    if any(
        pool.grouped_block_size[g] != row["block_size"] or row["block_size"] % unit
        for g, row in groups.items()
    ):
        raise ValueError("MemCache and native cache group geometry differ")
    endpoint = _endpoint()
    limit = int(os.getenv("KVCOMPASS_MMC_MAX_BLOCKS", "1024"))
    checkpoints = observe_checkpoint_hashes(pool, groups, unit, limit)

    def keys_for(node):
        return connector_keys(
            pool, groups, unit, get_block_hashes, KVPoolWorker._replace_key_field, node, checkpoints
        )

    timeout = 1.0
    client = httpx.Client(timeout=timeout, trust_env=False)

    observer = StoreTierObserver(
        registry,
        keys_for,
        partial(query_media, client, endpoint),
        limit=limit,
        period=float(os.getenv("KVCOMPASS_MMC_POLL_S", "2")),
        ttl=float(os.getenv("KVCOMPASS_MMC_TTL_S", "10")),
    )
    observer.close_query = client.close
    observer.thread.start()
    return observer
