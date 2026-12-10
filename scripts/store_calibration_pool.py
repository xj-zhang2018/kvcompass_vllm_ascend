"""Prepare per-prompt MemCache 1.3 fixtures on an isolated calibration pool."""

import argparse
import asyncio
import hashlib
import json
import math
import re
import time
from collections import defaultdict, deque
from pathlib import Path
from types import SimpleNamespace

import httpx
from probe_cache_locality import complete

from kvcompass_ascend.config import Config
from kvcompass_ascend.engine_subscriber import StateClient
from kvcompass_ascend.index import token_bytes
from kvcompass_ascend.store_tiers import _endpoint, _key_batches, query_media

STORE_KEY = re.compile(
    r"(?P<model>.+)@dcp:0@head_or_tp_rank:\d+@pp_rank:\d+@group:(?P<group>\d+)"
    r"@cache_role:kv@cache_family:[^@]+@(?P<hash>[a-f0-9]{64})"
)
COUNTERS = ("get_hit_dram", "get_hit_ssd", "rewarm", "rewarm_fail")


class StorePool:
    def __init__(self):
        self.endpoint = _endpoint()
        self.base = self.endpoint.rsplit("/", 1)[0]
        self.client = httpx.Client(timeout=30, trust_env=False)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.client.close()

    def text(self, path):
        reply = self.client.get(self.base + path)
        reply.raise_for_status()
        if "application/json" in reply.headers.get("content-type", "") or reply.text.lstrip().startswith("{"):
            raise ValueError(f"MemCache returned an error instead of text at {path}")
        return reply.text

    def all_keys(self):
        return set(self.text("/get_all_keys").splitlines())

    def counters(self):
        fields = dict(re.findall(r"(?:^|\s)(\w+)=(\d+)(?=\s|$)", self.text("/metrics/summary")))
        if not fields.keys() >= set(COUNTERS):
            raise ValueError("MemCache 1.3 /metrics/summary omits get/rewarm counters")
        return {name: int(fields[name]) for name in COUNTERS}

    def media(self, keys):
        result = {}
        for batch in _key_batches(keys):
            evidence = query_media(self.client, self.endpoint, batch)
            for key, media in evidence.items():
                result[key] = {{"CPU": "DRAM", "STORE_HBM": "HBM", "SSD": "SSD"}[m] for m in media}
        return result

    def move(self, keys, tier):
        path = "/memory/evict" if tier == "ssd" else "/memory/prefetch"
        for batch in _key_batches(keys):
            body = {"chunk_hashes": batch}
            if tier == "ssd":
                # Omitting locations is a global delete, not a DRAM-to-SSD transfer.
                body["locations"] = ["LocalCPUBackend"]
            reply = self.client.post(self.base + path, json=body)
            reply.raise_for_status()
            expected = "success" if tier == "ssd" else "prefetch_started"
            if reply.json().get("status") != expected:
                raise ValueError(f"MemCache {path} did not acknowledge the fixture operation")


async def snapshot_with_epoch(cfg, rank):
    client = StateClient(cfg, rank)
    try:
        hello = await client.call({"op": "hello"})
        epoch = hello["engine_epoch"]
        snap = await client.call({"op": "snapshot", "epoch": epoch})
        nodes = []
        while len(nodes) < snap["nodes"]:
            page = await client.call(
                dict(op="page", epoch=epoch, snapshot_id=snap["snapshot_id"], offset=len(nodes))
            )
            if page["snapshot_revision"] != snap["revision"] or not page["nodes"]:
                raise ValueError("inconsistent live EngineState snapshot")
            nodes.extend(page["nodes"])
        return epoch, hello["contract"], nodes
    finally:
        client.close()


def prefix_ownership(contract, nodes, tokens):
    """Prove terminal hashes from the live token sequence, across cache groups."""
    model = contract["model_identity"]["model"].rstrip("/").split("/")[-1]
    groups = {g["group_idx"]: g["block_size"] for g in contract["groups"]}
    by_parent = defaultdict(list)
    for node in nodes:
        by_parent[node["parent"]].append(node)
    ends = {}
    queue = deque([(None, 0)])
    while queue:
        parent, start = queue.popleft()
        for node in by_parent.pop(parent, ()):
            raw, segment = node["hash"], node["tokens"]
            end = start + len(segment)
            if not isinstance(raw, bytes) or len(raw) != 32 or not segment or segment != tokens[start:end]:
                continue
            if raw not in ends:
                ends[raw] = end
                queue.append((raw, end))
            elif ends[raw] != end:
                raise ValueError("ambiguous native hash depth")
    if not ends:
        raise ValueError(
            "no native 32-byte prefix hashes match the fixture; check EngineState and full hashes"
        )
    return model, groups, {raw.hex(): end for raw, end in ends.items()}


def owned_keys(keys, model, groups, ends):
    selected = set()
    for key in keys:
        match = STORE_KEY.fullmatch(key)
        if match is None or match["model"] != model:
            continue
        size, end = groups.get(int(match["group"])), ends.get(match["hash"])
        if size and end and end % size == 0:
            selected.add(key)
    return selected


def required_keys(contract, ends, hit, full_end, require_checkpoint):
    prefixes = contract.get("store_key_prefixes")
    if not prefixes:
        raise ValueError("missing physical shard layout; launch measure with KVCOMPASS_CALIBRATION_KEYS=1")
    by_depth = {depth: raw for raw, depth in ends.items()}
    if len(by_depth) != len(ends):
        raise ValueError("ambiguous fixture hashes at one token depth")
    keys = set()
    for g in contract["groups"]:
        group, size = g["group_idx"], g["block_size"]
        if hit % size:
            raise ValueError("target hit depth must align with every cache group's page size")
        if g["kind"] == "full_attention":
            depths = range(size, full_end + 1, size)
        elif require_checkpoint:
            depths = [hit]
        else:
            continue
        for depth in depths:
            if depth not in by_depth:
                raise ValueError(
                    f"EngineState cannot prove the fixture's native prefix hash at depth {depth}"
                )
            keys.update(prefix + by_depth[depth] for prefix in prefixes[str(group)])
    return keys


def expected_siblings(keys, prefixes):
    expected = set()
    for key in keys:
        match = STORE_KEY.fullmatch(key)
        group, raw = match["group"], match["hash"]
        siblings = prefixes[group]
        if key[:-64] not in siblings:
            raise ValueError("new key is outside the engine's physical shard layout")
        expected.update(prefix + raw for prefix in siblings)
    return expected


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def coverage_by_depth(contract, ends, expected, listed, media):
    rows = {}
    for key in expected:
        match = STORE_KEY.fullmatch(key)
        group, depth = int(match["group"]), ends[match["hash"]]
        row = rows.setdefault((group, depth), dict(expected=0, listed=0, readable=0))
        row["expected"] += 1
        row["listed"] += int(key in listed)
        row["readable"] += int(bool(media.get(key, set()) & {"DRAM", "SSD"}))
    return [
        dict(
            group=g["group_idx"],
            kind=g["kind"],
            block_size=g["block_size"],
            depths=[
                dict(tokens=depth, **counts)
                for (group, depth), counts in sorted(rows.items())
                if group == g["group_idx"]
            ],
        )
        for g in contract["groups"]
    ]


def wait_for_seed(args, cfg, pool, before, tokens, hit, phase, cached, previous_epoch=None):
    epoch, contract, nodes = asyncio.run(snapshot_with_epoch(cfg, args.rank))
    if contract != cfg.engine_contract or (previous_epoch is not None and epoch != previous_epoch):
        raise ValueError("seed requests must share the calibrated layout and EngineCore epoch")
    model, groups, ends = prefix_ownership(contract, nodes, tokens)
    # Native AscendStore saves complete transfer units. Wait for every Full
    # Attention guard page too: a quiet interval alone cannot prove tail coverage.
    split = contract.get("store_checkpoint_split")
    granularity = split["transfer_granularity"] if split else math.lcm(*groups.values())
    full_end = (len(tokens) - 1) // granularity * granularity
    required = required_keys(
        contract, ends, hit, full_end, require_checkpoint=phase != "prefix" or bool(split)
    )
    if owned_keys(before, model, groups, ends):
        raise ValueError("fixture overlaps pre-existing store keys; generate a fresh prompt")

    previous, stable_from = set(), time.monotonic()
    deadline = time.monotonic() + args.timeout
    while True:
        new = pool.all_keys() - before
        keys = owned_keys(new, model, groups, ends)
        if new != keys:
            raise ValueError(
                "other or unverified keys appeared during seeding; use an isolated pool and fresh prompt"
            )
        if keys != previous:
            previous, stable_from = keys, time.monotonic()
        expected = required | expected_siblings(keys, contract["store_key_prefixes"])
        ready = keys == expected and time.monotonic() - stable_from >= 2
        expired = time.monotonic() >= deadline
        if ready or expired:
            media = pool.media(sorted(keys))
            complete = ready and all(media[key] & {"DRAM", "SSD"} for key in keys)
            if complete or expired:
                coverage = dict(
                    phase=phase,
                    rank=args.rank,
                    config_sha256=cfg.fingerprint(),
                    engine_epoch=epoch,
                    prompt_sha256=digest(tokens),
                    prompt_tokens=len(tokens),
                    target_hit_tokens=hit,
                    expected_full_end=full_end,
                    cached_tokens=cached,
                    complete=complete,
                    groups=coverage_by_depth(contract, ends, expected, keys, media),
                )
                path = args.manifest.with_suffix(f".{phase}.coverage.json")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(coverage, indent=2) + "\n", encoding="utf-8")
                if not complete:
                    raise TimeoutError(
                        f"fixture incomplete/unreadable: {len(expected - keys)} physical shards missing; "
                        f"see group, token depth and readable shard counts in {path}"
                    )
                return epoch, model, ends, keys
        time.sleep(0.5)


def seed(args, pool):
    if args.manifest.exists():
        raise FileExistsError(args.manifest)
    cfg = Config.load(args.config)
    if not 0 <= args.rank < cfg.workers:
        raise ValueError("rank outside configured DP topology")
    tokens = json.loads(args.prompt_tokens.read_text())
    if not isinstance(tokens, list) or len(tokens) < 2:
        raise ValueError("need an array of rendered prompt token IDs")
    token_bytes(tokens)
    hit = args.hit_tokens if args.hit_tokens is not None else len(tokens) - 1
    if not 0 < hit < len(tokens):
        raise ValueError("target hit must be positive and shorter than the fixture prompt")
    if not cfg.engine_contract:
        raise ValueError("seed requires the actual engine layout bound during bootstrap")
    has_mamba = any(group["kind"] == "mamba" for group in cfg.engine_contract["groups"])
    split = cfg.engine_contract.get("store_checkpoint_split") if has_mamba else None
    tail = split["tail_tokens"] if split else 1
    if split:
        granularity = split["transfer_granularity"]
        if hit % granularity:
            raise ValueError(f"target hit {hit} must align to the store transfer granularity {granularity}")
        if tail > granularity:
            raise ValueError(
                f"required MTP tail {tail} exceeds transfer granularity {granularity}; "
                "the short seed cannot retain the target as its replay boundary"
            )
        if len(tokens) < hit + tail:
            raise ValueError(f"target {hit} needs at least {tail} trailing prompt tokens for MTP prefill")
    two_stage = not args.single_cold and has_mamba and len(tokens) > hit + tail
    options = SimpleNamespace(model=cfg.served_model, output_tokens=1, ignore_eos=True)
    before = pool.all_keys()
    with httpx.Client(base_url=cfg.upstream, timeout=cfg.request_timeout_s, trust_env=False) as client:
        cold = tokens[: hit + tail] if two_stage else tokens
        warm = complete(client, options, cold, args.rank, "seed", [])
        if warm["failed"] or warm["cached_tokens"] != 0:
            raise ValueError(f"seed requires a successful cold request on the chosen rank: {warm}")
        epoch, model, ends, keys = wait_for_seed(
            args,
            cfg,
            pool,
            before,
            cold,
            hit,
            "prefix" if two_stage else "seed",
            0,
        )
        if two_stage:
            # A shorter prompt offers the target Mamba replay boundary. The
            # original prompt then provides the local lookahead for MTP.
            warm = complete(client, options, tokens, args.rank, "lookahead", [])
            cached = warm["cached_tokens"]
            if warm["failed"] or type(cached) is not int or not 0 <= cached <= len(cold):
                raise ValueError(f"lookahead warm-up exceeded the seeded prefix or failed: {warm}")
            epoch, model, ends, keys = wait_for_seed(
                args,
                cfg,
                pool,
                before,
                tokens,
                hit,
                "lookahead",
                cached,
                previous_epoch=epoch,
            )
    all_new_keys_digest = digest(sorted(keys))
    tails = sorted(key for key in keys if ends[STORE_KEY.fullmatch(key)["hash"]] > hit)
    keys = sorted(keys - set(tails))
    manifest = dict(
        schema=1,
        hit_tokens=hit,
        cold_seed_new_keys_sha256=all_new_keys_digest,
        tail_keys=tails,
        tail_keys_sha256=digest(tails),
        keys=keys,
        keys_sha256=digest(keys),
        prompt_sha256=digest(tokens),
        endpoint=pool.endpoint,
        engine_epoch=epoch,
        config_sha256=cfg.fingerprint(),
        model=cfg.served_model,
        store_model=model,
        rank=args.rank,
    )
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest.open("x", encoding="utf-8") as out:
        json.dump(manifest, out, indent=2)
        out.write("\n")
    print(f"Saved {len(keys)} fixture keys to {args.manifest}")


def matches(media, tier):
    return media == {"SSD"} if tier == "ssd" else media in ({"DRAM"}, {"DRAM", "SSD"})


def place(args, pool):
    manifest = json.loads(args.manifest.read_text())
    keys, tails = manifest.get("keys"), manifest.get("tail_keys")
    if (
        manifest.get("schema") != 1
        or manifest.get("endpoint") != pool.endpoint
        or not isinstance(keys, list)
        or not keys
        or not all(isinstance(k, str) for k in keys)
        or sorted(set(keys)) != keys
        or manifest.get("keys_sha256") != digest(keys)
        or not isinstance(tails, list)
        or not all(isinstance(k, str) for k in tails)
        or sorted(set(tails)) != tails
        or not set(keys).isdisjoint(tails)
        or manifest.get("tail_keys_sha256") != digest(tails)
        or manifest.get("cold_seed_new_keys_sha256") != digest(sorted(keys + tails))
        or not all((m := STORE_KEY.fullmatch(k)) and m["model"] == manifest.get("store_model") for k in keys)
    ):
        raise ValueError("use an unmodified seed manifest from this MetaService")
    media = pool.media(keys)
    if any(not (m & {"DRAM", "SSD"}) or "HBM" in m for m in media.values()):
        raise ValueError("fixture has missing keys or pool-HBM copies; physical tier cannot be isolated")
    pending = [k for k in keys if not matches(media[k], args.tier)]
    pool.move(pending, args.tier)
    deadline = time.monotonic() + args.timeout
    while not all(matches(m, args.tier) for m in pool.media(keys).values()):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"fixture shards did not reach verified {args.tier} placement")
        time.sleep(0.25)
    print(f"Verified {args.tier} placement for {len(keys)} physical keys")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("seed", "place"):
        p = sub.add_parser(command)
        p.add_argument("--manifest", type=Path, required=True)
        p.add_argument("--timeout", type=int, default=120)
        if command == "seed":
            p.add_argument(
                "--single-cold",
                action="store_true",
                help="send the entire fixture once to diagnose single-request offload coverage",
            )
            p.add_argument("--rank", type=int, required=True)
            p.add_argument("--hit-tokens", type=int, help="target reusable prefix length")
            p.add_argument("--config", required=True)
            p.add_argument("--prompt-tokens", type=Path, required=True)
        else:
            p.add_argument("--tier", choices=("dram", "ssd"), required=True)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    with StorePool() as pool:
        (seed if args.command == "seed" else place)(args, pool)


if __name__ == "__main__":
    main()
