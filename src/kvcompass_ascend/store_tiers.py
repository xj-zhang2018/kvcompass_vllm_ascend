"""Read MemCache 1.3 replica states for observed vLLM blocks, outside the scheduler thread."""

import hashlib
import itertools
import json
import logging
import math
import os
import threading
import time
from collections import Counter
from functools import partial
from urllib.parse import quote, urlsplit

import httpx

LOG = logging.getLogger(__name__)
READABLE = 1  # MemCache v1.3.x mmc_blob_state.h. ALLOCATED=0, REMOVING=2.


def _endpoints():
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
    return rpc, f"{endpoint.scheme}://{endpoint.netloc}/batch_query_keys"


def _endpoint():
    return _endpoints()[1]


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


def store_key_prefixes(pool, groups, metadata):
    """Build immutable 0.30 non-layerwise key prefixes using the worker's wire format."""
    model = pool.vllm_config.model_config.model.rstrip("/").split("/")[-1]
    prefixes = {}
    for group, row in groups.items():
        # Non-layerwise aligned Mamba state is distinct on every TP rank.
        # Attention KV replicas sharing a head write the same key.
        heads = pool.tp_size if row["kind"] == "mamba" else (pool.tp_size - 1) // pool.put_step + 1
        family = metadata.get_group_cache_family(pool.kv_cache_group_families, group)
        prefixes[group] = [
            metadata.PoolKey(
                metadata.KeyMetadata(model, head, 0, pp, kv_cache_group_id=group, cache_family=family), ""
            ).to_string()
            for head in range(heads)
            for pp in range(pool.pp_size)
        ]
    return prefixes


def connector_keys(prefixes, node):
    # vLLM and AscendStore 0.30 both use the final chained hash unit of the group.
    # An unaligned partial checkpoint is a miss unless a real key exists for that exact endpoint.
    raw = node["hash"]
    if not isinstance(raw, bytes) or len(raw) != 32:
        return []
    suffix = raw.hex()
    return [prefix + suffix for prefix in prefixes[node["group"]]]


def checked_store_key_prefixes(scheduler, group_rows, unit):
    from vllm import envs
    from vllm_ascend.ascend_config import KVPPConfig
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import metadata

    pool = scheduler.connector.connector_scheduler
    groups = {g["group_idx"]: g for g in group_rows}
    if (
        envs.VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES
        or pool.compress_ratios is not None
        or pool.tp_mismatch
        or KVPPConfig.from_vllm_config(scheduler.vllm_config).size != 1
        or pool.pcp_size != 1
        or pool.dcp_size != 1
        or pool.hash_block_size != unit
        or set(pool.kv_cache_group_ids) != set(groups)
        or set(pool.cacheable_group_ids) != set(groups)
        or scheduler.vllm_config.cache_config.prefix_caching_hash_algo not in ("sha256", "sha256_cbor")
    ):
        raise ValueError(
            "MemCache tier observations require full SHA256 event hashes, cacheable uncompressed groups, "
            "matching TP, CP=1 and KVPP=1"
        )
    if any(
        pool.grouped_block_size[g] != row["block_size"] or row["block_size"] % unit
        for g, row in groups.items()
    ):
        raise ValueError("MemCache and native cache group geometry differ")
    return store_key_prefixes(pool, groups, metadata)


def install_store_tier_observer(scheduler, registry):
    prefixes = checked_store_key_prefixes(
        scheduler, registry.contract["groups"], registry.contract["geometry"]["hash_block_size"]
    )
    rpc, endpoint = _endpoints()
    limit = int(os.getenv("KVCOMPASS_MMC_MAX_BLOCKS", "1024"))

    timeout = 1.0
    client = httpx.Client(timeout=timeout, trust_env=False)

    observer = StoreTierObserver(
        registry,
        partial(connector_keys, prefixes),
        partial(query_media, client, endpoint),
        limit=limit,
        period=float(os.getenv("KVCOMPASS_MMC_POLL_S", "2")),
        ttl=float(os.getenv("KVCOMPASS_MMC_TTL_S", "10")),
    )
    # The API may share external evidence only for the same MetaService and physical key space.
    algo = scheduler.vllm_config.cache_config.prefix_caching_hash_algo
    identity = json.dumps(
        [rpc, endpoint, prefixes, algo, os.getenv("PYTHONHASHSEED")], sort_keys=True, separators=(",", ":")
    )
    observer.store_identity = hashlib.sha256(identity.encode()).hexdigest()
    observer.close_query = client.close
    observer.thread.start()
    return observer
