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
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import partial
from graphlib import TopologicalSorter
from urllib.parse import quote, urlsplit

import httpx

from .store_media import LEGACY, allowed_media, media_scope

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


def _parent_first(by_block):
    """Order just the observed window, without inferring missing ancestors."""
    # Two groups can end at the same hash but describe different intervals.
    ids = {(node["group"], node["hash"]): ident for ident, (node, _) in by_block.items()}
    order = TopologicalSorter()
    for ident, (node, _) in by_block.items():
        parent = ids.get((node["group"], node["parent"]))
        if parent is None:
            order.add(ident)
        else:
            order.add(ident, parent)
    return order.static_order()


class StoreTierObserver:
    def __init__(self, registry, keys_for, query, *, limit, period, ttl, max_concurrency=2):
        if limit <= 0 or not (math.isfinite(ttl) and 0 < period < ttl):
            raise ValueError("require positive MMC_MAX_BLOCKS and 0 < MMC_POLL_S < MMC_TTL_S")
        if type(max_concurrency) is not int or max_concurrency not in (1, 2):
            raise ValueError("KVCOMPASS_MMC_QUERY_CONCURRENCY must be 1 or 2")
        self.registry = registry
        self.close_query = None
        self.keys_for = keys_for
        self.query = query
        self.media_scope = {}
        self.limit, self.period, self.ttl = limit, period, ttl
        self.deadline = 0.0
        self.published = {}
        self.generation = None
        self.shards = {}
        self._batch_seconds = 0.0
        self._stats = dict(
            refreshes=0,
            published=0,
            failed_refreshes=0,
            last_failure=None,
            last_refresh_ms=0.0,
            max_refresh_ms=0.0,
            batches=0,
            last_batches=0,
            last_concurrency=1,
            max_concurrency=max_concurrency,
            parallel_refreshes=0,
            ttl_expirations=0,
        )
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True, name="kvcompass-mmc-tiers")

    def stats(self):
        """A single writer replaces this flat snapshot. Readers do no I/O."""
        return self._stats.copy()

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
        started = time.monotonic()
        prior = self.published
        prior_deadline = self.deadline
        attempt = dict(batches=0, concurrency=1)
        committed = False
        failure = None
        try:
            committed = self._refresh(started, attempt)
        except Exception as exc:
            failure = type(exc).__name__
            with self.registry.lock:
                if prior is self.published:
                    self.deadline = 0.0
            raise
        finally:
            finished = time.monotonic()
            elapsed = finished - started
            expired = elapsed >= self.ttl or (prior_deadline > 0 and finished >= prior_deadline)
            batches, workers = attempt["batches"], attempt["concurrency"]
            if batches and (committed or elapsed >= self.ttl):
                self._batch_seconds = elapsed / math.ceil(batches / workers)
            stats = self.stats()
            stats["refreshes"] += 1
            stats["published"] += int(committed)
            stats["failed_refreshes"] += int(failure is not None)
            stats["last_failure"] = failure or stats["last_failure"]
            stats["last_refresh_ms"] = elapsed * 1000
            stats["max_refresh_ms"] = max(stats["max_refresh_ms"], elapsed * 1000)
            stats["batches"] += batches
            stats["last_batches"] = batches
            stats["last_concurrency"] = workers
            stats["parallel_refreshes"] += int(workers > 1)
            stats["ttl_expirations"] += int(expired)
            if committed and "observed" in attempt:
                for tier in ("STORE_HBM", "CPU", "SSD"):
                    key = "readable_samples_" + tier.lower()
                    stats[key] = stats.get(key, 0) + attempt["observed"][tier]
            self._stats = stats

    def _refresh(self, started, attempt):
        registry = self.registry
        with registry.lock:
            generation = registry.clear_generation
            snapshot = self.published
            previous = snapshot if self.generation == generation else {}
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
        batches = list(_key_batches(all_keys or ("__kvcompass_metadata_health__",)))
        # Estimate a serial scan against the actual remaining lease. A slow
        # refresh consumes part of its own TTL. Never renew a partial scan.
        until = self.deadline if self.generation == generation and self.deadline else started + self.ttl
        if len(batches) > 1 and self._batch_seconds * len(batches) >= until - time.monotonic():
            attempt["concurrency"] = self._stats["max_concurrency"]
        workers = attempt["concurrency"]
        # The observer handles one request itself. At most one companion GET
        # is outstanding. Join it on failure or shutdown before closing HTTP.
        companion = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvcompass-mmc-get")
            if workers == 2
            else nullcontext()
        )
        with companion as executor:
            for i in range(0, len(batches), workers):
                if self.stop.is_set() or generation != registry.clear_generation:
                    return False
                if time.monotonic() >= started + self.ttl:
                    raise TimeoutError("MemCache metadata refresh exceeded TTL")
                paired = executor is not None and i + 1 < len(batches)
                attempt["batches"] += 2 if paired else 1
                if paired:
                    extra = executor.submit(self.query, batches[i + 1])
                checked.update(self.query(batches[i]))
                if paired:
                    checked.update(extra.result())

        if self.media_scope:
            # Count readable keys per medium per scan, including remote HBM.
            # A dirty pool invalidates the whole scan before publishing any events.
            observed = Counter(m for key in all_keys for m in checked[key])
            permitted = allowed_media(self.media_scope) - {"GPU"}
            if self.media_scope["store_media_mode"] in LEGACY:
                permitted |= {"STORE_HBM"}
            if set(observed) - permitted:
                raise ValueError("MemCache reports readable media outside the selected pool mode")
            attempt["observed"] = observed

        # Registry descriptors are replaced, never mutated in place. Prepare the
        # shard histograms and deltas outside the lock shared with the scheduler.
        # Discovery propagates a change to descendants. Publishing a long chain
        # from its tip would revisit every ready suffix for each earlier page.
        new, additions, shards = {}, [], {}
        for ident in _parent_first(by_block):
            node, keys = by_block[ident]
            shard_media = [checked[key] for key in keys]
            shards[ident] = dict(Counter("+".join(sorted(m)) if m else "NONE" for m in shard_media))
            media = _block_media(shard_media)
            if not media:
                continue
            new[ident] = (node["hash"], media)
            old = previous.get(ident)
            for medium in sorted(media - old[1] if old else media):
                event = dict(
                    type="BlockStored",
                    group_idx=node["group"],
                    medium=medium,
                    block_hashes=[node["hash"]],
                    parent_block_hash=node["parent"],
                    token_ids=node["tokens"],
                    block_size=len(node["tokens"]),
                )
                additions.append((ident, event))

        with registry.lock:
            if self.published is not snapshot:
                return False  # Another refresh already committed against this snapshot.
            if self.stop.is_set() or generation != registry.clear_generation:
                self.deadline = 0.0
                return False
            for ident, (node, _) in by_block.items():
                current = registry.nodes.get(ident)
                if (
                    current is None
                    or current["tokens"] != node["tokens"]
                    or current["parent"] != node["parent"]
                ):
                    new.pop(ident, None)
                    del shards[ident]
            changes = [event for ident, event in additions if ident in new]
            # The last published map retains parent-first order even for
            # descriptors that just fell out of the observation window.
            for ident, (raw, old) in reversed(previous.items()):
                current = new.get(ident)
                for medium in sorted(old - current[1] if current else old):
                    changes.append(
                        dict(type="BlockRemoved", group_idx=ident[0], medium=medium, block_hashes=[raw])
                    )
            if time.monotonic() >= started + self.ttl:
                raise TimeoutError("expired MemCache observation")
            registry.ingest_tiers(changes)
            self.shards = shards
            self.published = new
            self.generation = generation
            self.deadline = started + self.ttl
            return True

    def _run(self):
        last_error = ""
        while not self.stop.is_set():
            started = time.monotonic()
            try:
                self.refresh()
                last_error = ""
            except Exception as exc:
                # Do not log the HTTP request URL (it contains cache keys).
                error = type(exc).__name__
                if error != last_error:
                    LOG.warning("MemCache tier metadata unavailable (%s)", error)
                    last_error = error
            # Period is start-to-start. Do not append a full period to a
            # successful multi-second scan, or spin after a slow scan or error.
            remaining = self.period - (time.monotonic() - started)
            self.stop.wait(self.period if last_error else max(min(0.1, self.period), remaining))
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

    scope = media_scope()
    observer = StoreTierObserver(
        registry,
        partial(connector_keys, prefixes),
        partial(query_media, client, endpoint),
        limit=limit,
        period=float(os.getenv("KVCOMPASS_MMC_POLL_S", "2")),
        ttl=float(os.getenv("KVCOMPASS_MMC_TTL_S", "10")),
        max_concurrency=int(os.getenv("KVCOMPASS_MMC_QUERY_CONCURRENCY", "2")),
    )
    # The API may share external evidence only for the same MetaService and physical key space.
    algo = scheduler.vllm_config.cache_config.prefix_caching_hash_algo
    identity = json.dumps(
        [rpc, endpoint, prefixes, algo, os.getenv("PYTHONHASHSEED")], sort_keys=True, separators=(",", ":")
    )
    if scope:
        observer.media_scope = scope
        identity += ":" + scope["store_media_config_sha256"]
    observer.store_identity = hashlib.sha256(identity.encode()).hexdigest()
    observer.close_query = client.close
    observer.thread.start()
    return observer
