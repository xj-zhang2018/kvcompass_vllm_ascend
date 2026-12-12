import hashlib
import sys
import threading
from types import SimpleNamespace

import pytest

from kvcompass_ascend.store_tiers import (
    StoreTierObserver,
    _block_media,
    _endpoint,
    _key_batches,
    _readable_media,
    connector_keys,
    store_key_prefixes,
)


def test_memcache_v13_readable_blob_contract():
    def row(key, *blobs):
        return dict(
            key=key,
            valid=bool(blobs),
            size=64 if blobs else 0,
            numBlobs=len(blobs),
            blobs=[dict(state=state, medium=medium) for state, medium in blobs],
        )

    rows = [
        row("a", (0, "DRAM"), (1, "SSD")),
        row("b", (1, "DRAM"), (2, "SSD")),
        row("c", (1, "SSD"), (1, "DRAM")),
        row("d", (1, "HBM")),
        row("e"),
    ]
    checked = _readable_media("abcde", dict(success=True, data=rows))
    assert checked == {"a": {"SSD"}, "b": {"CPU"}, "c": {"CPU", "SSD"}, "d": {"STORE_HBM"}, "e": set()}
    assert _block_media([checked["a"], checked["b"]]) == {"SSD"}
    assert _block_media([checked["b"], checked["c"]]) == {"CPU"}
    assert _block_media([checked["c"], checked["c"]]) == {"CPU", "SSD"}
    assert _block_media([checked["b"], checked["e"]]) == set()
    assert _block_media([checked["b"], checked["d"]]) == set()
    with pytest.raises(ValueError):
        _readable_media("bacde", dict(success=True, data=rows))
    del rows[0]["blobs"][0]["state"]
    with pytest.raises(KeyError):
        _readable_media("abcde", dict(success=True, data=rows))


def test_observer_transitions_clear_recovery_and_capacity():
    registry = SimpleNamespace(lock=threading.RLock(), nodes={}, clear_generation=0)
    events = []
    registry.ingest_tiers = events.extend

    def node(raw):
        return dict(group=0, hash=raw, parent=None, tokens=[1, 2], media=["GPU"])

    registry.nodes[(0, "x")] = node(b"x")
    media = {"CPU", "SSD"}
    observer = StoreTierObserver(
        registry,
        lambda node: [node["hash"].decode()],
        lambda keys: {k: media for k in keys},
        limit=1,
        period=1,
        ttl=4,
    )
    observer.refresh()
    assert observer.placements(0, "x") == {"CPU+SSD": 1}
    assert {(e["type"], e["medium"]) for e in events} == {("BlockStored", "CPU"), ("BlockStored", "SSD")}
    assert observer.fresh()
    media = {"SSD"}
    events.clear()
    observer.refresh()
    assert [(e["type"], e["medium"]) for e in events] == [("BlockRemoved", "CPU")]
    registry.nodes[(0, "y")] = node(b"y")
    observer.refresh()
    assert any(e["type"] == "BlockRemoved" and e["block_hashes"] == [b"x"] for e in events)

    def clear_during_query(keys):
        registry.clear_generation += 1
        registry.nodes.clear()
        return {k: {"CPU"} for k in keys}

    observer.query = clear_during_query
    events.clear()
    observer.refresh()
    assert not events and not observer.fresh()
    observer.query = lambda keys: {k: set() for k in keys}
    observer.refresh()
    assert observer.fresh() and not observer.published
    observer.close()
    assert not observer.fresh()


def test_refresh_orders_real_parent_chains_and_expires_the_old_window():
    # The hash for an endpoint may occur in several groups with different
    # parents. Registry insertion order is deliberately not a topology.
    nodes = {}
    for group, raw, parent in [(0, 2, 1), (1, 3, 1), (0, 1, None), (1, 1, None), (0, 3, 2)]:
        nodes[group, raw] = dict(group=group, hash=raw, parent=parent, tokens=(raw,))
    batches = []
    registry = SimpleNamespace(
        lock=threading.RLock(), nodes=nodes, clear_generation=0, ingest_tiers=batches.append
    )
    observer = StoreTierObserver(
        registry,
        lambda node: [f"{node['group']}-{node['hash']}"],
        lambda keys: {key: {"CPU", "SSD"} for key in keys},
        limit=len(nodes),
        period=1,
        ttl=4,
    )
    observer.refresh()
    observer.refresh()
    assert batches[1] == []
    observer.limit = 1
    observer.refresh()
    assert set(observer.published) == {(0, 3)}
    for medium in ("CPU", "SSD"):
        for group, chain in [(0, [1, 2, 3]), (1, [1, 3])]:
            for batch, kind, expected in [
                (batches[0], "BlockStored", chain),
                (batches[2], "BlockRemoved", [i for i in reversed(chain) if (group, i) != (0, 3)]),
            ]:
                assert [
                    e["block_hashes"][0]
                    for e in batch
                    if e["type"] == kind and e["group_idx"] == group and e["medium"] == medium
                ] == expected


def test_full_chain_refresh_propagates_once_per_page(cfg, discovery):
    from conftest import store
    from test_tier_routing_cost import enable_tiers

    from kvcompass_ascend.index import DRAM, HBM, NONE

    enable_tiers(cfg)
    cfg.group_modes = {0: "full"}
    state = discovery.ranks[0]
    state.contract = dict(store_hbm_prefix_alignment=2, cache_transfer_granularity=2)
    depth = 128
    nodes = {}
    for raw in range(1, depth + 1):
        parent = raw - 1 or None
        nodes[0, raw] = dict(group=0, hash=raw, parent=parent, tokens=(raw, raw))
        discovery.apply(0, store(hashes=[raw], tokens=[raw, raw], parent=parent))

    class Children(dict):
        visits = 0

        def get(self, key, default):
            self.visits += 1
            return super().get(key, default)

    def publish(events):
        for event in events:
            discovery.apply(0, event)

    state.children = Children(state.children)
    registry = SimpleNamespace(lock=threading.RLock(), nodes=nodes, clear_generation=0, ingest_tiers=publish)
    observer = StoreTierObserver(
        registry,
        lambda node: [str(node["hash"])],
        lambda keys: {k: media for k in keys},
        limit=depth,
        period=1,
        ttl=4,
    )
    for media, tier in [({"CPU"}, DRAM), (set(), NONE)]:
        state.children.visits = 0
        observer.refresh()
        assert state.children.visits == depth
        assert all(node.effective_tier == HBM and node.external_tier == tier for node in state.nodes.values())


def test_refresh_rechecks_descriptors_and_ttl_after_preparing_shards(monkeypatch):
    from kvcompass_ascend import store_tiers

    clock = SimpleNamespace(now=1.0)
    monkeypatch.setattr(store_tiers, "time", SimpleNamespace(monotonic=lambda: clock.now))
    node = dict(group=0, hash=b"x", parent=None, tokens=(1, 2))
    nodes = {(0, "x"): node}
    batches = []
    registry = SimpleNamespace(
        lock=threading.Lock(), nodes=nodes, clear_generation=0, ingest_tiers=batches.append
    )
    observer = StoreTierObserver(
        registry, lambda n: ["x"], lambda keys: {"x": {"CPU"}}, limit=1, period=1, ttl=4
    )
    observer.refresh()

    def replace_during_preparation(shards):
        assert not registry.lock.locked()
        nodes[0, "x"] = dict(node, parent=b"y")
        return {"SSD"}

    monkeypatch.setattr(store_tiers, "_block_media", replace_during_preparation)
    observer.refresh()
    assert [(e["type"], e["medium"]) for e in batches[-1]] == [("BlockRemoved", "CPU")]
    assert observer.published == observer.shards == {}

    def expire_during_preparation(shards):
        clock.now += observer.ttl
        return {"CPU"}

    monkeypatch.setattr(store_tiers, "_block_media", expire_during_preparation)
    with pytest.raises(TimeoutError, match="expired"):
        observer.refresh()
    assert len(batches) == 2 and not observer.fresh()


@pytest.mark.parametrize("fails", [False, True])
def test_late_refresh_cannot_overwrite_a_newer_commit(fails):
    nodes = {(0, "x"): dict(group=0, hash=b"x", parent=None, tokens=(1, 2))}
    batches = []
    registry = SimpleNamespace(
        lock=threading.RLock(), nodes=nodes, clear_generation=0, ingest_tiers=batches.append
    )

    def slow_query(keys):
        # The second scan finishes before the first scan's reply arrives.
        observer.query = lambda keys: {"x": {"CPU"}}
        observer.refresh()
        if fails:
            raise TimeoutError
        return {"x": {"SSD"}}

    observer = StoreTierObserver(registry, lambda n: ["x"], slow_query, limit=1, period=1, ttl=4)
    if fails:
        with pytest.raises(TimeoutError):
            observer.refresh()
    else:
        observer.refresh()
    assert observer.placements(0, "x") == {"CPU": 1}
    assert len(batches) == 1 and batches[0][0]["medium"] == "CPU"


@pytest.mark.parametrize("max_concurrency", [1, 2])
def test_only_a_predicted_expiry_increases_query_concurrency(monkeypatch, max_concurrency):
    from kvcompass_ascend import store_tiers

    clock = SimpleNamespace(now=10.0)
    monkeypatch.setattr(store_tiers, "time", SimpleNamespace(monotonic=lambda: clock.now))
    nodes = {(0, i): dict(group=0, hash=i, parent=None, tokens=(i,)) for i in range(5)}
    published = []
    registry = SimpleNamespace(
        lock=threading.RLock(), nodes=nodes, clear_generation=0, ingest_tiers=published.append
    )
    threads = set()
    pair = threading.Barrier(2, timeout=2)
    owner = threading.current_thread()

    def query(keys):
        assert len(keys) == 1
        threads.add(threading.current_thread())
        if threading.current_thread() is owner:
            # One interval per round. A serial scan takes 5.5s, two lanes take 3.3s.
            clock.now += 1.1
        if max_concurrency == 2 and len(published) == 1:
            if keys[0][0] != "0":  # Two pairs and a final singleton in newest-first order.
                pair.wait()
        return {keys[0]: {"CPU"}}

    observer = StoreTierObserver(
        registry,
        lambda node: [str(node["hash"]) * 2000],
        query,
        limit=5,
        period=2,
        ttl=10,
        max_concurrency=max_concurrency,
    )
    observer.refresh()
    assert len(threads) == 1 and observer.deadline == 20
    clock.now += 0.1
    threads.clear()
    observer.refresh()
    assert len(threads) == max_concurrency
    assert observer.deadline == pytest.approx(25.6)
    assert len(observer.published) == 5 and published[1] == []
    stats = observer.stats()
    assert stats["batches"] == 10 and stats["last_batches"] == 5
    assert stats["last_concurrency"] == max_concurrency
    assert stats["parallel_refreshes"] == max_concurrency - 1
    assert stats["ttl_expirations"] == int(max_concurrency == 1)
    stats["last_concurrency"] = 99
    assert observer.stats()["last_concurrency"] == max_concurrency
    observer.refresh()
    assert observer.stats()["last_concurrency"] == 1


@pytest.mark.parametrize("interrupt", ["failure", "clear", "stop"])
def test_parallel_query_drains_before_discarding_incomplete_evidence(interrupt):
    nodes = {(0, i): dict(group=0, hash=i, parent=None, tokens=(i,)) for i in range(5)}
    published = []
    registry = SimpleNamespace(
        lock=threading.RLock(), nodes=nodes, clear_generation=0, ingest_tiers=published.append
    )
    owner = threading.current_thread()
    threads = []

    def query(keys):
        threads.append(threading.current_thread())
        if threading.current_thread() is not owner:
            if interrupt == "failure":
                raise RuntimeError("do not report raw cache keys")
            if interrupt == "clear":
                registry.clear_generation += 1
            if interrupt == "stop":
                observer.close()
        return {keys[0]: {"CPU"}}

    observer = StoreTierObserver(
        registry, lambda node: [str(node["hash"]) * 2000], query, limit=5, period=2, ttl=10
    )
    observer._batch_seconds = 3
    if interrupt == "failure":
        with pytest.raises(RuntimeError):
            observer.refresh()
        assert observer.stats()["last_failure"] == "RuntimeError"
        assert observer.stats()["failed_refreshes"] == 1
        assert "cache keys" not in str(observer.stats())
    else:
        observer.refresh()
    assert not observer.fresh() and not published
    assert len(threads) == 2 and all(thread is owner or not thread.is_alive() for thread in threads)


def test_refresh_period_is_start_to_start_with_bounded_backoff(monkeypatch):
    from kvcompass_ascend import store_tiers

    clock = SimpleNamespace(now=10.0)
    monkeypatch.setattr(store_tiers, "time", SimpleNamespace(monotonic=lambda: clock.now))
    waits = []
    closed = []

    def wait(delay):
        waits.append(delay)
        clock.now += delay

    def query(keys):
        if len(waits) == 3:
            raise TimeoutError("temporary")
        clock.now += (1.25, 6, 6)[len(waits)]
        return {key: set() for key in keys}

    registry = SimpleNamespace(
        lock=threading.RLock(), nodes={}, clear_generation=0, ingest_tiers=lambda _: None
    )
    observer = StoreTierObserver(registry, lambda _: [], query, limit=1, period=2, ttl=10)
    observer.stop = SimpleNamespace(is_set=lambda: len(waits) == 4, wait=wait)
    observer.close_query = lambda: closed.append(True)
    observer._run()
    assert waits == pytest.approx([0.75, 0.1, 0.1, 2])
    assert closed == [True]
    stats = observer.stats()
    assert stats["refreshes"] == 4 and stats["published"] == 3 and stats["ttl_expirations"] == 1
    assert stats["last_failure"] == "TimeoutError"
    assert stats["max_refresh_ms"] == pytest.approx(6000)


def test_v030_terminal_hash_and_physical_tp_pp_keys():
    # Stand-ins for the AscendStore 0.30 metadata serialization API.
    class KeyMetadata:
        def __init__(self, model, head, dcp, pp, *, kv_cache_group_id, cache_family):
            self.fields = model, dcp, head, pp, kv_cache_group_id, cache_family

    class PoolKey:
        def __init__(self, key_metadata, chunk_hash):
            self.key_metadata, self.chunk_hash = key_metadata, chunk_hash

        def to_string(self):
            model, dcp, head, pp, group, family = self.key_metadata.fields
            ranks = f"{model}@dcp:{dcp}@head_or_tp_rank:{head}@pp_rank:{pp}"
            return f"{ranks}@group:{group}@cache_role:kv@cache_family:{family}@{self.chunk_hash}"

    metadata = SimpleNamespace(
        KeyMetadata=KeyMetadata, PoolKey=PoolKey, get_group_cache_family=lambda families, g: families[g]
    )
    pool = SimpleNamespace(
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(model="/weights/model/")),
        tp_size=4,
        pp_size=2,
        put_step=2,
        kv_cache_group_families=["default", "default"],
    )
    groups = {0: dict(kind="full_attention", block_size=32), 1: dict(kind="mamba", block_size=64)}
    prefixes = store_key_prefixes(pool, groups, metadata)
    fine = [hashlib.sha256(bytes([i])).digest() for i in range(4)]
    for group, raw, heads in [(0, fine[1], 2), (1, fine[3], 4)]:
        assert connector_keys(prefixes, dict(group=group, hash=raw)) == [
            f"model@dcp:0@head_or_tp_rank:{head}@pp_rank:{pp}@group:{group}@cache_role:kv@cache_family:default@"
            f"{raw.hex()}"
            for head in range(heads)
            for pp in range(2)
        ]
    assert connector_keys(prefixes, dict(group=1, hash=b"".join(fine))) == []
    assert connector_keys(prefixes, dict(group=0, hash=17)) == []


def test_install_uses_030_scheduler_and_metadata_module(monkeypatch):
    from kvcompass_ascend import store_tiers

    package = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store"
    monkeypatch.setitem(
        sys.modules, "vllm", SimpleNamespace(envs=SimpleNamespace(VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=False))
    )
    monkeypatch.setitem(sys.modules, package, SimpleNamespace(metadata=object()))
    kvpp = SimpleNamespace(from_vllm_config=lambda cfg: SimpleNamespace(size=1))
    monkeypatch.setitem(sys.modules, "vllm_ascend.ascend_config", SimpleNamespace(KVPPConfig=kvpp))
    monkeypatch.setattr(store_tiers, "store_key_prefixes", lambda pool, groups, md: {0: ["model@"]})
    monkeypatch.setattr(store_tiers, "_endpoints", lambda: ("rpc", "http://127.0.0.1/batch_query_keys"))
    monkeypatch.setattr(threading.Thread, "start", lambda self: None)
    pool = SimpleNamespace(
        compress_ratios=None,
        tp_mismatch=False,
        pcp_size=1,
        dcp_size=1,
        hash_block_size=16,
        kv_cache_group_ids=[0],
        cacheable_group_ids=[0],
        grouped_block_size=[32],
    )
    scheduler = SimpleNamespace(
        connector=SimpleNamespace(connector_scheduler=pool),
        vllm_config=SimpleNamespace(cache_config=SimpleNamespace(prefix_caching_hash_algo="sha256")),
    )
    registry = SimpleNamespace(
        contract={"geometry": {"hash_block_size": 16}, "groups": [{"group_idx": 0, "block_size": 32}]}
    )
    observer = store_tiers.install_store_tier_observer(scheduler, registry)
    try:
        assert len(bytes.fromhex(observer.store_identity)) == 32
        raw = b"a" * 32
        assert observer.keys_for(dict(group=0, hash=raw)) == ["model@" + raw.hex()]
    finally:
        observer.close()
        observer.close_query()
    pool.compress_ratios = [4]
    with pytest.raises(ValueError, match="uncompressed"):
        store_tiers.install_store_tier_observer(scheduler, registry)


def test_match_local_store_meta_endpoint(monkeypatch, tmp_path):
    local = tmp_path / "local"
    meta = tmp_path / "meta"
    local.write_text("ock.mmc.meta_service_url = tcp://host:5000\n")
    meta.write_text(local.read_text() + "ock.mmc.meta_service.metrics_url = http://host:8000\n")
    monkeypatch.setenv("MMC_LOCAL_CONFIG_PATH", str(local))
    monkeypatch.setenv("MMC_META_CONFIG_PATH", str(meta))
    assert _endpoint() == "http://host:8000/batch_query_keys"
    local.write_text("ock.mmc.meta_service_url = tcp://other:5000")
    with pytest.raises(ValueError, match="same MetaService"):
        _endpoint()
    with pytest.raises(ValueError, match="comma"):
        list(_key_batches(["bad,key"]))
    assert list(_key_batches(["aaa", "bbb", "ccc"], max_length=8)) == [["aaa", "bbb"], ["ccc"]]


@pytest.mark.asyncio
async def test_loopback_memcache_promote_evict_and_expire(cfg):
    import json
    import time
    from functools import partial
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlsplit

    import httpx
    from conftest import remove, store
    from test_engine_state import DirectClient, layout
    from test_tier_routing_cost import enable_tiers

    from kvcompass_ascend.engine_state import EngineRegistry
    from kvcompass_ascend.engine_subscriber import EngineStateSubscriber
    from kvcompass_ascend.events import Discovery
    from kvcompass_ascend.index import ExactIndex
    from kvcompass_ascend.policy import RouterPolicy
    from kvcompass_ascend.store_tiers import query_media

    raw = hashlib.sha256(b"native").digest()
    keys = [f"model@head_or_tp_rank:{r}@group:0@{raw.hex()}" for r in (0, 1)]
    shards = {keys[0]: ["DRAM"], keys[1]: ["SSD"]}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            route = urlsplit(self.path)
            assert route.path == "/batch_query_keys"
            rows = []
            for key in parse_qs(route.query)["keys"][0].split(","):
                media = shards.get(key, [])
                blobs = [dict(medium=t, state=1, rank=i) for i, t in enumerate(media)]
                rows.append(
                    dict(
                        key=key, valid=bool(blobs), numBlobs=len(blobs), size=64 if blobs else 0, blobs=blobs
                    )
                )
            response = json.dumps(dict(success=True, data=rows)).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    server_thread.start()
    client = httpx.Client(trust_env=False, timeout=1)
    enable_tiers(cfg)
    cfg.group_modes = {0: "full"}
    rec = dict(
        layout(),
        vllm_abi=None,
        engine_state_offload=True,
        ssd_enabled=True,
        cache_transfer_granularity=2,
        eagle_full_group_ids=[],
    )
    rec["groups"] = rec["groups"][:1]
    registry = EngineRegistry(rec)
    observer = StoreTierObserver(
        registry,
        lambda n: keys,
        partial(query_media, client, f"http://127.0.0.1:{server.server_port}/batch_query_keys"),
        limit=32,
        period=30,
        ttl=60,
    )
    registry.tier_observer = observer
    observer.close_query = client.close
    discovery = Discovery(cfg, ExactIndex(cfg.workers), require_layout=True)
    sub = EngineStateSubscriber(cfg, discovery, 0, client=DirectClient(registry))
    router = RouterPolicy(cfg, discovery)
    router.running = router.waiting = [0, 0]

    def decision():
        return router.decide([1, 2, 3])

    try:
        registry.ingest([store(hashes=[raw], tokens=[1, 2])])
        observer.thread.start()
        deadline = time.monotonic() + 3
        while not observer.fresh() and time.monotonic() < deadline:
            time.sleep(0.01)
        await sub.restore()
        assert registry.request(dict(op="placement", group=0, hash=raw))["external_shard_media"] == {
            "CPU": 1,
            "SSD": 1,
        }
        assert decision().tier_tokens[0] == (2, 0, 0)
        registry.ingest([remove([raw])])
        await sub.poll()
        assert decision().tier_tokens[0] == (0, 0, 2)
        assert decision().reload_ms[0] == pytest.approx(3)
        shards[keys[1]] = ["DRAM", "SSD"]
        observer.refresh()
        await sub.poll()
        assert decision().tier_tokens[0] == (0, 2, 0)
        assert decision().reload_ms[0] == pytest.approx(0.5)
        shards.pop(keys[0])
        observer.refresh()
        await sub.poll()
        assert decision().matches[0] == 0
        observer.deadline = time.monotonic() - 1
        with pytest.raises(ValueError, match="tier_evidence_stale"):
            await sub.poll()
        observer.refresh()
        registry.ingest([{"type": "AllBlocksCleared"}])
        assert not observer.fresh() and observer.placements(0, "b:" + raw.hex()) is None
        observer.refresh()
        await sub.restore()
        assert decision().matches[0] == 0
    finally:
        observer.close()
        observer.thread.join(3)
        server.shutdown()
        server.server_close()
        server_thread.join(3)
    assert client.is_closed and not observer.thread.is_alive()
