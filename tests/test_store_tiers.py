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
