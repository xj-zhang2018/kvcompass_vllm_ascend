"""Real EngineRegistry deltas, Store snapshots and safe publication under eviction."""

import time
from types import SimpleNamespace

import pytest
from conftest import remove, store
from test_engine_state import DirectClient, layout
from test_shared_store import HASHES, POOL, TOKENS, block, tier_layout
from test_store_media_modes import configure
from test_tier_routing_cost import enable_tiers

from kvcompass_ascend.engine_state import ANCESTOR_BATCH, EngineRegistry, EngineStateServer, layout_contract
from kvcompass_ascend.engine_subscriber import EngineStateSubscriber
from kvcompass_ascend.events import Discovery
from kvcompass_ascend.index import DRAM, HBM, SSD, ExactIndex
from kvcompass_ascend.policy import RouterPolicy
from kvcompass_ascend.store_media import FULL, media_scope


def registry_for(rank, make_layout=tier_layout):
    registry = EngineRegistry(make_layout(rank))
    registry.tier_observer = SimpleNamespace(
        fresh=lambda: True,
        media_scope=media_scope(),
        store_identity=POOL,
        deadline=time.monotonic() + 30,
        ttl=30,
        limit=1024,
        shards={},
        published={},
    )
    return registry


def make_directory(cfg, make_layout=tier_layout):
    enable_tiers(cfg)
    cfg.cut_mode = "observed"
    cfg.engine_contract = layout_contract(make_layout(0))
    return Discovery(cfg, ExactIndex(cfg.workers), require_layout=True)


@pytest.fixture
def directory(cfg):
    return make_directory(cfg)


async def test_repeated_compaction_isolates_sparse_checkpoint_without_invalidating_shared_pool(directory):
    d = directory
    router = RouterPolicy(d.cfg, d, store_routing="directory")
    registry = registry_for(0)
    await EngineStateSubscriber(d.cfg, d, 1, client=DirectClient(registry_for(1))).restore()
    subscriber = EngineStateSubscriber(d.cfg, d, 0, client=DirectClient(registry))
    await subscriber.restore()
    registry.ingest_tiers([block(i, "CPU") for i in range(4)] + [block(3, "CPU", group=1)])
    await subscriber.poll()
    assert router.lookup(TOKENS) == ([8, 8], [DRAM, DRAM])
    initial_generation = d.ranks[0].recovery_generation
    invalidations = []
    d.on_invalidate = invalidations.append

    for i in range(3):
        # Let both the engine and the API reclaim descriptors, including the future parent.
        parent = 1000 * (i + 1)
        child = parent + 1
        evicted = [parent, *range(parent + 2, parent + 261)]
        registry.ingest([store([h], [h, h]) for h in evicted] + [remove(evicted)])
        await subscriber.poll()
        assert (0, f"i:{parent}") not in registry.nodes
        assert (0, f"i:{parent}") not in d.ranks[0].nodes
        registry.ingest([store([child], [child, child], group=1, parent=parent)])
        await subscriber.poll()
        state = d.ranks[0]
        assert d.fresh(0) and state.recovery_generation == initial_generation
        assert invalidations == []
        assert state.quarantined_nodes == 1
        assert f"i:{child}" not in state.content
        assert router.lookup(TOKENS) == ([8, 8], [DRAM, DRAM])
        prompt = [parent, parent, child, child, 0]
        assert router.lookup(prompt)[0] == [0, 0]
        snapshots = d.counters["snapshot_restored"]
        for _ in range(3):
            await subscriber.poll()
        assert d.counters["snapshot_restored"] == snapshots

        # Only the full-attention chain arrives. The sparse checkpoint must not need replay.
        registry.ingest([store([parent, child], prompt[:-1])])
        await subscriber.poll()
        assert subscriber.revision == registry.revision
        assert d.ranks[0].quarantined_nodes == 0
        assert router.lookup(prompt) == ([4, 0], [HBM, 0])
        assert router.lookup(TOKENS) == ([8, 8], [DRAM, DRAM])
        assert invalidations == []


@pytest.mark.parametrize(
    "mode,medium,tier",
    [("hbm", "GPU", HBM), ("hbm-dram", "CPU", DRAM), (FULL, "SSD", SSD)],
)
@pytest.mark.parametrize("revoke_checkpoint", [False, True])
async def test_paginated_snapshot_quarantine_and_revocation(
    cfg, tmp_path, monkeypatch, mode, medium, tier, revoke_checkpoint
):
    configure(monkeypatch, tmp_path, mode)
    d = make_directory(cfg)
    registry = registry_for(0)
    ingest = registry.ingest if medium == "GPU" else registry.ingest_tiers
    registry.ingest([store([i], [i, i]) for i in range(100, 170)])
    ingest([block(i, medium) for i in (1, 2, 3)] + [block(3, medium, group=1)])
    subscriber = EngineStateSubscriber(cfg, d, 0, client=DirectClient(registry))
    await subscriber.restore()
    await EngineStateSubscriber(cfg, d, 1, client=DirectClient(registry_for(1))).restore()
    router = RouterPolicy(cfg, d, store_routing="directory")
    assert d.fresh(0) and d.ranks[0].quarantined_nodes == 4
    assert not d.ranks[0].published
    assert router.lookup(TOKENS)[0] == [0, 0]
    if revoke_checkpoint:
        ingest([remove([HASHES[3]], group=1, medium=medium)])
        await subscriber.poll()
        assert bool(d.store_withdrawals.removed) == (tier != HBM)
    ingest([block(0, medium)])
    await subscriber.poll()
    assert d.ranks[0].quarantined_nodes == 0
    if revoke_checkpoint:
        # New ancestry cannot resurrect a checkpoint withdrawn during quarantine.
        assert router.lookup(TOKENS)[0] == [0, 0]
        ingest([block(3, medium, group=1)])
        await subscriber.poll()
    expected = ([8, 0], [tier, 0]) if tier == HBM else ([8, 8], [tier, tier])
    assert router.lookup(TOKENS) == expected
    d.ranks[0].tier_valid_until = time.monotonic() - 1
    assert not d.fresh(0) and router.lookup(TOKENS)[0] == [0, 0]


@pytest.mark.parametrize("mode,forbidden", [("hbm", "CPU"), ("hbm", "SSD"), ("hbm-dram", "SSD")])
async def test_forbidden_tier_cannot_complete_quarantined_prefix(cfg, tmp_path, monkeypatch, mode, forbidden):
    configure(monkeypatch, tmp_path, mode)
    d = make_directory(cfg)
    registry = registry_for(0)
    registry.ingest([block(1, "GPU"), block(1, "GPU", group=1)])
    subscriber = EngineStateSubscriber(cfg, d, 0, client=DirectClient(registry))
    await subscriber.restore()
    assert d.ranks[0].quarantined_nodes == 2
    registry.ingest_tiers([block(0, forbidden)])
    with pytest.raises(ValueError, match="configured Store"):
        await subscriber.poll()
    assert not d.fresh(0) and not d.ranks[0].published


async def test_snapshot_rejects_cycle_even_with_independent_incomplete_prefix(directory):
    d = directory
    registry = registry_for(0)
    registry.ingest(
        [
            store([10], [1, 2], parent=20),
            store([20], [3, 4], parent=10),
            store([40], [7, 8], parent=30),
        ]
    )
    subscriber = EngineStateSubscriber(d.cfg, d, 0, client=DirectClient(registry))
    with pytest.raises(ValueError):
        await subscriber.restore()
    assert not d.fresh(0) and not d.ranks[0].published


async def test_snapshot_without_store_keeps_strict_ancestor_check(cfg):
    registry = EngineRegistry(layout())
    registry.ingest([store([20], [3, 4], group=1, parent=10)])
    d = Discovery(cfg, ExactIndex(cfg.workers), require_layout=True)
    subscriber = EngineStateSubscriber(cfg, d, 0, client=DirectClient(registry))
    with pytest.raises(ValueError):
        await subscriber.restore()
    assert not d.fresh(0) and not d.ranks[0].published


async def test_api_only_compaction_recovers_descriptor_from_registry_without_reset(directory):
    d = directory
    d.cfg.max_nodes_per_rank = 4
    registry = registry_for(0)
    subscriber = EngineStateSubscriber(d.cfg, d, 0, client=DirectClient(registry))
    await subscriber.restore()
    invalidations = []
    d.on_invalidate = invalidations.append
    registry.ingest([store([10], [1, 2]), remove([10]), *[store([i], [i, i]) for i in range(11, 15)]])
    await subscriber.poll()
    assert (0, "i:10") in registry.nodes and (0, "i:10") not in d.ranks[0].nodes

    registry.ingest(
        [
            remove([11, 12, 13, 14]),
            store([20], [3, 4], parent=10),
            store([20], [3, 4], parent=10, group=1),
        ]
    )
    await subscriber.poll()
    state = d.ranks[0]
    assert d.fresh(0) and invalidations == []
    assert state.quarantined_nodes == 0
    assert not state.nodes[0, "i:10"].media and "i:20" in state.content
    # A descriptor establishes the content, not physical residency.
    assert not state.published
    registry.ingest([store([10], [1, 2])])
    await subscriber.poll()
    assert RouterPolicy(d.cfg, d).lookup(TOKENS)[0] == [4, 0]


async def test_explicit_clear_fences_old_store_state_and_rebuilds_from_new_graph(directory):
    d = directory
    registry = registry_for(0)
    registry.ingest([store(), store(group=1)])
    subscriber = EngineStateSubscriber(d.cfg, d, 0, client=DirectClient(registry))
    await subscriber.restore()
    router = RouterPolicy(d.cfg, d)
    assert router.lookup(TOKENS)[0] == [4, 0]
    registry.ingest([{"type": "AllBlocksCleared"}, store([30], [8, 9]), store([30], [8, 9], group=1)])
    with pytest.raises(ValueError):
        await subscriber.poll()
    assert not d.fresh(0) and not d.ranks[0].published
    await subscriber.restore()
    assert d.fresh(0) and d.ranks[0].quarantined_nodes == 0
    assert router.lookup(TOKENS)[0] == [0, 0]
    assert router.lookup([8, 9, 0])[0] == [2, 0]


async def test_missing_roots_use_bounded_nonrepeating_queries_and_newer_admission_wins(directory):
    d = directory
    registry = registry_for(0)
    roots = list(range(100, 100 + 2 * ANCESTOR_BATCH + 1))
    queries = []

    class OverlappingClient(DirectClient):
        async def call(self, body):
            if "ancestor_hashes" in body:
                queries.append(body["ancestor_hashes"])
                if len(queries) == 1:
                    registry.ingest([store([roots[0], roots[0] + 1_000], [1, 2, 3, 4])])
            return await super().call(body)

    subscriber = EngineStateSubscriber(d.cfg, d, 0, client=OverlappingClient(registry))
    await subscriber.restore()
    churn = list(range(500, 760))
    registry.ingest([store([i], [i, i]) for i in churn] + [remove(churn)])
    await subscriber.poll()
    registry.ingest([store([h + 1_000], [3, 4], group=1, parent=h) for h in roots])
    for _ in range(6):
        await subscriber.poll()
        assert d.fresh(0)
    assert all(0 < len(batch) <= ANCESTOR_BATCH for batch in queries)
    assert sorted(name for batch in queries for name in batch) == sorted(f"i:{h}" for h in roots)
    assert subscriber.revision == registry.revision
    assert d.ranks[0].quarantined_nodes == len(roots) - 1
    assert RouterPolicy(d.cfg, d).lookup(TOKENS)[0] == [4, 0]


async def test_ancestor_reply_cannot_advertise_residency(directory):
    d = directory
    registry = registry_for(0)

    class BadClient(DirectClient):
        async def call(self, body):
            reply = await super().call(body)
            if "ancestor_hashes" in body:
                reply["ancestors"] = [dict(group=0, hash=10, tokens=[1, 2], media=["CPU"], parent=None)]
            return reply

    subscriber = EngineStateSubscriber(d.cfg, d, 0, client=BadClient(registry))
    await subscriber.restore()
    churn = list(range(500, 760))
    registry.ingest([store([i], [i, i]) for i in churn] + [remove(churn)])
    await subscriber.poll()
    registry.ingest([store([20], [3, 4], group=g, parent=10) for g in (0, 1)])
    with pytest.raises(ValueError, match="invalid ancestor"):
        await subscriber.poll()
    assert "i:10" not in d.ranks[0].content and not d.ranks[0].published
    assert not d.fresh(0)


async def test_loopback_ancestor_recovery_and_contiguous_backlog(directory, unused_tcp_port):
    """Exercise the actual msgpack protocol with binary hashes and a multi-page poll."""
    d = directory
    d.cfg.engine_state_base_port = unused_tcp_port
    registry = registry_for(0)
    server = EngineStateServer(registry, unused_tcp_port)
    server.start()
    subscriber = EngineStateSubscriber(d.cfg, d, 0)
    try:
        await subscriber.restore()
        churn = list(range(500, 760))
        d.cfg.max_nodes_per_rank = 4
        registry.ingest([store([b"root"], [1, 2]), remove([b"root"])])
        for h in churn:
            registry.ingest([store([h], [h, h]), remove([h])])
        # Here both sides have compacted. Use a new nonresident parent that
        # only the API has to reclaim, before the next engine compaction.
        registry.ingest([store([b"late"], [1, 2]), remove([b"late"])])
        registry.ingest([store([i], [i, i]) for i in range(11, 15)])
        assert await subscriber.poll()
        assert d.freshness_issue(0) == "catch_up"
        for _ in range(4):
            if not await subscriber.poll():
                break
        else:
            pytest.fail("incremental replay did not drain")
        assert d.fresh(0)
        assert (0, "b:" + b"late".hex()) not in d.ranks[0].nodes
        registry.ingest([remove(list(range(11, 15)))])
        registry.ingest([store([b"child"], [3, 4], group=g, parent=b"late") for g in (0, 1)])
        await subscriber.poll()
        assert not d.ranks[0].published and d.ranks[0].quarantined_nodes == 0
        assert d.counters["ancestor_descriptors_recovered"] == 1
        registry.ingest([store([b"late"], [1, 2])])
        await subscriber.poll()
        assert RouterPolicy(d.cfg, d).lookup(TOKENS)[0] == [4, 0]
        assert d.counters["snapshot_restored"] == 1
        assert d.fresh(0)
    finally:
        subscriber.client.close()
        server.close()


async def test_cycle_in_late_delta_is_not_classified_as_missing_ancestry(directory):
    d = directory
    registry = registry_for(0)
    subscriber = EngineStateSubscriber(d.cfg, d, 0, client=DirectClient(registry))
    await subscriber.restore()
    registry.ingest([store([10], [1, 2], parent=20, group=1)])
    await subscriber.poll()
    assert d.fresh(0) and d.ranks[0].quarantined_nodes == 1
    registry.ingest([store([20], [3, 4], parent=10)])
    with pytest.raises(ValueError, match="snapshot descriptor cycle"):
        await subscriber.poll()
    assert not d.fresh(0) and not d.ranks[0].published


async def test_four_dp_shared_directory_survives_overlapping_missing_mamba_ancestors(cfg):
    """Synthetic metadata only. No throughput or physical transfer is inferred here."""
    width = 640
    cfg.workers = 4
    cfg.network_ms = [0.0] * cfg.workers
    cfg.beta_ms_per_token = [1.0] * cfg.workers
    cfg.group_modes = {0: "full", 1: "checkpoint", 2: "checkpoint", 3: "checkpoint"}

    def make_layout(rank):
        return dict(
            tier_layout(rank),
            dp_size=cfg.workers,
            tp_size=2,
            groups=[
                dict(group_idx=g, kind="mamba" if g else "full_attention", block_size=width)
                for g in cfg.group_modes
            ],
            cache_geometry=dict(
                hash_block_size=width, scheduler_block_size=width, hit_alignment_tokens=width
            ),
            store_hbm_prefix_alignment=width,
            cache_transfer_granularity=width,
        )

    def page(h, parent=None, group=0, medium="GPU"):
        return store([h], [h] * width, group=group, parent=parent, size=width, medium=medium)

    d = make_directory(cfg, make_layout)
    router = RouterPolicy(cfg, d, store_routing="directory")
    engines = [registry_for(rank, make_layout) for rank in range(cfg.workers)]
    subscribers = [
        EngineStateSubscriber(cfg, d, rank, client=DirectClient(reg)) for rank, reg in enumerate(engines)
    ]
    for sub in subscribers:
        await sub.restore()
    invalidations = []
    d.on_invalidate = invalidations.append
    engines[0].ingest_tiers(
        [page(i, i - 1 or None, medium="CPU") for i in range(1, 7)]
        + [page(6, 5, g, "CPU") for g in (1, 2, 3)]
    )
    await subscribers[0].poll()
    prompt = [h for h in range(1, 7) for _ in range(width)] + [7]
    for iteration in range(4):
        parent = 1_000 + iteration * 300
        evicted = list(range(parent - 259, parent + 1))
        for rank in (0, 1, 3):
            engines[rank].ingest([page(h) for h in evicted] + [remove(evicted)])
            for g in (1, 2, 3):
                engines[rank].ingest([page(parent + 1, parent, g)])
        for _ in range(16):
            for sub in subscribers:
                await sub.poll()
            assert all(d.fresh(rank) for rank in range(cfg.workers))
            assert router.lookup(prompt)[0] == [6 * width] * cfg.workers
            assert [state.quarantined_nodes for state in d.ranks] == [3, 3, 0, 3]
        for rank in (0, 1, 3):
            engines[rank].ingest([page(parent), page(parent + 1, parent)])
            await subscribers[rank].poll()
            assert d.ranks[rank].quarantined_nodes == 0
    assert not invalidations
    assert d.counters["snapshot_restored"] == cfg.workers


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("expired", "snapshot_expired_or_invalid"),
        ("truncated", "incomplete snapshot"),
        ("wrong_revision", "pagination changed revision"),
        ("empty_delta", "empty nonterminal engine update page"),
    ],
)
async def test_quarantine_never_allows_incomplete_transport(directory, fault, reason):
    d = directory
    registry = registry_for(0)
    registry.ingest([store(), store(group=1), store([31], [5, 6], parent=30)])

    class FaultyClient(DirectClient):
        empty_sent = False

        async def call(self, body):
            if body["op"] == "page" and fault == "expired":
                registry.leases.clear()
            reply = await super().call(body)
            if body["op"] == "page" and fault == "truncated":
                reply["nodes"].pop()
                reply["next_offset"] -= 1
            elif body["op"] == "page" and fault == "wrong_revision":
                reply["snapshot_revision"] += 1
            elif body["op"] == "poll" and fault == "empty_delta":
                assert not self.empty_sent, "subscriber retried a page without advancing"
                self.empty_sent = True
                reply["caught_up"] = False
            return reply

    subscriber = EngineStateSubscriber(d.cfg, d, 0, client=FaultyClient(registry))
    with pytest.raises(ValueError, match=reason):
        await subscriber.restore()
    assert not d.fresh(0) and not d.ranks[0].published
