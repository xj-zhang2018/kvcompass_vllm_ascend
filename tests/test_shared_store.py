"""The shared directory may export complete physical pool evidence, never peer HBM."""

import hashlib
import time
from types import SimpleNamespace

import pytest
from conftest import remove, store
from test_discovery import metrics
from test_engine_state import DirectClient, layout
from test_tier_routing_cost import enable_tiers

from kvcompass_ascend.engine_state import EngineRegistry, layout_contract
from kvcompass_ascend.engine_subscriber import EngineStateSubscriber
from kvcompass_ascend.events import Discovery
from kvcompass_ascend.index import DRAM, HBM, SSD, ExactIndex
from kvcompass_ascend.policy import RouterPolicy
from kvcompass_ascend.store_tiers import StoreTierObserver

POOL = hashlib.sha256(b"test shared pool").hexdigest()
HASHES = [hashlib.sha256(bytes([n])).digest() for n in range(4)]
TOKENS = list(range(1, 10))


def tier_layout(rank):
    return dict(
        layout(rank, f"epoch-{rank}"),
        engine_state_offload=True,
        ssd_enabled=True,
        cache_transfer_granularity=2,
        eagle_full_group_ids=[],
        store_hbm_prefix_alignment=2,
        store_use_eagle=False,
    )


@pytest.fixture
def directory(cfg):
    enable_tiers(cfg)
    cfg.cut_mode = "observed"
    cfg.engine_contract = layout_contract(tier_layout(0))
    discovery = Discovery(cfg, ExactIndex(cfg.workers), require_layout=True)
    now = time.monotonic()
    for rank, state in enumerate(discovery.ranks):
        state.store_identity = POOL
        state.tier_observed_at = now - 2 + rank
        state.tier_valid_until = now + 20
        state.layout_verified = True
        state.coverage = "complete"
        state.contract = layout_contract(tier_layout(rank))
        state.engine_epoch = f"epoch-{rank}"
        discovery.heartbeat(rank)
    router = RouterPolicy(cfg, discovery, store_routing="directory")
    router.update_metrics(metrics())
    return router


def block(index, medium, group=0):
    return store(
        hashes=[HASHES[index]],
        tokens=TOKENS[2 * index : 2 * index + 2],
        parent=HASHES[index - 1] if index else None,
        group=group,
        medium=medium,
    )


def seed(discovery, rank, medium):
    for index in range(4):
        discovery.apply(rank, block(index, medium))
    discovery.apply(rank, block(3, medium, group=1))


def test_cross_rank_mixed_suffix_preserves_hbm_and_baseline(directory):
    d = directory.discovery
    seed(d, 0, "GPU")
    assert directory.lookup(TOKENS) == ([8, 0], [HBM, 0])
    for index, tier in enumerate(("CPU", "SSD", "CPU", "CPU")):
        d.apply(0, block(index, tier))
    # Missing checkpoint in the pool. The donor's local one is private.
    assert directory.lookup(TOKENS) == ([8, 0], [HBM, 0])
    d.apply(0, block(3, "CPU", group=1))
    assert RouterPolicy(d.cfg, d).lookup(TOKENS) == ([8, 0], [HBM, 0])
    assert directory.lookup(TOKENS) == ([8, 8], [HBM, SSD])
    decision = directory.decide(TOKENS)
    assert decision.store["external_sources"] == [None, 0]
    assert decision.tier_tokens == [(8, 0, 0), (0, 6, 2)]
    for index in (0, 1):
        d.apply(1, block(index, "GPU"))
    d.apply(1, block(1, "GPU", group=1))
    assert directory.decide(TOKENS).tier_tokens == [(8, 0, 0), (4, 4, 0)]
    d.apply(0, remove([HASHES[2]], medium="CPU"))
    assert directory.lookup(TOKENS) == ([8, 4], [HBM, HBM])
    d.clear_rank(0)
    assert directory.lookup(TOKENS) == ([0, 4], [0, HBM])


def test_shared_suffix_requires_target_hbm_alignment_and_mtp_guard(directory):
    d = directory.discovery
    for state in d.ranks:
        state.contract.update(store_hbm_prefix_alignment=4, store_use_eagle=True, eagle_full_group_ids=[0])
    seed(d, 0, "GPU")
    d.apply(0, block(2, "CPU"))
    d.apply(0, block(3, "CPU"))
    d.apply(0, block(3, "CPU", group=1))
    assert directory.lookup(TOKENS)[0][1] == 0
    for index in (0, 1):
        d.apply(1, block(index, "GPU"))
        d.apply(1, block(index, "GPU", group=1))
    # Only two local tokens survive MTP; rounding down cannot bridge a four-token gap.
    assert directory.lookup(TOKENS)[0][1] == 2
    d.apply(1, block(2, "GPU"))
    assert directory.decide(TOKENS).tier_tokens[1] == (4, 4, 0)
    assert directory.lookup(TOKENS[:8])[0][1] == 4
    for state in d.ranks:
        state.contract.update(store_use_eagle=False, eagle_full_group_ids=[])
    assert directory.decide(TOKENS[:8]).tier_tokens[1] == (4, 3, 0)


@pytest.mark.parametrize("mismatch", ["missing", "identity", "layout", "epoch", "deadline", "stamp"])
def test_disallow_cross_pool_or_unverified_proof(directory, mismatch):
    d = directory.discovery
    seed(d, 0, "CPU")
    source = d.ranks[0]
    if mismatch == "missing":
        source.store_identity = None
    elif mismatch == "identity":
        source.store_identity = "0" * 64
    elif mismatch == "layout":
        source.contract["tensor_parallel_size"] += 1
    elif mismatch == "epoch":
        source.engine_epoch = None
    elif mismatch == "deadline":
        source.tier_valid_until = time.monotonic() - 1
    elif mismatch == "stamp":
        source.tier_observed_at = 0.0
    assert directory.lookup(TOKENS)[0] == ([0, 0] if mismatch == "deadline" else [8, 0])


def test_newer_external_observation_and_withdrawal_of_interior_page(directory):
    d = directory.discovery
    seed(d, 0, "CPU")
    seed(d, 1, "SSD")
    assert directory.lookup(TOKENS) == ([8, 8], [SSD, SSD])
    d.apply(1, remove([HASHES[1]], medium="SSD"))
    assert directory.lookup(TOKENS) == ([0, 0], [0, 0])
    assert d.counters["shared_store_withdrawal_fences"]
    d.clear_rank(1)
    assert directory.lookup(TOKENS)[0] == [0, 0]
    # A completed re-scan that retained its positive external claim is new evidence.
    d.ranks[0].tier_observed_at = time.monotonic()
    assert directory.lookup(TOKENS) == ([8, 0], [DRAM, 0])


async def test_withdrawal_survives_paginated_snapshot_catchup(directory):
    d = directory.discovery
    seed(d, 0, "CPU")
    registry = EngineRegistry(tier_layout(1))
    registry.tier_observer = SimpleNamespace(
        fresh=lambda: True,
        store_identity=POOL,
        deadline=time.monotonic() + 10,
        ttl=10,
        limit=32,
        shards={},
        published={},
    )
    registry.ingest_tiers([block(i, "CPU") for i in range(4)] + [block(3, "CPU", group=1)])
    caught_up = []

    class OverlappingClient(DirectClient):
        async def call(self, body):
            reply = await super().call(body)
            if body["op"] == "page":
                registry.ingest_tiers([remove([HASHES[1]], medium="CPU")])
                # Cross the registry's 128 revisions per poll limit.
                for _ in range(130):
                    registry.ingest([block(0, "GPU")])
            if body["op"] == "poll":
                caught_up.append(reply["caught_up"])
                assert not d.fresh(1)
            return reply

    subscriber = EngineStateSubscriber(d.cfg, d, 1, client=OverlappingClient(registry))
    await subscriber.restore()
    assert caught_up == [False, True]
    assert directory.lookup(TOKENS)[0] == [0, 0]
    assert d.store_withdrawals.removed
    for rank, state in enumerate(d.ranks):
        state.tier_observed_at = time.monotonic()
        d.heartbeat(rank)
    assert not d.store_withdrawals.removed
    assert directory.lookup(TOKENS)[0] == [8, 8]


@pytest.mark.asyncio
async def test_shared_multishard_snapshot_incomplete_shard_and_recovery(cfg):
    enable_tiers(cfg)
    cfg.cut_mode = "observed"
    cfg.engine_contract = layout_contract(tier_layout(0))
    d = Discovery(cfg, ExactIndex(cfg.workers), require_layout=True)
    router = RouterPolicy(cfg, d, store_routing="directory")
    observers, subscribers = [], []
    shards = {"first": {"CPU"}, "second": set()}
    for rank in range(cfg.workers):
        registry = EngineRegistry(tier_layout(rank))
        observer = StoreTierObserver(
            registry,
            lambda node: ["first", "second"] if node["group"] == 1 else ["first"],
            lambda keys: {k: shards.get(k, set()) for k in keys},
            limit=32,
            period=2,
            ttl=10,
        )
        observer.store_identity = POOL
        registry.tier_observer = observer
        if rank == 0:
            registry.ingest([block(0, "GPU"), block(0, "GPU", group=1)])
        observer.refresh()
        subscriber = EngineStateSubscriber(cfg, d, rank, client=DirectClient(registry))
        await subscriber.restore()
        observers.append(observer)
        subscribers.append(subscriber)
    assert router.lookup(TOKENS) == ([2, 0], [HBM, 0])
    for second, expected in [({"SSD"}, SSD), ({"CPU"}, DRAM), (set(), 0)]:
        shards["second"] = second
        observers[0].refresh()
        await subscribers[0].poll()
        assert router.lookup(TOKENS)[1] == [HBM, expected]
    shards["second"] = {"CPU"}
    observers[0].refresh()
    await subscribers[0].restore()
    assert router.lookup(TOKENS) == ([2, 2], [HBM, DRAM])
