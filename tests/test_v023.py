import time
from types import SimpleNamespace as NS

import msgpack
import msgspec
import pytest
from conftest import remove, store
from test_engine_events import request_and_blocks
from test_engine_state import DirectClient, cached, layout
from test_wire import upstream_classes

from kvcompass_ascend.active import native_inflight_counts, native_lb_view
from kvcompass_ascend.cache_lookup_observer import install_cache_lookup_observer
from kvcompass_ascend.engine_events import install_pool_event_adapter
from kvcompass_ascend.engine_observer import install_engine_state
from kvcompass_ascend.engine_state import EngineRegistry
from kvcompass_ascend.engine_subscriber import EngineStateSubscriber
from kvcompass_ascend.events import Discovery, decode_batch
from kvcompass_ascend.index import ExactIndex
from kvcompass_ascend.policy import RouterPolicy


class BlockStored(msgspec.Struct, array_like=True, omit_defaults=True, tag=True):
    block_hashes: list[int | bytes]
    parent_block_hash: int | bytes | None
    token_ids: list[int]
    block_size: int
    lora_id: int | None
    medium: str | None
    lora_name: str | None
    extra_keys: list | None = None
    group_idx: int | None = None
    kv_cache_spec_kind: str | None = None
    kv_cache_spec_sliding_window: int | None = None


class BlockRemoved(msgspec.Struct, array_like=True, omit_defaults=True, tag=True):
    block_hashes: list[int | bytes]
    medium: str | None
    group_idx: int | None = None


class AllBlocksCleared(msgspec.Struct, array_like=True, tag=True):
    pass


def offload_scheduler(load_async=True):
    connector_type = type(
        "AscendStoreConnector",
        (),
        {"__module__": "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector"},
    )
    connector = connector_type()
    connector.backend_name = "memcache"
    connector.use_layerwise = False
    connector.connector_scheduler = NS(load_async=load_async)
    remote = NS(request_id="remote", status=NS(name="WAITING_FOR_REMOTE_KVS"))

    class Pool:
        enable_kv_cache_events = True

        def __init__(self):
            self.kv_event_queue = []

        def reset_prefix_cache(self):
            self.kv_event_queue.append(AllBlocksCleared())
            return True

    pool = Pool()
    stores = [
        BlockStored([1, 2], None, [1, 2, 3, 4], 2, None, "GPU", None, group_idx=0),
        BlockStored([2], 1, [3, 4], 2, None, "GPU", None, group_idx=1),
    ]
    remote_store = BlockStored([3], None, [5, 6], 2, None, "cpu", None)

    class Manager:
        block_pool = pool
        coordinator = NS(single_type_managers=[NS(block_pool=pool)])

        def allocate_slots(
            self, request, num_new_tokens, *, num_external_computed_tokens=0, delay_cache_blocks=False
        ):
            if num_external_computed_tokens and not delay_cache_blocks:
                self.cache_blocks(request, num_external_computed_tokens)
            return "allocated"

        def cache_blocks(self, request, num_tokens):
            pool.kv_event_queue.extend(stores)

        def take_events(self):
            events, pool.kv_event_queue = pool.kv_event_queue, []
            return events

    class Scheduler:
        vllm_config = NS(kv_transfer_config=NS(kv_connector="AscendStoreConnector", kv_role="kv_both"))
        kv_cache_manager = Manager()

        def __init__(self):
            self.connector = connector
            self.finished_recving_kv_req_ids = set()
            self.cancelled = False
            self.local = pool
            self.request = remote

        def schedule(self, delay=True):
            if remote.request_id in self.finished_recving_kv_req_ids and not self.cancelled:
                self.kv_cache_manager.cache_blocks(remote, 4)
                self.finished_recving_kv_req_ids.remove(remote.request_id)
                return "promoted"
            return self.kv_cache_manager.allocate_slots(
                remote, 0, num_external_computed_tokens=4, delay_cache_blocks=delay
            )

        def update_from_output(self, scheduler_output, model_runner_output):
            result = model_runner_output.kv_connector_output
            if not self.cancelled and result and result.finished_recving:
                self.finished_recving_kv_req_ids.update(result.finished_recving)
            return self.kv_cache_manager.take_events() + [remote_store]

    return Scheduler()


@pytest.mark.asyncio
@pytest.mark.parametrize(("vllm_abi", "load_async"), [("0.23.0", True), ("0.23.0", "false"), (None, True)])
async def test_offload_snapshot_waits_for_native_receive_and_restores_local_hbm(cfg, vllm_abi, load_async):
    cfg.engine_state_enabled, cfg.engine_state_offload = True, True
    scheduler = offload_scheduler(load_async)
    record = dict(layout(), vllm_abi=vllm_abi, engine_state_offload=True)
    registry = install_engine_state(scheduler, record, start_server=False)
    discovery = Discovery(cfg, ExactIndex(cfg.workers), require_layout=True)
    subscriber = EngineStateSubscriber(cfg, discovery, 0, client=DirectClient(registry))

    await subscriber.restore()
    assert discovery.fresh(0) and cached(discovery) == [0, 0]
    assert registry.progress["available"] is False
    assert scheduler.schedule() == "allocated"
    assert scheduler.update_from_output(None, NS(kv_connector_output=None))[0].medium == "cpu"
    await subscriber.poll()
    assert cached(discovery) == [0, 0]
    assert not registry.nodes and registry.error is None

    completed = NS(finished_recving={"remote"}, invalid_block_ids=set())
    scheduler.update_from_output(None, NS(kv_connector_output=completed))
    assert not registry.nodes
    assert scheduler.schedule() == "promoted"
    await subscriber.poll()
    assert cached(discovery) == [4, 0]
    await subscriber.restore()
    assert discovery.fresh(0) and cached(discovery) == [4, 0]
    assert len(registry.nodes) == 3

    scheduler.local.kv_event_queue.append(BlockRemoved([2], "GPU", 1))
    scheduler.update_from_output(None, NS(kv_connector_output=None))
    await subscriber.poll()
    assert cached(discovery) == [0, 0]


def test_v023_cancelled_load_does_not_publish_hbm():
    scheduler = offload_scheduler()
    record = dict(layout(), vllm_abi="0.23.0", engine_state_offload=True)
    registry = install_engine_state(scheduler, record, start_server=False)
    assert scheduler.schedule() == "allocated"
    scheduler.cancelled = True
    completed = NS(finished_recving={"remote"}, invalid_block_ids=set())
    scheduler.update_from_output(None, NS(kv_connector_output=completed))
    assert not registry.nodes and registry.error is None


@pytest.mark.parametrize("fault", ["allocation", "early_admission", "invalid_blocks"])
def test_v023_offload_invalidates_authoritative_state_and_keeps_native_calls(fault):
    scheduler = offload_scheduler()
    record = dict(layout(), vllm_abi="0.23.0", engine_state_offload=True)
    registry = install_engine_state(scheduler, record, start_server=False)
    if fault == "allocation":
        assert scheduler.schedule(delay=False) == "allocated"
        reason = "bypassed deferred"
    elif fault == "early_admission":
        scheduler.kv_cache_manager.cache_blocks(scheduler.request, 4)
        reason = "preceded receive"
    else:
        received = NS(finished_recving={"remote"}, invalid_block_ids={9})
        assert scheduler.update_from_output(None, NS(kv_connector_output=received))[0].medium == "cpu"
        reason = "reported invalid blocks"
    assert reason in registry.error
    assert registry.request({"op": "hello"})["coverage"] == "unavailable"


def test_v023_offload_requires_opt_in_and_deferred_admission():
    scheduler = offload_scheduler(load_async=False)
    with pytest.raises(ValueError, match="standalone local HBM"):
        install_engine_state(scheduler, layout(), start_server=False)
    record = dict(layout(), vllm_abi="0.23.0", engine_state_offload=True)
    with pytest.raises(ValueError, match="asynchronous KV loads"):
        install_engine_state(scheduler, record, start_server=False)
    assert not hasattr(scheduler, "_kvcompass_engine_registry")


@pytest.mark.asyncio
@pytest.mark.parametrize("hashes", [(1, 2), (b"root", b"child")])
async def test_v023_engine_state_remains_available_after_first_cache_fill(cfg, hashes):
    class Pool:
        enable_kv_cache_events = True

        def __init__(self):
            self.kv_event_queue = []

        def reset_prefix_cache(self):
            self.kv_event_queue.append(AllBlocksCleared())
            return True

    pool = Pool()

    class Manager:
        block_pool = pool
        coordinator = NS(single_type_managers=[NS(block_pool=pool)])

        def take_events(self):
            events, pool.kv_event_queue = pool.kv_event_queue, []
            return events

    events = [
        BlockStored(list(hashes), None, [1, 2, 3, 4], 2, None, "GPU", None, group_idx=0),
        BlockStored([hashes[1]], hashes[0], [3, 4], 2, None, "GPU", None, group_idx=1),
    ]

    class Scheduler:
        vllm_config = NS(kv_transfer_config=None)
        requests, running = {}, []
        kv_cache_manager = Manager()

        def schedule(self):
            pool.kv_event_queue.extend(events)

        def update_from_output(self):
            pass

    scheduler = Scheduler()
    registry = install_engine_state(scheduler, layout(), start_server=False)
    discovery = Discovery(cfg, ExactIndex(cfg.workers), require_layout=True)
    subscriber = EngineStateSubscriber(cfg, discovery, 0, client=DirectClient(registry))
    await subscriber.restore()
    assert discovery.fresh(0) and cached(discovery) == [0, 0]

    scheduler.schedule()
    assert scheduler.kv_cache_manager.take_events() == events
    await subscriber.poll()
    assert registry.error is None and discovery.fresh(0)
    assert cached(discovery) == [4, 0]
    await subscriber.restore()
    assert cached(discovery) == [4, 0]

    pool.kv_event_queue.append(BlockRemoved([hashes[1]], "GPU", 1))
    scheduler.update_from_output()
    await subscriber.poll()
    assert discovery.fresh(0) and cached(discovery) == [0, 0]


def test_v023_positional_wire_events_preserve_fields_and_binary_hashes():
    events = [
        BlockStored([b"child"], b"parent", [3, 4], 2, None, "GPU", None, group_idx=1),
        BlockRemoved([b"child"], "GPU", 1),
        AllBlocksCleared(),
    ]
    rows = decode_batch(msgspec.msgpack.encode([1.0, events, 2]), 2)
    assert [row["type"] for row in rows] == ["BlockStored", "BlockRemoved", "AllBlocksCleared"]
    assert rows[0]["block_hashes"] == [b"child"] and rows[0]["parent_block_hash"] == b"parent"
    assert rows[0]["token_ids"] == [3, 4] and rows[0]["group_idx"] == 1
    assert rows[1] == {"type": "BlockRemoved", "block_hashes": [b"child"], "medium": "GPU", "group_idx": 1}
    with pytest.raises(ValueError, match="invalid v0.23 cache event length"):
        decode_batch(msgpack.packb([1.0, [["BlockStored", []]], 2]), 2)


def test_v023_preview_uses_two_native_counters_and_does_not_mutate_them():
    client = NS(
        core_engines=[b"0", b"1"],
        lb_engines=[[2, 0], [0, 7]],
        reqs_in_flight={"r1": b"1", "r2": b"1", "r3": b"0"},
        eng_start_index=0,
        client_count=1,
    )
    counts = native_inflight_counts(client, "0.23.0")
    assert counts == [1, 2]
    view = native_lb_view(client, "0.23.0", counts)
    assert view["rank"] == 1 and view["scores"] == [8, 7] and view["kv_usage"] == [None, None]
    assert client.lb_engines == [[2, 0], [0, 7]]
    client.lb_engines = [[0, 7], [0, 7]]
    client.eng_start_index = 1
    assert native_lb_view(client, "0.23.0")["rank"] == 1


def test_v023_sparse_event_adapter_works_without_reuse_method_or_hash_resolver():
    events = upstream_classes()
    request, blocks = request_and_blocks()
    queue = []

    def store(request, blocks, num_cached_blocks, num_full_blocks, block_size, kv_cache_group_id, block_mask):
        queue.append(events.BlockStored(
            block_hashes=[40],
            parent_block_hash=None,
            token_ids=request.all_token_ids,
            block_size=4,
            lora_id=None,
            medium="GPU",
            lora_name=None,
            group_idx=1,
        ))

    pool = NS(cache_full_blocks=store, enable_kv_cache_events=True, hash_block_size=2, kv_event_queue=queue)
    api = NS(
        BlockStored=events.BlockStored,
        AllBlocksCleared=events.AllBlocksCleared,
        BlockHashListWithBlockSize=lambda hashes, unit, size: hashes[size // unit - 1 :: size // unit],
        maybe_convert_block_hash=lambda value: value,
    )
    install_pool_event_adapter(pool, [1], api=api)
    pool.cache_full_blocks(request, blocks, 0, 2, 4, 1)
    event, = queue
    assert event.block_hashes == [40] and event.parent_block_hash == 30
    assert event.token_ids == [7, 8] and event.block_size == 2
    assert not hasattr(pool, "emit_cached_block_events")


def test_v023_lookup_preserves_native_two_item_result_and_ascend_group_tuple():
    class Finder:
        @classmethod
        def find_longest_cache_hit(cls, **kwargs):
            return (["first"], ["second"])

    spec = NS(block_size=4)
    coordinator = NS(attention_groups=[(spec, [1, 2], Finder)])
    native_result = (object(), 4)
    frames = []

    def lookup(request):
        assert coordinator.attention_groups[0][2].find_longest_cache_hit(
            kv_cache_group_ids=[1, 2], max_length=7, kv_cache_spec=spec,
        ) == (["first"], ["second"])
        return native_result

    manager = NS(coordinator=coordinator, get_computed_blocks=lookup)
    install_cache_lookup_observer(manager, 1, frames.append, group_trace=True)
    assert manager.get_computed_blocks(
        NS(request_id="v023", num_computed_tokens=0, num_prompt_tokens=8)
    ) is native_result
    frame, = frames
    assert frame["cached_tokens"] == 4 and frame["shared_prefix_boundary"] is None
    assert frame["group_lookups"][0]["hit_tokens"] == 4


@pytest.mark.asyncio
async def test_memcache_tiers_same_state_after_poll_and_snapshot(cfg):
    """Native, external, and unverified notifications must never alias in replay."""
    cfg.engine_state_enabled = cfg.engine_state_offload = cfg.ssd_enabled = cfg.cpu_enabled = True
    cfg.gamma_ms_per_token, cfg.ssd_gamma_ms_per_token = 0.1, 0.5
    cfg.group_modes = {0: "full"}
    record = dict(
        layout(),
        vllm_abi="0.23.0",
        engine_state_offload=True,
        ssd_enabled=True,
        cache_transfer_granularity=2,
        eagle_full_group_ids=[],
    )
    record["groups"] = record["groups"][:1]
    registry = EngineRegistry(record)
    registry.tier_observer = NS(
        fresh=lambda: True, deadline=time.monotonic() + 60, limit=100, shards={}, published={}
    )
    discovery = Discovery(cfg, ExactIndex(cfg.workers), require_layout=True)
    sub = EngineStateSubscriber(cfg, discovery, 0, client=DirectClient(registry))
    await sub.restore()

    registry.ingest([store(hashes=(10,), tokens=(1, 2))])
    # A connector's ordinary CPU/SSD notification cannot establish residency.
    registry.ingest([store(medium="CPU"), store(medium="SSD")])
    await sub.poll()
    assert cached(discovery) == [2, 0]
    registry.ingest_tiers([store(medium="CPU"), store(medium="SSD")])
    await sub.poll()
    assert cached(discovery) == [4, 0]
    assert registry.nodes[(0, "i:10")]["media"] == ["CPU", "GPU", "SSD"]

    registry.ingest_tiers([remove([20], medium="CPU")])
    await sub.poll()
    policy = RouterPolicy(cfg, discovery)
    tokens = [1, 2, 3, 4, 5]
    policy.running = policy.waiting = [0, 0]
    decision = policy.decide(tokens)
    assert decision.tier_tokens[0] == (2, 0, 2)
    await sub.restore()
    assert policy.decide(tokens).tier_tokens[0] == (2, 0, 2)

    discovery.ranks[0].tier_valid_until = time.monotonic() - 1
    assert not discovery.fresh(0)
    registry.tier_observer.fresh = lambda: False
    with pytest.raises(ValueError, match="tier_evidence_stale"):
        await sub.poll()
    registry.tier_observer.fresh = lambda: True
    registry.ingest([remove([10])])
    registry.ingest_tiers([remove([10], medium="CPU"), remove([10], medium="SSD")])
    await sub.restore()
    assert cached(discovery) == [0, 0]
