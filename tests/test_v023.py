from types import SimpleNamespace as NS

import msgpack
import msgspec
import pytest
from test_engine_events import request_and_blocks
from test_engine_state import DirectClient, cached, layout
from test_wire import upstream_classes

from kvcompass_ascend.active import native_inflight_counts, native_lb_view
from kvcompass_ascend.cache_lookup_observer import install_cache_lookup_observer
from kvcompass_ascend.engine_events import install_pool_event_adapter
from kvcompass_ascend.engine_observer import install_engine_state
from kvcompass_ascend.engine_subscriber import EngineStateSubscriber
from kvcompass_ascend.events import Discovery, decode_batch
from kvcompass_ascend.index import ExactIndex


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
