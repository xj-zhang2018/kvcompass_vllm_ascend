from types import SimpleNamespace as NS

from test_engine_events import request_and_blocks
from test_wire import upstream_classes

from kvcompass_ascend.active import native_inflight_counts, native_lb_view
from kvcompass_ascend.cache_lookup_observer import install_cache_lookup_observer
from kvcompass_ascend.engine_events import install_pool_event_adapter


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
