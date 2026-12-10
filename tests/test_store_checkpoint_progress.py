"""Exercise the 0.30 allocation delta and bulk connector with an in-page prefill."""

import os
from pathlib import Path
from types import SimpleNamespace as NS
from typing import overload

import pytest
from test_store_native_multichunk import ROOT, load_definitions
from test_store_native_multichunk import native as native  # pytest fixture

from kvcompass_ascend.store_checkpoint_progress import install_store_checkpoint_progress


@pytest.fixture
def connector(native):
    root = Path(os.environ.get("VLLM_ASCEND_SOURCE", ROOT.parent / "vllm-ascend-releases-v0.30.0"))
    store = root / "vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store"
    scope = vars(native).copy()
    load_definitions(store / "metadata.py", {"AscendConnectorMetadata": "__init__ add_request"}, scope)
    load_definitions(
        store / "pool_scheduler.py",
        {"KVPoolScheduler": "build_connector_meta retain_blocks_for_save get_sending_event_id"},
        scope,
    )
    pool = type("Pool", (native.KVPoolScheduler, scope["KVPoolScheduler"]), {})()
    granularity, sizes = 640, [320, 640]
    tokens = list(range(641))
    req = NS(
        num_computed_tokens=639,
        num_prompt_tokens=641,
        num_tokens=641,
        prompt_token_ids=tokens,
        all_token_ids=tokens,
        block_hashes=[i.to_bytes(32, "big") for i in range(10)],
        has_encoder_inputs=False,
    )
    tracker = native.RequestTracker(
        req_id="r",
        token_len=639,
        num_prompt_tokens=641,
        allocated_block_ids_by_group=[[1, 2, 3], [4, 5, 6]],
        num_speculative_blocks_by_group={1: 2},
        block_sizes=sizes,
    )
    pool.__dict__.update(
        kv_role="kv_both",
        save_decode_cache=False,
        tp_mismatch=False,
        use_layerwise=False,
        layerwise_offload=False,
        sending_event_id=1,
        sending_blocks={},
        sending_events={},
        _request_trackers={"r": tracker},
        _unfinished_requests={"r": (req, None)},
        _loading_req_ids=set(),
        _preempted_req_ids=set(),
        _discard_partial_chunks=True,
        cache_transfer_granularity=granularity,
        kv_cache_group_families=["default"] * 2,
        hash_block_size=64,
        grouped_block_size=sizes,
        original_block_size=sizes,
        swa_group_ids=set(),
        num_speculative_blocks_by_group={1: 2},
        _block_pool=NS(touch=lambda blocks: None, blocks=list(range(7))),
    )
    cached = NS(
        req_ids=["r"],
        new_block_ids=[None],
        num_computed_tokens=[639],
        num_output_tokens=[0],
        resumed_req_ids=set(),
    )
    output = NS(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=cached,
        preempted_req_ids=set(),
        finished_req_ids=set(),
        num_scheduled_tokens={"r": 1},
        scheduled_spec_decode_tokens={},
    )
    return pool, output


def test_compressed_empty_allocation_loses_an_aligned_prefill_store(connector):
    root = ROOT / "evidence/upstream_vllm_v0_30_0/vllm/v1/core"
    spec = type("MambaSpec", (), {})
    scope = dict(cdiv=lambda n, d: -(-n // d), MambaSpec=spec, overload=overload)
    load_definitions(
        root / "single_type_kv_cache_manager.py",
        {"SingleTypeKVCacheManager": "allocate_new_blocks", "MambaManager": "allocate_new_blocks"},
        scope,
    )
    load_definitions(root / "kv_cache_manager.py", {"KVCacheBlocks": "get_block_ids"}, scope)
    pool, output = connector
    full, mamba = scope["SingleTypeKVCacheManager"](), scope["MambaManager"]()
    tables = pool._request_trackers["r"].allocated_block_ids_by_group
    for manager, size, pages in zip((full, mamba), pool.grouped_block_size, tables, strict=True):
        manager.req_to_blocks = {"r": pages}
        manager.block_size = size
        manager._partial_hit_reqs = {}
    mamba.kv_cache_spec = spec()
    mamba.num_speculative_blocks = 2
    mamba._allocated_block_reqs = {"r"}
    mamba._checkpoints = {}
    mamba.mamba_cache_mode = "align"
    # 639 and 640 both need 3 Full pages (2 lookahead tokens) and one
    # regular Mamba page plus 2 scratch. Run the native allocators.
    for end in (639, 640):
        blocks = scope["KVCacheBlocks"]()
        blocks.blocks = tuple(manager.allocate_new_blocks("r", end + 2, end) for manager in (full, mamba))
        assert blocks.get_block_ids(allow_none=False) == ([], [])
        assert blocks.get_block_ids(allow_none=True) is None
    assert pool.build_connector_meta(output).requests == []
    assert install_store_checkpoint_progress(pool)
    assert install_store_checkpoint_progress(pool)
    meta = pool.build_connector_meta(output).requests
    assert len(meta) == 1
    assert (meta[0].save_start_token, meta[0].save_end_token, meta[0].target_token_len) == (0, 640, 640)
    assert meta[0].block_ids_by_group == [[1, 2, 3], [4, 5, 6]]
    assert pool.sending_blocks == {meta[0].event_id: [4]}
    assert pool._request_trackers["r"].num_saved_tokens == 640
    assert output.scheduled_cached_reqs.new_block_ids == [None]
    assert pool.build_connector_meta(output).requests == []


def test_optional_connector_event_tokens_cover_prior_skipped_step(connector):
    pool, output = connector
    pool._request_trackers["r"].token_ids = list(range(610))
    install_store_checkpoint_progress(pool)
    assert pool.build_connector_meta(output).requests[0].token_ids == list(range(640))


@pytest.mark.parametrize(
    "reason", ["decode", "subpage", "resumed", "loading", "draft", "saved", "lora", "mm"]
)
def test_progress_adapter_preserves_native_skips(connector, reason):
    pool, output = connector
    if reason == "decode":
        output.scheduled_cached_reqs.num_output_tokens[0] = 1
    elif reason == "subpage":
        output.num_scheduled_tokens["r"] = 0
    elif reason == "resumed":
        output.scheduled_cached_reqs.resumed_req_ids.add("r")
    elif reason == "loading":
        pool._loading_req_ids.add("r")
    elif reason == "draft":
        output.scheduled_spec_decode_tokens["r"] = [100]
    elif reason == "saved":
        pool._request_trackers["r"].num_saved_tokens = 640
    elif reason == "lora":
        pool._unfinished_requests["r"][0].lora_request = object()
    elif reason == "mm":
        pool._unfinished_requests["r"][0].mm_features = ["image"]
    install_store_checkpoint_progress(pool)
    assert pool.build_connector_meta(output).requests == []
    assert not pool.sending_blocks
    assert output.scheduled_cached_reqs.new_block_ids == [None]
