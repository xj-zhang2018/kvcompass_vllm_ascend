"""Exercise the production vLLM scheduler methods at the AscendStore replay boundary."""

import functools
import os
from pathlib import Path
from types import MethodType
from types import SimpleNamespace as NS

import pytest
from test_store_native_multichunk import ROOT, load_definitions

from kvcompass_ascend.store_checkpoint import install_store_checkpoint_split


@pytest.fixture(scope="module")
def scheduler_cls():
    root = ROOT / "evidence/upstream_vllm_v0_30_0/vllm/v1"
    scope = dict(cdiv=lambda n, d: -(-n // d))
    load_definitions(
        root / "kv_cache_interface.py",
        ["get_mamba_prefill_checkpoint_position", "is_mamba_prefill_checkpoint_valid"],
        scope,
    )
    load_definitions(
        root / "core/sched/scheduler.py",
        {"Scheduler": "_mamba_block_aligned_split _reserve_prefill_lookahead"},
        scope,
    )
    return scope["Scheduler"]


def build(scheduler_cls, *, lookahead=1, enabled=True, internal=True, pool=None):
    scheduler = scheduler_cls()
    scheduler.__dict__.update(
        connector=NS(connector_scheduler=pool or NS(retention_interval=None)),
        need_mamba_block_aligned_split=enabled,
        cache_config=NS(block_size=640),
        scheduler_config=NS(long_prefill_token_threshold=0),
        hash_block_size=64,
        use_eagle_block_drop=True,
        max_num_scheduled_tokens=4096,
        mamba_has_prefill_checkpoint_blocks=internal,
        mamba_prefill_checkpoint_alignment=64,
        mamba_partial_cache_hit=False,
        mamba_fine_grained_prefix_cache=False,
        num_prefill_lookahead=lookahead,
    )
    return scheduler


def req(prompt):
    return NS(
        num_prompt_tokens=prompt,
        num_tokens=prompt,
        num_computed_tokens=0,
        shared_prefix_boundary=0,
        has_encoder_inputs=False,
        num_output_placeholders=0,
    )


def boundaries(scheduler, prompt):
    request = req(prompt)
    ends = []
    while request.num_computed_tokens < prompt:
        start = request.num_computed_tokens
        count = scheduler._mamba_block_aligned_split(request, min(4096, prompt - start))
        count = scheduler._reserve_prefill_lookahead(request, start, count)
        assert count > 0
        request.num_computed_tokens += count
        ends.append(request.num_computed_tokens)
    return ends


def ascend_consumer(scheduler):
    root = os.environ.get("VLLM_ASCEND_SOURCE")
    checkout = Path(root) if root else ROOT.parent / "vllm-ascend-releases-v0.30.0"
    patch = checkout / "vllm_ascend/patch/platform/patch_mamba_block_aligned_split.py"
    if not root and not patch.is_file():
        pytest.skip("set VLLM_ASCEND_SOURCE to the vLLM-Ascend 0.30.0 checkout")
    scope = dict(
        functools=functools,
        _original_mamba_block_aligned_split=type(scheduler)._mamba_block_aligned_split,
        _skips_eagle_block_drop=lambda cfg: False,
        _get_sparse_index_kpool=lambda model: None,
    )
    load_definitions(patch, ["_mamba_block_aligned_split"], scope)
    scheduler._mamba_block_aligned_split = MethodType(scope["_mamba_block_aligned_split"], scheduler)
    scheduler.vllm_config = NS(kv_transfer_config=NS(is_kv_consumer=True), model_config=NS())
    return scheduler


def test_ascend_consumer_keeps_dense_running_chunks_on_common_pages(scheduler_cls):
    scheduler = ascend_consumer(build(scheduler_cls))
    assert boundaries(scheduler, 32769)[:3] == [3840, 7936, 12032]
    assert install_store_checkpoint_split(scheduler, 640)
    assert boundaries(scheduler, 32769) == [*range(3840, 30721, 3840), 32640, 32769]
    request = req(32769)
    request.num_computed_tokens = 3840
    # A small budget cannot reach another aligned page. The step must progress.
    assert scheduler._mamba_block_aligned_split(request, 63) == 63
    assert scheduler._mamba_block_aligned_split(request, 0) == 0
    request.shared_prefix_boundary = 7936
    assert scheduler._mamba_block_aligned_split(request, 4096) == 4096


def test_sparse_consumer_uses_native_segment_and_bounded_mask_work(scheduler_cls):
    mask_calls = []

    def mask(end, prompt):
        mask_calls.append((end, prompt))
        return ([n % 4 == 0 for n in range(1, end // 640 + 1)],)

    pool = NS(
        retention_interval=2560,
        cache_coordinator=NS(store_mask=mask),
        grouped_block_size=[640],
        num_speculative_blocks_by_group={0: 1},
    )
    scheduler = ascend_consumer(build(scheduler_cls, pool=pool))
    install_store_checkpoint_split(scheduler, 640)
    ends = boundaries(scheduler, 32769)
    assert ends[:4] == [3840, 7680, 10240, 12800]
    assert ends[-2:] == [32640, 32769]
    assert mask_calls == [(32640, 32769)]
    pool.retention_interval = 0
    assert boundaries(scheduler, 32769)[:3] == [3840, 7936, 12032]
    assert mask_calls == [(32640, 32769)]


@pytest.mark.parametrize("length", [1281, 2561, 5121, 5761, 32769])
def test_real_aligned_end_for_short_and_long_prompts(scheduler_cls, length):
    scheduler = build(scheduler_cls)
    native = boundaries(scheduler, length)
    if length == 5761:
        assert native == [3840, 5761]
    assert install_store_checkpoint_split(scheduler, 640)
    fixed = boundaries(scheduler, length)
    assert fixed[-2:] == [(length - 1) // 640 * 640, length]
    assert all(a in fixed for a in native)
    if length == 5761:
        assert fixed == [3840, 5760, 5761]


def test_native_mandatory_stops_are_preserved(scheduler_cls):
    scheduler = build(scheduler_cls, internal=False)
    assert install_store_checkpoint_split(scheduler, 640)
    assert boundaries(scheduler, 5761) == [3840, 5120, 5760, 5761]
    request = req(5761)
    request.shared_prefix_boundary = 4480
    assert scheduler._mamba_block_aligned_split(request, 1921, 1280, 2560) == 640


def test_multi_module_mtp_reservation(scheduler_cls):
    scheduler = build(scheduler_cls, lookahead=2)
    install_store_checkpoint_split(scheduler, 640)
    assert boundaries(scheduler, 5761) == [3840, 5120, 5761]
    assert boundaries(scheduler, 5762) == [3840, 5760, 5762]


def test_multi_module_mtp_uses_only_native_retained_boundaries(scheduler_cls):
    def masks(end, prompt):
        assert (end, prompt) == (5120, 5761)
        # Two Mamba groups with different logical page sizes. The latest
        # common retained page in the available window is at token 4480.
        return ([True] * 16, [True] * 7 + [False], [True] * 16)

    pool = NS(
        retention_interval=4096,
        grouped_block_size=[320, 640, 320],
        num_speculative_blocks_by_group={1: 1, 2: 1},
        cache_coordinator=NS(store_mask=masks),
    )
    scheduler = build(scheduler_cls, lookahead=2, pool=pool)
    install_store_checkpoint_split(scheduler, 640)
    assert boundaries(scheduler, 5761) == [3840, 4480, 5761]
    pool.cache_coordinator.store_mask = lambda *args: ([True] * 16, [False] * 8, [False] * 16)
    pool.retention_interval = 0
    assert boundaries(scheduler, 5761) == [3840, 5761]
    # In a single-group store, the worker uses no retention mask.
    pool.cache_coordinator = None
    assert boundaries(scheduler, 5761) == [3840, 5120, 5761]


def test_native_and_external_progress_accounting(scheduler_cls):
    scheduler = build(scheduler_cls)
    install_store_checkpoint_split(scheduler, 640)
    request = req(5761)
    assert scheduler._mamba_block_aligned_split(request, 1921, 1280, 2560) == 1920
    assert scheduler._mamba_block_aligned_split(request, 1, 0, 5760) == 1
    assert scheduler._mamba_block_aligned_split(request, 0, 1280, 2560) == 0
    assert scheduler._mamba_block_aligned_split(request, 640, 1280, 2560) == 640


@pytest.mark.parametrize(
    "extra",
    [
        {"has_encoder_inputs": True},
        {"mm_features": ["image"]},
        {"prompt_embeds": object()},
        {"lora_request": object()},
        {"cache_salt": "salt"},
        {"pooling_params": object()},
        {"resumable": True},
        {"num_output_placeholders": 1},
        {"num_tokens": 5762},
    ],
)
def test_leave_non_text_prefill_and_generation_to_native(scheduler_cls, extra):
    scheduler = build(scheduler_cls)
    native = scheduler._mamba_block_aligned_split
    install_store_checkpoint_split(scheduler, 640)
    request = req(5761)
    request.num_computed_tokens = 3840
    request.__dict__.update(extra)
    for budget in (1921, 1922):
        assert scheduler._mamba_block_aligned_split(request, budget) == native(request, budget)


def test_instance_scope_and_idempotency(scheduler_cls):
    untouched = build(scheduler_cls, enabled=False)
    assert not install_store_checkpoint_split(untouched, 640)
    assert "_mamba_block_aligned_split" not in vars(untouched)
    enabled = build(scheduler_cls)
    assert install_store_checkpoint_split(enabled, 640)
    installed = enabled._mamba_block_aligned_split
    assert install_store_checkpoint_split(enabled, 640)
    assert enabled._mamba_block_aligned_split is installed
    with pytest.raises(ValueError):
        install_store_checkpoint_split(enabled, 0)
