"""Decouple local cache evidence from verified shared-pool predictions."""

from dataclasses import replace

import pytest
from test_inprocess import batch, request, source_type
from test_shared_store import POOL, TOKENS, block, seed
from test_store_load import progress, runtime

from kvcompass_ascend.store_confidence import StoreConfidence
from kvcompass_ascend.vllm_plugin import install


def receipt(local, external, **changes):
    return {
        "actual_local_cached_tokens": local,
        "actual_external_cached_tokens": external,
        "actual_cached_tokens": local + external,
        "prompt_tokens": len(TOKENS),
        **changes,
    }


@pytest.fixture
def confidence(cfg):
    service = StoreConfidence(cfg)
    service.sync([("epoch-0", 0, POOL), ("epoch-1", 0, POOL)])
    return service


def test_local_miss_external_save_does_not_discount_shared_pool(confidence):
    # An HBM-only forecast can fail, yet an even longer suffix may arrive from the pool.
    previous = confidence.status()
    confidence.observe(previous, 0, (6, 0, 0), receipt(0, 8))
    assert previous["hbm"] == [1, 1]
    assert confidence.status()["hbm"] == [0.8, 1]
    assert confidence.weights(0, (0, 8, 0)) == (1, 1, 1)
    assert confidence.weights(0, (0, 0, 8)) == (1, 1, 1)
    assert confidence.weights(0, (4, 4, 0)) == (0.9, 1, 1)
    assert confidence.status()["samples_dram"] == confidence.status()["samples_ssd"] == 0


def test_suffix_shortfall_shared_only_across_same_pool_and_medium(confidence):
    confidence.observe(confidence.status(), 0, (0, 8, 0), receipt(0, 4))
    confidence.observe(confidence.status(), 1, (4, 0, 4), receipt(4, 0))
    for rank in (0, 1):
        assert confidence.weights(rank, (0, 8, 0)) == (0.9, 0.9, 0.8)
        assert confidence.weights(rank, (0, 0, 8)) == (0.8, 0.9, 0.8)
        assert confidence.weights(rank, (4, 2, 2)) == pytest.approx((0.925, 0.9, 0.8))
    assert confidence.status()["hbm"] == [1, 1]
    assert confidence.status()["samples_dram"] == confidence.status()["samples_ssd"] == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"preempted": True},
        {"first_token_seen": False},
        {"abort_requested": True},
        {"engine_error": True},
        {"dispatch_rank": 1},
        {"engine_index": 1},
        {"actual_cached_tokens": None},
        {"actual_cached_tokens": 1},
        {"actual_local_cached_tokens": False},
        {"actual_external_cached_tokens": -1},
        {"prompt_tokens": 7},
    ],
)
def test_uncertain_feedback_cannot_change_any_tier(confidence, changes):
    before = confidence.status()
    confidence.observe(before, 0, (4, 4, 0), receipt(0, 0, **changes))
    assert confidence.status() == before


@pytest.mark.parametrize(
    ("prediction", "feedback"),
    [
        ((0, 6, 2), receipt(0, 4)),  # no observed media breakdown
        ((4, 4, 0), receipt(2, 4)),  # suffix starts earlier
        ((4, 0, 4), receipt(8, 0)),  # local hit masks external coverage
    ],
)
def test_ambiguous_external_coverage_skips_pool_training(confidence, prediction, feedback):
    confidence.observe(confidence.status(), 0, prediction, feedback)
    assert confidence.status()["samples_dram"] == confidence.status()["samples_ssd"] == 0


@pytest.mark.parametrize(
    "replacement", [("restart", 0, POOL), ("epoch-0", 1, POOL), ("epoch-0", 0, "a" * 64)]
)
def test_generation_fence_rejects_inflight_receipts_and_preserves_other_hbm(confidence, replacement):
    before = confidence.status()
    for rank in (0, 1):
        confidence.observe(before, rank, (4, 0, 0), receipt(0, 0))
    confidence.observe(before, 0, (0, 0, 8), receipt(0, 0))
    confidence.sync([replacement, ("epoch-1", 0, POOL)])
    confidence.observe(before, 0, (0, 8, 0), receipt(0, 0))
    confidence.observe(before, 0, (4, 0, 0), receipt(0, 0))
    assert confidence.status()["hbm"] == [1, 0.8]
    assert confidence.status()["samples_dram"] == confidence.status()["samples_ssd"] == 0


@pytest.mark.parametrize("pool", [None, "unknown", "a" * 64])
def test_unverified_or_mismatched_pool_does_not_share_feedback(confidence, pool):
    confidence.sync([("epoch-0", 0, pool), ("epoch-1", 0, POOL)])
    confidence.observe(confidence.status(), 0, (0, 8, 0), receipt(0, 0))
    assert not confidence.status()["pool_verified"]
    assert confidence.status()["samples_dram"] == 0


def test_mixed_reservation_matches_weighted_compute_and_per_tier_io(cfg, tmp_path):
    state = runtime(cfg, tmp_path)
    router = state.policy
    for index, medium in enumerate(("CPU", "CPU", "SSD", "CPU")):
        state.discovery.apply(0, block(index, medium))
    state.discovery.apply(0, block(3, "CPU", group=1))
    for i in (0, 1):
        state.discovery.apply(1, block(i, "GPU"))
    state.discovery.apply(1, block(1, "GPU", group=1))
    initial = router.decide(TOKENS)
    assert initial.tier_tokens[1] == (4, 2, 2)
    confidence = router.store_confidence
    for prediction, actual in (((4, 0, 0), 0), ((0, 8, 0), 4), ((0, 0, 8), 0)):
        confidence.observe(initial.store["confidence"], 1, prediction, receipt(0, actual))
    decision = router.decide(TOKENS)
    expected = 4 * 0.8 + 2 * 0.9 + 2 * 0.8
    expected_io = 2 * 0.9 * cfg.gamma_ms_per_token + 2 * 0.8 * cfg.ssd_gamma_ms_per_token
    assert decision.effective_belief[1] * 8 == pytest.approx(expected)
    assert decision.store["static_reload_ms"][1] == pytest.approx(expected_io)
    assert decision.reload_ms[1] == pytest.approx(expected_io)
    reserved = state.phases.reserve("r", 1, len(TOKENS), decision)
    assert reserved["prefill_work_ms"] == pytest.approx(len(TOKENS) - expected + expected_io)
    assert decision.scores_ms[1] == pytest.approx(reserved["prefill_work_ms"])
    cfg.policy = "kvcompass_no_belief"
    plain = router.decide(TOKENS)
    assert plain.effective_belief == [1, 1]
    assert plain.store["static_reload_ms"][1] == pytest.approx(2 * (0.25 + 1.5))


def test_pool_reset_does_not_train_obsolete_result(cfg, tmp_path):
    state = runtime(cfg, tmp_path)
    seed(state.discovery, 0, "SSD")
    initial = replace(state.policy.decide(TOKENS), rank=1)
    state.discovery.clear_rank(0)
    state.policy.finish("r", initial, 0, cache_stats=receipt(0, 0))
    assert state.policy.store_confidence.status()["samples_ssd"] == 0


@pytest.mark.parametrize("preempted", [True, False])
async def test_active_end_to_end_external_does_not_cover_hbm_miss(cfg, tmp_path, preempted):
    state = runtime(cfg, tmp_path)
    seed(state.discovery, 0, "GPU")
    cls = source_type()
    install(cls, lambda *args: state)
    client = cls()
    client.get_core_engine_for_request(request("r", prompt_token_ids=TOKENS))
    assert state.pending["r"]["dispatch_rank"] == 0
    if preempted:
        progress(state, 0, preempted_request_ids=["r"])
    response = batch("r", 0, cached=8)
    stats = response.outputs[0].prefill_stats
    stats.num_local_cached_tokens = 0
    stats.num_external_cached_tokens = 8
    await client.process_engine_outputs(client, response)
    assert state.policy.belief == [1 if preempted else 0.8, 1]
    assert state.policy.store_confidence.status()["samples_dram"] == 0
