"""Exercise admission and in-flight locality with the actual pinned native selector."""

import json
import time

import pytest
from test_inprocess import batch, request, source_type
from test_shared_store import TOKENS, seed
from test_store_load import progress, row, runtime

from kvcompass_ascend.active import affinity_admission
from kvcompass_ascend.inflight_prefix import prefix_keys_with_inflight
from kvcompass_ascend.store_admission import free_after_prompt, instantaneous_decode_ms
from kvcompass_ascend.vllm_plugin import install


def test_one_round_and_cumulative_interference_can_disagree(cfg, tmp_path):
    s = runtime(cfg, tmp_path)
    cfg.engine_contract["runtime_limits"] = {"max_num_batched_tokens": 4}
    for rid, rank in (("a", 0), ("b", 0), ("c", 1)):
        s.phases.reserve(rid, rank, len(TOKENS))
        s.phases.first_token(rid)
    s.phases.reserve("more", 1, 12)
    d = s.policy.decide(TOKENS)
    assert d.store["decode_step_ms"] == [2, 1]
    assert d.store["decode_ms"] == [2, 3]
    assert d.rank == 0
    view = dict(rank=1, scores=[3, 2], kv_usage=[0.9, 0.4], waiting=[1, 0])
    gate, _ = affinity_admission(s.policy, d, view, 9)
    assert gate == "store_decode_pressure"
    assert instantaneous_decode_ms([0, 0], [0, 0], 10) == [0, 0]
    assert instantaneous_decode_ms([1, 1], [30, 10], 4) == [5, 3]


@pytest.mark.parametrize("medium", ["CPU", "SSD"])
def test_equal_pool_hit_protected_but_real_prefill_win_not_vetoed(cfg, tmp_path, medium):
    s = runtime(cfg, tmp_path)
    seed(s.discovery, 0, medium)
    view = dict(rank=1, scores=[22, 12], waiting=[2, 0], kv_usage=[0.92, 0.7])
    d = s.policy.decide(TOKENS)
    d.store.update(decode_step_ms=[16, 12], decode_ms=[64, 84])
    assert d.matches == [8, 8]
    assert affinity_admission(s.policy, d, view, 9)[0] == "store_decode_pressure"
    # Different prefill queues with no extra waiting are still free to balance.
    assert affinity_admission(s.policy, d, dict(view, waiting=[0, 0]), 9)[0] is None
    d.store["decode_step_ms"] = [10, 12]
    assert affinity_admission(s.policy, d, view, 9)[0] is None
    d.store["progress_ranks"][1] = False
    assert affinity_admission(s.policy, d, view, 9)[0] == "store_decode_pressure"
    d.reload_ms[0] = 0
    assert affinity_admission(s.policy, d, view, 9)[0] is None
    s.policy.unhealthy_until[1] = time.monotonic() + 30
    d.reload_ms[0] = d.reload_ms[1]
    assert affinity_admission(s.policy, d, view, 9)[0] is None


def test_capacity_reserves_loaded_pages_and_uses_live_geometry(cfg, tmp_path):
    s = runtime(cfg, tmp_path)
    cfg.engine_contract["pool_blocks"] = 20
    seed(s.discovery, 0, "CPU")
    d = s.policy.decide(TOKENS)
    view = dict(rank=1, scores=[1, 1], waiting=[0, 0], kv_usage=[0.8, 0.6])
    gate, detail = affinity_admission(s.policy, d, view, len(TOKENS))
    assert gate == "store_capacity_pressure"
    assert detail["candidate_spare_blocks"] == -1
    assert free_after_prompt(cfg, 0.8, 9, 8) == 3
    assert free_after_prompt(cfg, 0.8, 8, 0) == 0
    assert free_after_prompt(cfg, 0, 40, 0) == -1  # one null block in a 20-block pool
    # No known safer fallback if both are full.
    assert affinity_admission(s.policy, d, dict(view, kv_usage=[0.9, 0.9]), 9)[0] is None
    cfg.engine_contract["groups"][0]["block_size"] = 4
    assert free_after_prompt(cfg, 0.8, 9, 0) == 1


def pair(cfg, tmp_path):
    s = runtime(cfg, tmp_path)
    cls = source_type()
    install(cls, lambda *args: s)
    c = cls()
    for rid, tokens in [("other", [99] * len(TOKENS)), ("source", TOKENS)]:
        c.get_core_engine_for_request(request(rid, prompt_token_ids=tokens))
    assert s.pending["source"]["dispatch_rank"] == 1
    assert len(s.policy.inflight_prefixes) == 2
    progress(s, 0, row("other", "prefill", 3, context=6))
    progress(s, 1, row("source", "prefill", 3, context=6))
    c.lb_engines = [[0, 1, 0.2], [0, 1, 0.2]]
    return s, c


def test_live_progress_tie_break_never_creates_a_match_or_discounts_work(cfg, tmp_path):
    s, c = pair(cfg, tmp_path)
    # Same aligned prefix, different last positions.
    tokens = TOKENS[:6] + [42, 43, 44]
    c.get_core_engine_for_request(request("next", prompt_token_ids=tokens))
    rec = s.pending["next"]
    d = rec["decision"]
    hint = d.store["inflight_prefix"]
    assert hint["original_rank"] == 0 and hint["candidate_rank"] == rec["dispatch_rank"] == 1
    assert hint["applied"] and hint["progress_tokens"] == hint["shared_tokens_hint"] == 6
    assert d.matches == [0, 0] and d.reload_ms == [0, 0]
    assert s.phases.entries["next"]["prefill_ms"] == len(tokens)
    assert not s.discovery.index.values
    assert "_inflight_signature" not in rec
    s.flush()
    assert "digest" not in s.journal.read_text()
    assert json.loads(s.status_path.read_text())["inflight_producers"] == 3


@pytest.mark.parametrize(
    "case", ["pending", "old", "no_progress", "pressure", "kv", "published", "pool", "epoch", "queue"]
)
def test_producer_cannot_bypass_verified_cache_or_guards(cfg, tmp_path, case):
    s, c = pair(cfg, tmp_path)
    if case == "queue":
        progress(s, 1, row("source", "prefill", 7, context=2))
    if case == "pending":
        progress(s, 1, row("source", "waiting", 9))
    if case == "old":
        progress(s, 1, row("source", "prefill", 3, context=6), observed_monotonic=time.monotonic() - 60)
    if case == "no_progress":
        progress(s, 1, row("source", "prefill", 9))
    if case == "pressure":
        c.lb_engines[1] = [2, 2, 0.6]
    if case == "kv":
        cfg.engine_contract["pool_blocks"] = 10
        c.lb_engines[1][2] = 0.99
    if case == "published":
        seed(s.discovery, 0, "GPU")
    if case == "pool":
        s.discovery.ranks[1].store_identity = "f" * 64
    if case == "epoch":
        s.discovery.ranks[1].recovery_generation += 1
    c.get_core_engine_for_request(request("next", prompt_token_ids=TOKENS))
    rec = s.pending["next"]
    assert not rec["decision"].store.get("inflight_prefix", {}).get("applied")
    assert rec["dispatch_rank"] == 0
    if case == "queue":
        assert rec["decision"].store["inflight_prefix"]["reason"] == "queue_cost"
    if case in ("pool", "epoch"):
        assert len(s.policy.inflight_prefixes) <= 1
    assert s.last_error is None


@pytest.mark.parametrize("event", ["first", "abort", "preempt", "send_failed", "finish", "close"])
async def test_lifecycle_cleanup(cfg, tmp_path, event):
    s, c = pair(cfg, tmp_path)
    if event == "first":
        await c.process_engine_outputs(c, batch("source", 1, done=False))
    elif event == "abort":
        await c.abort_requests_async(["source"])
    elif event == "preempt":
        progress(s, 1, preempted_request_ids=["source"])
    elif event == "send_failed":
        s.send_failed("source", ValueError())
    elif event == "finish":
        await c.process_engine_outputs(c, batch("source", 1, tokens=()))
    else:
        s.close()
    assert len(s.policy.inflight_prefixes) == (0 if event == "close" else 1)


def test_no_producer_for_ineligible_text_or_legacy_modes(cfg, tmp_path):
    s, c = pair(cfg, tmp_path)
    for rid, args in [("a", {"cache_salt": "salt"}), ("b", {"data_parallel_rank": 1})]:
        c.get_core_engine_for_request(request(rid, prompt_token_ids=TOKENS, **args))
    assert len(s.policy.inflight_prefixes) == 2
    for mode in ("phases", "baseline", "directory"):
        assert runtime(cfg, tmp_path, mode).policy.inflight_prefixes is None


def test_waiting_exact_match_does_not_hide_progress_on_a_shorter_prefix(cfg, tmp_path):
    s, c = pair(cfg, tmp_path)
    index = s.policy.inflight_prefixes
    longer = TOKENS[:6] + [42, 43, 44]

    _, signature = prefix_keys_with_inflight(longer, [], cfg.namespace, cfg.engine_contract)
    index.add("waiting", 1, signature)
    s.phases.reserve("waiting", 1, len(longer))
    s.phases.reserve("balanced", 0, len(longer))
    progress(s, 1, row("source", "prefill", 3, context=6), row("waiting", "waiting", len(longer)))
    c.get_core_engine_for_request(request("consumer", prompt_token_ids=longer))
    rec = s.pending["consumer"]
    hint = rec["decision"].store["inflight_prefix"]
    assert hint["shared_tokens_hint"] == 8
    assert hint["progress_tokens"] == 6
    assert hint["applied"] and rec["dispatch_rank"] == 1
    assert not any(rec["decision"].matches)
