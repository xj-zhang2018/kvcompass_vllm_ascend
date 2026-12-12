"""Joint scoring, speculative locality and resource bounds on the active API path."""

import time

import pytest
from test_inprocess import request, source_type
from test_shared_store import TOKENS, seed
from test_store_load import progress, row, runtime

from kvcompass_ascend.active import affinity_admission
from kvcompass_ascend.store_admission import producer_hint
from kvcompass_ascend.store_joint import joint_select
from kvcompass_ascend.vllm_plugin import install


@pytest.fixture
def state(cfg, tmp_path):
    state = runtime(cfg, tmp_path)
    cfg.engine_contract.update(
        pool_blocks=201,
        runtime_limits=dict(max_num_batched_tokens=4, max_model_len=512, max_num_seqs=128),
    )
    return state


def view():
    return dict(rank=0, scores=[1, 1], waiting=[0, 0], kv_usage=[0.25, 0.25])


def scores(state, step=(8, 2), gap=5):
    d = state.policy.decide(TOKENS)
    d.rank = 0
    d.scores_ms = [10, 10 + gap]
    d.store["decode_step_ms"] = list(step)
    return d


@pytest.mark.parametrize("length,batch", [(9, 4), (15, 8), (31, 7), (130, 64)])
def test_joint_prices_the_incoming_compute_only(state, length, batch):
    state.cfg.engine_contract["runtime_limits"]["max_num_batched_tokens"] = batch
    d = scores(state)
    queued = d.queue_ms[:]
    joint_select(state.policy, d, view(), length, 16)
    j = d.store["joint"]
    assert d.rank == 1 and j["reason"] == "decode"
    assert j["decode_cost_ms"] == [8 * length / batch, 2 * length / batch]
    assert d.scores_ms == [10, 15] and d.queue_ms == queued
    assert d.matches == [0, 0] and d.reload_ms == [0, 0]


@pytest.mark.parametrize(
    "case",
    [
        "unhealthy",
        "stale",
        "more_io",
        "longer_queue",
        "hit",
        "pressure",
        "unverified",
        "same_step",
        "metadata",
    ],
)
def test_joint_cannot_buy_a_cheaper_decode_by_sacrificing_other_guards(state, case):
    d = scores(state)
    lb = view()
    if case == "unhealthy":
        state.policy.unhealthy_until[1] = time.monotonic() + 5
    if case == "stale":
        d.store["progress_ranks"][1] = False
    if case == "more_io":
        d.reload_ms[1] = 0.1
    if case == "longer_queue":
        d.scores_ms[1] = 100
    if case == "hit":
        d.matches[0] = 2
        d.tier_tokens[0] = (2, 0, 0)
    if case == "pressure":
        lb["kv_usage"][1] = 0.999
    if case == "unverified":
        d.store["confidence"]["pool_verified"] = False
    if case == "same_step":
        d.store["decode_step_ms"] = [2, 2]
    if case == "metadata":
        state.policy.store_load.samples[1] = None
    joint_select(state.policy, d, lb, 9, 16)
    assert d.rank == 0


def test_capacity_rerank_before_physical_exhaustion_and_bounded_risk(state):
    lb = view()
    lb["kv_usage"][0] = 0.97
    state.phases.reserve("pending", 0, 9)
    progress(state, 0, row("pending", "prefill", 8, context=1))
    d = scores(state, step=(1, 1), gap=0.1)
    assert affinity_admission(state.policy, d, lb, 9)[0] is None
    joint_select(state.policy, d, lb, 9, 16)
    assert d.store["capacity"]["spare_blocks"][0] < 0
    assert d.store["joint"]["reason"] == "capacity" and d.rank == 1
    d = scores(state, step=(1, 1), gap=100)
    joint_select(state.policy, d, lb, 9, 16)
    assert d.rank == 0 and affinity_admission(state.policy, d, lb, 9)[0] is None


def test_soft_deficit_never_discards_hot_prefix_but_hard_guard_still_applies(state):
    seed(state.discovery, 0, "GPU")
    d = scores(state, step=(1, 1), gap=0)
    assert d.matches[0] > d.matches[1]
    lb = dict(view(), rank=1, kv_usage=[0.995, 0.1])
    state.phases.reserve("waiting", 0, 9)
    progress(state, 0, row("waiting", "waiting", 9))
    joint_select(state.policy, d, lb, 9, 8)
    assert d.store["capacity"]["spare_blocks"][0] < 0
    assert d.rank == 0 and affinity_admission(state.policy, d, lb, 9)[0] is None
    lb["kv_usage"][0] = 1
    assert affinity_admission(state.policy, d, lb, 9)[0] == "store_capacity_pressure"


def pair(s):
    cls = source_type()
    install(cls, lambda *args: s)
    c = cls()
    for rid, ids in [("other", [99] * len(TOKENS)), ("source", TOKENS)]:
        c.get_core_engine_for_request(request(rid, prompt_token_ids=ids))
    assert s.pending["source"]["dispatch_rank"] == 1
    c.lb_engines = [[0, 1, 0.2], [0, 1, 0.2]]
    return c


@pytest.mark.parametrize("phase", ["waiting", "awaiting_poll", "unaligned", "observed"])
def test_early_locality_runs_through_native_dispatch_without_false_hits_or_credit(state, phase):
    c = pair(state)
    done = {"unaligned": 1, "observed": 4}.get(phase, 0)
    if phase != "awaiting_poll":
        for rank, rid in enumerate(("other", "source")):
            progress(state, rank, row(rid, "prefill" if done else "waiting", 9 - done, context=done))
    c.get_core_engine_for_request(request("consumer", prompt_token_ids=TOKENS[:6] + [66, 67, 68]))
    rec = state.pending["consumer"]
    d = rec["decision"]
    hint = d.store["inflight_prefix"]
    assert hint["applied"] and rec["dispatch_rank"] == 1
    if phase == "observed":
        assert hint["stage"] == "observed" and hint["progress_tokens"] == 4
    else:
        assert hint["stage"] == "predicted" and hint["source_phase"] == phase
        assert hint["progress_tokens"] == 0 and hint["predicted_tokens"] == 6
        assert 0 < hint["credit_tokens"] < 6 and hint["ready_ms"] < hint["start_ms"]
    assert d.matches == [0, 0] and d.reload_ms == [0, 0]
    assert state.phases.entries["consumer"]["prefill_work_ms"] == len(TOKENS)
    assert not state.discovery.index.values


@pytest.mark.parametrize(
    "case",
    [
        "late",
        "missing",
        "loading",
        "preempted",
        "stale",
        "pressure",
        "prior_hit",
        "verified",
        "wrong_epoch",
        "occupied",
        "other_prefix",
        "budget",
    ],
)
def test_speculative_locality_is_never_a_reservation_or_authoritative_hit(state, case):
    c = pair(state)
    progress(state, 0, row("other", "waiting", 9))
    source = row("source", "waiting", 9)
    if case == "loading":
        source.update(phase="loading", external_tokens=4)
    if case == "preempted":
        source.update(preemptions=1)
    progress(state, 1, source)
    if case == "missing":
        progress(state, 1)
    if case == "stale":
        progress(state, 1, source, observed_monotonic=time.monotonic() - 60)
    if case == "pressure":
        c.lb_engines[1][2] = 0.99
    if case == "wrong_epoch":
        state.phases.entries["source"]["store_generation"] = ("other", 1)
    if case == "occupied":
        c.lb_engines[1][0] = 2
    if case == "prior_hit":
        state.phases.entries["source"]["store_local_tokens"] = 2
    if case == "verified":
        seed(state.discovery, 0, "CPU")
    if case == "late":
        state.phases.release("other")
    if case == "budget":
        state.budget_ms = 1e-8
    ids = TOKENS if case != "other_prefix" else [500] * len(TOKENS)
    rec = state.before_select(c, request("consumer", prompt_token_ids=ids))
    d = rec["decision"]
    hint = d.store.get("inflight_prefix") or {}
    assert not hint.get("applied")
    if case == "budget":
        assert rec["fallback_reason"] == "time_budget" and not rec["_inflight_signature"]
        assert state.policy.hint_deadline_ns is None
    elif case == "late":
        assert hint["reason"] == "too_late"
    elif case == "missing":
        assert hint["reason"] == "no_sample"
    elif case == "verified":
        assert hint["reason"] == "verified_prefix"
    elif case == "loading":
        assert hint["reason"] == "loading"


def test_deadlines_skip_optional_components_only_and_keep_verified_hits(state):
    seed(state.discovery, 0, "CPU")
    state.policy.hint_deadline_ns = 0
    d = state.policy.decide(TOKENS)
    assert d.matches == [8, 8] and not state.policy.inflight_signature
    assert d.store["optional_skipped"] == "hash_budget"
    joint_select(state.policy, d, view(), len(TOKENS), 32, deadline_ns=0)
    assert d.store["joint"]["reason"] == "budget"
    producer_hint(state.policy, d, view(), (), len(TOKENS), deadline_ns=0)
    assert d.store["inflight_prefix"]["reason"] == "budget"
    assert d.matches == [8, 8]


def test_slow_capacity_estimate_never_applies_a_partial_plan(state, monkeypatch):
    import kvcompass_ascend.store_joint as module

    d = scores(state)
    clock = iter([199, 200])
    monkeypatch.setattr(module.time, "perf_counter_ns", lambda: next(clock))
    monkeypatch.setattr(module, "capacity_plan", lambda *args, **kwargs: {"spare_blocks": [-1, 7]})
    joint_select(state.policy, d, view(), 9, 8, deadline_ns=200)
    assert d.rank == 0 and d.store["joint"]["reason"] == "budget"
    assert d.store["optional_skipped"] == "selection_budget" and "capacity" not in d.store


def test_confirmed_progress_must_not_override_a_cooler_decode_choice(state):
    pair(state)
    progress(state, 1, row("source", "prefill", 3, context=6))
    d = scores(state, step=(1, 2), gap=0)
    d.store["joint"] = dict(reason="decode")
    lb = dict(view(), rank=1)
    producer_hint(state.policy, d, lb, state.policy.inflight_signature, len(TOKENS))
    hint = d.store["inflight_prefix"]
    assert hint["reason"] == "pressure" and hint["stage"] == "observed" and d.rank == 0
