"""Admission under heterogeneous output lengths, mixed phases and live API counters."""

import copy
import time
from types import SimpleNamespace

import pytest
from test_inprocess import batch, request, source_type
from test_shared_store import TOKENS
from test_store_load import progress, row, runtime

from kvcompass_ascend.store_admission import _following_waiters, _producer_window, producer_hint
from kvcompass_ascend.store_backlog import remaining_work
from kvcompass_ascend.store_joint import joint_select
from kvcompass_ascend.vllm_plugin import install


@pytest.fixture
def api(cfg, tmp_path):
    state = runtime(cfg, tmp_path)
    cfg.engine_contract.update(
        pool_blocks=101,
        runtime_limits=dict(max_num_batched_tokens=8, max_model_len=1024, max_num_seqs=64),
    )
    for rank in state.discovery.ranks:
        rank.execution = dict(num_speculative_tokens=3)
    return state


def prompt(rid, token):
    return request(
        rid,
        prompt_token_ids=[token] * len(TOKENS),
        sampling_params=SimpleNamespace(max_tokens=105, extra_args=None),
    )


def view():
    return dict(rank=0, scores=[1, 1], waiting=[0, 0], kv_usage=[0.1, 0.1], inflight=[1, 1])


@pytest.mark.asyncio
async def test_actual_selector_reads_accepted_mtp_tokens_and_releases_live_load(api):
    cls = source_type()
    install(cls, lambda *args: api)
    c = cls()
    for i in (0, 1):
        c.get_core_engine_for_request(prompt(str(i), i))
        assert api.pending[str(i)]["dispatch_rank"] == i
    for i in (0, 1):
        await c.process_engine_outputs(c, batch(str(i), i, done=False, tokens=(1,)))
        progress(api, i, row(str(i), "decode", 0, context=9))
    # Multiple accepted tokens per output. Both scheduler snapshots still
    # say prompt length and neither DP has more sequences than the other.
    for _ in range(24):
        await c.process_engine_outputs(c, batch("1", 1, done=False, tokens=(2, 3, 4, 5), cached=None))
    assert api.pending["1"]["generated_tokens"] == 97
    api.policy.rotation = 0
    c.get_core_engine_for_request(prompt("next", 2))
    rec = api.pending["next"]
    info = rec["decision"].store["joint"]
    assert info["prior_rank"] == info["original_rank"] == 0
    assert info["reason"] == "backlog" and info["rank"] == rec["dispatch_rank"] == 1
    assert info["backlog_ms"][0] > info["backlog_ms"][1]
    for rid, r in (("1", 1), ("0", 0), ("next", 1)):
        await c.process_engine_outputs(c, batch(rid, r))
    assert not api.phases.entries and not api.pending and api.last_error is None


def pair(api):
    for r, generated in enumerate((1, 100)):
        rid = str(r)
        api.phases.reserve(rid, r, 9, output_tokens=101)
        api.phases.first_token(rid)
        api.pending[rid] = dict(dispatch_rank=r, generated_tokens=generated)
        progress(api, r, row(rid, "decode", 0, context=9))
    d = api.policy.decide(TOKENS)
    d.rank = 0
    d.scores_ms = [10, 12]
    return d


@pytest.mark.parametrize("drafts,limit", [(0, 83), (1, 99), (3, 101), (5, 103)])
def test_horizon_and_no_double_charge(api, drafts, limit):
    d = pair(api)
    for s in api.discovery.ranks:
        s.execution["num_speculative_tokens"] = drafts
    d.store.update(decode_ms_per_sequence=3, decode_ms=[6, 3], decode_step_ms=[2, 2])
    before = copy.deepcopy(api.phases.entries)
    joint_select(api.policy, d, view(), 9, limit, pending=api.pending)
    expected = 3 * min(limit - 1, 100) / (1 + drafts) - 6 - 2 * 9 / 8
    assert d.store["joint"]["backlog_ms"] == pytest.approx([expected, 0])
    assert d.rank == 1
    assert api.phases.entries == before
    assert d.matches == [0, 0] and d.scores_ms == [10, 12]


def test_mixed_waiting_and_decode_work_uses_remaining_request_specific_limits(api):
    d = pair(api)
    api.phases.reserve("w", 1, 17, output_tokens=9)
    api.pending["w"] = dict(dispatch_rank=1, generated_tokens=0)
    assert remaining_work(api.policy, d, api.pending, dict(view(), inflight=[1, 2]), 23) == [(23, 0), (1, 8)]
    api.phases.entries["w"]["output_tokens"] = 1
    assert remaining_work(api.policy, d, api.pending, dict(view(), inflight=[1, 2]), 23)[1] == (1, 0)


@pytest.mark.parametrize(
    "case",
    [
        "lost",
        "extra",
        "inconsistent",
        "abort_requested",
        "preempted",
        "engine_error",
        "invalid_limit",
        "expired",
        "generation",
        "missing_spec",
        "output_overflow",
        "inflight",
        "no_budget",
        "prior",
        "capacity",
        "longer",
        "effective",
        "more_io",
        "long_queue",
        "pressure",
        "unhealthy",
    ],
)
def test_backlog_never_discounts_unknown_load_or_bypasses_guard(api, case):
    d = pair(api)
    lb = view()
    limit = 101
    if case == "lost":
        del api.pending["1"]
    elif case == "extra":
        lb["inflight"][1] += 1
    elif case == "inconsistent":
        d.store["decode_counts"][1] = 0
    elif case in ("abort_requested", "preempted", "engine_error"):
        api.pending["1"][case] = True
    elif case == "invalid_limit":
        api.phases.entries["1"]["output_tokens"] = None
    elif case == "expired":
        d.store["progress_ranks"][1] = False
    elif case == "generation":
        api.phases.entries["1"]["store_generation"] = ("old", 0)
    elif case == "missing_spec":
        api.discovery.ranks[1].execution = {}
    elif case == "output_overflow":
        api.pending["1"]["generated_tokens"] = 102
    elif case == "inflight":
        lb.pop("inflight")
    elif case == "no_budget":
        limit = 1
    elif case == "prior":
        api.pending["0"]["preempted"] = True
    elif case == "capacity":
        lb["kv_usage"][1] = 1.0
    elif case == "longer":
        d.matches[0] = 4
    elif case == "effective":
        d.matches[:] = [4, 4]
        d.effective_belief[1] = 0.9
    elif case == "more_io":
        d.reload_ms[1] += 0.1
    elif case == "long_queue":
        d.scores_ms[1] += 8
    elif case == "pressure":
        lb["scores"][1] += 1
    elif case == "unhealthy":
        api.policy.unhealthy_until[1] = time.monotonic() + 5
    joint_select(api.policy, d, lb, 9, limit, pending=api.pending)
    assert d.rank == 0 and d.store["joint"]["reason"] != "backlog"


def test_later_waiters_do_not_delay_an_earlier_producer(api):
    # Source ahead of several overlapping requests. The old all-other-work
    # estimate priced both followers ahead of source and rejected this window.
    for name, r in (("other", 0), ("other2", 0), ("source", 1), ("later", 1), ("last", 1)):
        api.phases.reserve(name, r, 9)
    progress(api, 0, row("other", "waiting", 9), row("other2", "waiting", 9))
    progress(api, 1, *(row(rid, "waiting", 9) for rid in ("source", "later", "last")))
    d = api.policy.decide(TOKENS)
    lb = view()
    joint_select(api.policy, d, lb, 9, 17)
    d.rank = 0
    d.store["joint"]["scores_ms"] = [20, 20]
    signature = api.policy.inflight_signature
    index = api.policy.inflight_prefixes
    index.reset(api.policy.store_confidence.generation)
    index.add("source", 1, signature)
    before = copy.deepcopy(d.queue_ms)
    producer_hint(api.policy, d, lb, signature, len(TOKENS))
    hint = d.store["inflight_prefix"]
    assert hint["queue_adjusted"] and hint["applied"] and hint["stage"] == "predicted"
    assert hint["ready_ms"] < hint["start_ms"]
    assert d.queue_ms == before and d.matches == [0, 0]
    assert d.rank == 1 and not api.discovery.index.values
    d.rank = 0
    d.store["joint"].update(backlog_ms=[0, 100], prior_rank=0, reason="backlog")
    producer_hint(api.policy, d, lb, signature, len(TOKENS))
    assert not d.store["inflight_prefix"]["applied"] and d.rank == 0


@pytest.mark.parametrize("case", ["missing", "preempted", "running", "generation", "ahead", "io"])
def test_estimated_window_never_subtracts_uncertain_or_prior_work(api, case):
    api.phases.reserve("other", 0, 9)
    ids = ["source", "later"]
    if case == "ahead":
        ids.reverse()
    for name in ids:
        api.phases.reserve(name, 1, 9)
    rows = [row("source", "waiting", 9), row("later", "waiting", 9)]
    if case == "missing":
        rows.pop()
    if case == "preempted":
        rows[-1]["preemptions"] = 1
    if case == "running":
        rows[-1]["phase"] = "prefill"
    if case == "generation":
        api.phases.entries["later"]["store_generation"] = ("wrong", 1)
    progress(api, 1, *rows)
    d = api.policy.decide(TOKENS)
    joint_select(api.policy, d, view(), 9, 1)
    if case == "io":
        d.store["pending_reload_ms"][1] = 12
    now = time.monotonic()
    if case != "io":
        assert _following_waiters(api.policy, now)["source"] == 0
    assert _producer_window(api.policy, d, 1, "source", 6, now, {}) == ("too_late", None)


@pytest.mark.parametrize("which", ["initial", "joint"])
def test_rerankers_share_one_batch_bound(api, which):
    from kvcompass_ascend.store_admission import within_batch

    d = pair(api)
    d.scores_ms = [10, 16, 17]
    d.store["joint"] = dict(reference_rank=0, prior_rank=1, scores_ms=[11, 17, 18])
    assert within_batch(api.cfg, d, 2, 9)
    costs = d.scores_ms if which == "initial" else d.store["joint"]["scores_ms"]
    costs[2] += 2
    assert not within_batch(api.cfg, d, 2, 9)
