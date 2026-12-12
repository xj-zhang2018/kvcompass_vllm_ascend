"""Exercise tier, phase and feedback accounting through routing and the pinned vLLM selector."""

import json
import time
from types import SimpleNamespace

import pytest
from test_discovery import metrics
from test_inprocess import batch, request, source_type
from test_shared_store import POOL, TOKENS, seed, tier_layout
from test_tier_routing_cost import enable_tiers

from kvcompass_ascend.engine_state import layout_contract
from kvcompass_ascend.inprocess import InProcessRuntime
from kvcompass_ascend.store_progress import StoreProgress
from kvcompass_ascend.vllm_plugin import install


def runtime(cfg, tmp_path, mode="adaptive"):
    enable_tiers(cfg)
    cfg.cut_mode = "observed"
    cfg.engine_contract = layout_contract(tier_layout(0))
    state = InProcessRuntime(
        cfg,
        tmp_path / "journal.jsonl",
        tmp_path / "status.json",
        {},
        mode="active",
        store_routing=mode,
        budget_ms=1000,
    )
    state.policy.update_metrics(metrics())
    for r, slot in enumerate(state.discovery.ranks):
        slot.store_identity = POOL
        slot.layout_verified = True
        slot.coverage = "complete"
        slot.contract = cfg.engine_contract
        slot.engine_epoch = f"epoch-{r}"
        slot.tier_observed_at = time.monotonic()
        slot.tier_valid_until = time.monotonic() + 10
        state.discovery.heartbeat(r)
        progress(state, r)
    return state


def progress(state, rank, *requests, **values):
    now = time.monotonic()
    snapshot = dict(
        available=True,
        schema="store-progress-v1",
        engine_epoch=f"epoch-{rank}",
        observed_monotonic=now,
        received_monotonic=now,
        revision=1,
        requests=list(requests),
    )
    state.engine_progress(rank, {**snapshot, **values})


def row(rid, phase, remaining, *, external=0, elapsed=None, context=0):
    return dict(
        request_id=rid,
        prompt_tokens=len(TOKENS),
        phase=phase,
        remaining_prefill_tokens=remaining,
        context_tokens=context,
        external_tokens=external,
        load_elapsed_ms=elapsed,
    )


@pytest.mark.parametrize("medium,idx", [("CPU", 0), ("SSD", 1)])
def test_shared_congestion_disappears_on_receive_and_trains_once(cfg, tmp_path, medium, idx):
    state = runtime(cfg, tmp_path)
    seed(state.discovery, 0, medium)

    def decide():
        return state.policy.decide(TOKENS)

    initial = decide()
    assert initial.reload_ms == initial.store["static_reload_ms"]
    state.phases.reserve("a", 0, len(TOKENS), initial)
    concurrent = decide()
    assert concurrent.rank == 1
    assert concurrent.store["external_sources"] == [0, 0]
    assert concurrent.store["pressure"][1][idx] == 0.5
    assert concurrent.reload_ms[1] == initial.reload_ms[1]  # no feedback yet
    state.phases.reserve("b", 1, len(TOKENS), concurrent)
    progress(state, 1, row("b", "loading", 1, external=8))
    assert decide().store["pending_reload_ms"][1] == concurrent.reload_ms[1]
    received = row("b", "prefill", 1, external=8, elapsed=1000)
    progress(state, 1, received)
    progress(state, 1, received)
    store = decide().store
    assert store["pending_reload_ms"][1] == 0 and store["prefill_ms"][1] == 1
    assert store["feedback_by_tier"][idx] == 1 and store["feedback_by_tier"][1 - idx] == 0
    assert store["excess_by_tier"][idx] == pytest.approx(cfg.belief_alpha)
    assert store["excess_by_tier"][1 - idx] == 0
    assert decide().reload_ms[1] > initial.reload_ms[1]
    state.phases.release("a")
    assert decide().reload_ms == initial.reload_ms
    state.phases.first_token("b")
    assert decide().store["decode_counts"] == [0, 1]
    state.phases.release("b")
    assert decide().queue_ms == [0, 0]


@pytest.mark.parametrize("mode", ["phases", "adaptive"])
def test_phase_reconciliation_keeps_unseen_reservations_and_tracks_context(cfg, tmp_path, mode):
    state = runtime(cfg, tmp_path, mode)
    seed(state.discovery, 0, "CPU")
    for rank in range(2):
        state.phases.reserve(str(rank), rank, len(TOKENS))
        state.phases.first_token(str(rank))
        progress(state, rank, row(str(rank), "decode", 0, context=45 if rank == 0 else 9), step_ms=12)
    decision = state.policy.decide(TOKENS)
    assert decision.rank == 1
    assert decision.store["decode_counts"] == [1, 1]
    assert decision.store["decode_ms"] == pytest.approx([16, 8])
    state.phases.reserve("new", 1, 37)
    state.phases.reserve("waiting", 1, 19)
    progress(state, 1, row("1", "decode", 0, context=9), dict(row("new", "prefill", 3), prompt_tokens=37))
    assert state.policy.decide(TOKENS).store["prefill_ms"] == [0, 22]
    progress(state, 1, row("1", "decode", 0), engine_epoch="wrong")
    assert state.policy.decide(TOKENS).store["prefill_ms"] == [0, 56]
    progress(state, 1, observed_monotonic=time.monotonic() - 60)
    assert not state.policy.decide(TOKENS).store["progress_ranks"][1]


@pytest.mark.parametrize("case", ["mixed", "mismatch", "preemption", "nan", "other_pool"])
def test_no_unverified_transfer_feedback(cfg, tmp_path, case):
    state = runtime(cfg, tmp_path)
    seed(state.discovery, 0, "SSD")
    state.phases.reserve("a", 0, len(TOKENS), state.policy.decide(TOKENS))
    entry = state.phases.reserve("b", 1, len(TOKENS), state.policy.decide(TOKENS))
    assert entry["store_pressure"][1] > 0
    sample = row("b", "prefill", 1, external=8, elapsed=200)
    if case == "mixed":
        state.phases.entries["b"]["store_tokens"] = (4, 4)
    if case == "mismatch":
        sample["external_tokens"] = 6
    if case == "preemption":
        sample["preemptions"] = 1
    if case == "nan":
        sample["load_elapsed_ms"] = float("nan")
    if case == "other_pool":
        state.discovery.ranks[1].store_identity = "a" * 64
    progress(state, 1, sample)
    assert state.policy.store_load.feedback == [0, 0]


def test_decode_preemption_replays_output_and_overrides_api_phase(cfg, tmp_path):
    state = runtime(cfg, tmp_path)
    state.phases.reserve("r", 0, len(TOKENS))
    state.phases.first_token("r")
    req = SimpleNamespace(
        request_id="r",
        num_prompt_tokens=len(TOKENS),
        num_tokens=29,
        num_computed_tokens=0,
        num_preemptions=1,
        num_in_flight_tokens=3,
        num_stale_output_tokens=3,
        status=SimpleNamespace(name="PREEMPTED"),
    )
    scheduler = SimpleNamespace(requests={"r": req}, finished_recving_kv_req_ids=set())
    record = StoreProgress().sample(scheduler)["requests"][0]
    progress(state, 0, record)
    decision = state.policy.decide(TOKENS)
    assert decision.store["prefill_ms"] == [28, 0]
    assert decision.store["decode_counts"] == [0, 0]


@pytest.mark.parametrize("mode,expected", [("phases", 1), ("adaptive", 0)])
def test_congestion_can_change_rank_without_altering_coverage(cfg, tmp_path, mode, expected):
    state = runtime(cfg, tmp_path, mode)
    seed(state.discovery, 0, "CPU")
    seed(state.discovery, 0, "GPU")
    if mode == "adaptive":
        state.policy.store_load.extra[0] = 1.0  # already measured DRAM contention
    state.phases.reserve("hot", 0, len(TOKENS))
    state.phases.first_token("hot")
    progress(state, 0, row("hot", "decode", 0, context=13), step_ms=4.5)
    state.phases.reserve("cold", 1, len(TOKENS), state.policy.decide(TOKENS))
    decision = state.policy.decide(TOKENS)
    assert decision.tier_tokens == [(8, 0, 0), (0, 8, 0)]
    assert decision.queue_ms == [4.5, 2]
    assert decision.store["static_reload_ms"] == [0, 2]
    assert decision.rank == expected
    assert decision.reload_ms == [0, 3 if mode == "adaptive" else 2]


def test_active_default_and_measurement_isolation(monkeypatch):
    from kvcompass_ascend.store_load import configured_store_mode

    monkeypatch.delenv("KVCOMPASS_STORE_ROUTING", raising=False)
    monkeypatch.setenv("KVCOMPASS_INPROCESS_MODE", "active")
    monkeypatch.setenv("KVCOMPASS_SSD_ENABLED", "1")
    assert configured_store_mode() == "adaptive"
    monkeypatch.setenv("KVCOMPASS_SSD_ENABLED", "0")
    assert configured_store_mode() == "baseline"


@pytest.mark.asyncio
async def test_active_selector_lifecycle_and_audit(cfg, tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from audit_store_routing import assess

    state = runtime(cfg, tmp_path)
    seed(state.discovery, 0, "CPU")
    cls = source_type()
    install(cls, lambda *args: state)
    client = cls()
    for rid in ("first", "next"):
        client.get_core_engine_for_request(request(rid, prompt_token_ids=TOKENS))
    assert state.pending["first"]["dispatch_rank"] == 0
    assert state.pending["next"]["dispatch_rank"] == 1
    for rank, rid in enumerate(("first", "next")):
        response = batch(rid, rank, cached=8)
        stats = response.outputs[0].prefill_stats
        stats.num_local_cached_tokens = 0
        stats.num_external_cached_tokens = 8
        await client.process_engine_outputs(client, response)
    assert not state.phases.entries and not state.pending
    state.flush()
    report = assess(
        [json.loads(line) for line in state.journal.read_text().splitlines()],
        json.loads(state.status_path.read_text()),
        expected_requests=2,
    )
    assert report["integrity"]["passed"]
    assert report["coverage"]["cross_rank_selected_with_external_hit"] == 1
    # No async receipt timing in this fixture. An untrained medium stays at fit.
    assert report["coverage"]["adjusted_with_external_hit"] == 0
    assert report["prediction"]["external"]["mean_absolute_error_tokens"] == 0


def test_cold_routing_preserves_native_when_busier_without_decode_advantage(cfg, tmp_path):
    from kvcompass_ascend.active import affinity_admission

    state = runtime(cfg, tmp_path)
    decision = state.policy.decide(TOKENS)
    assert not any(decision.matches)
    rank, native = decision.rank, 1 - decision.rank
    view = dict(rank=native, scores=[0, 0])
    view["scores"][rank] = 2
    assert affinity_admission(state.policy, decision, view)[0] == "cold_native_pressure"
    decision.store["decode_ms"][native] = 12
    assert affinity_admission(state.policy, decision, view)[0] is None
    decision.store["decode_ms"][native] = 0
    decision.matches[rank] = 4
    assert affinity_admission(state.policy, decision, view)[0] is None
    decision.matches[rank] = 0
    state.policy.unhealthy_until[native] = time.monotonic() + 10
    assert affinity_admission(state.policy, decision, view)[0] is None
