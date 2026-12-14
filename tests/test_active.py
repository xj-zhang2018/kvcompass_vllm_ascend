"""R3 against the unchanged pinned native selector, completion and abort methods."""

import asyncio
import copy
import importlib.util
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import store
from test_discovery import metrics
from test_inprocess import batch, request, source_type

from kvcompass_ascend.inprocess import InProcessRuntime
from kvcompass_ascend.vllm_plugin import install


def active(cfg, tmp_path, **options):
    state = InProcessRuntime(
        cfg,
        tmp_path / "journal.jsonl",
        tmp_path / "status.json",
        {},
        mode="active",
        **{"budget_ms": 1000, **options},
    )
    state.policy.update_metrics(metrics())
    for rank in range(cfg.workers):
        state.discovery.heartbeat(rank)
    state.discovery.apply(1, store())
    state.discovery.apply(1, store(group=1))
    cls = source_type()
    install(cls, lambda *args: state)
    return cls(), state


def dispatch_rows(state):
    return [r for r in state.rows if r["type"] == "dispatch"]


def test_active_selects_warm_holder_restores_request_and_registers_exactly_once(cfg, tmp_path):
    client, state = active(cfg, tmp_path)
    req = request()
    original = copy.deepcopy(vars(req))
    assert client.get_core_engine_for_request(req) == client.core_engines[1]
    assert vars(req) == original
    assert client.reqs_in_flight == {"r": client.core_engines[1]}
    assert sum(client.engine_inflight.values()) == 1
    row = dispatch_rows(state)[0]
    assert row["routing_mode"] == "active" and row["recommended_rank"] == row["dispatch_rank"] == 1
    assert row["request_rank_restored"] and row["decision"]["matches"] == [0, 4]
    assert state.phases.entries["r"]["phase"] == "prefill"


@pytest.mark.asyncio
async def test_first_real_token_drops_prefill_cost_then_finish_and_abort_are_idempotent(cfg, tmp_path):
    client, state = active(cfg, tmp_path)
    client.get_core_engine_for_request(request())
    before = state.policy.reservations["r"][1]
    await client.process_engine_outputs(client, batch("r", 1, done=False, tokens=()))
    assert state.policy.reservations["r"][1] == before  # No release for an empty output frame.
    await client.process_engine_outputs(client, batch("r", 1, done=False))
    assert state.policy.reservations["r"] == (1, 1.0)
    assert state.phases.entries["r"]["phase"] == "decode"
    assert state.counters["prefill_released_on_first_token"] == 1
    await client.process_engine_outputs(client, batch("r", 1, done=False))
    assert state.counters["prefill_released_on_first_token"] == 1
    await client.abort_requests_async(["r"])
    assert client.aborts == [(["r"], client.core_engines[1])]
    assert "r" in client.reqs_in_flight  # Await native completion acknowledgment.
    assert not state.phases.entries and not state.policy.reservations
    await client.process_engine_outputs(client, batch("r", 1))
    await client.process_engine_outputs(client, batch("r", 1))
    assert not state.pending and not client.reqs_in_flight
    assert not any(client.engine_inflight.values())
    assert state.counters["reservation_created"] == state.counters["reservation_released"] == 1
    assert not any(state.policy.inflight_floor_ms)


@pytest.mark.asyncio
async def test_busy_holder_loses_and_first_token_releases_its_prefill_pressure(cfg, tmp_path):
    client, state = active(cfg, tmp_path)
    client.get_core_engine_for_request(request("busy", data_parallel_rank=1, prompt_token_ids=[9] * 40))
    assert state.policy.reservations["busy"] == (1, 41.0)
    chosen = client.get_core_engine_for_request(request("probe"))
    assert chosen == client.core_engines[0]
    assert dispatch_rows(state)[-1]["decision"]["matches"] == [0, 4]
    await client.process_engine_outputs(client, batch("probe", 0))
    await client.process_engine_outputs(client, batch("busy", 1, done=False))
    assert state.policy.reservations["busy"] == (1, 1.0)
    assert client.get_core_engine_for_request(request("again")) == client.core_engines[1]


@pytest.mark.parametrize(
    "gate",
    [
        "stale_metrics",
        "stale_events",
        "affinity_disabled",
        "index_unhealthy",
        "prompt_budget",
        "cut_budget",
        "engine_dead",
        "engine_status",
        "observer_disabled",
        "tracking_capacity",
        "time_budget",
    ],
)
def test_guard_falls_back_to_native_choice_without_residual_override(cfg, tmp_path, monkeypatch, gate):
    client, state = active(cfg, tmp_path)
    if gate == "stale_metrics":
        state.policy.metrics_at = 0
    elif gate == "stale_events":
        state.discovery.ranks[0].last_sync = 0
    elif gate == "affinity_disabled":
        state.cfg.affinity_enabled = False
    elif gate == "index_unhealthy":
        state.discovery.index.healthy = False
    elif gate == "prompt_budget":
        state.max_prompt_tokens = 2
    elif gate == "cut_budget":
        state.max_query_cuts = 1
    elif gate == "engine_dead":
        client.resources.engine_dead = True
    elif gate == "engine_status":
        client._engine_status = {1: {"status": "failed"}}
    elif gate == "observer_disabled":
        state.last_error = "previous observer error"
    elif gate == "tracking_capacity":
        state.max_pending = 0
    elif gate == "time_budget":
        monkeypatch.setattr("kvcompass_ascend.inprocess.measured_us", lambda start: 1000001)
    req = request()
    assert client.get_core_engine_for_request(req) == client.core_engines[0]
    row = dispatch_rows(state)[0]
    assert row["fallback_reason"] == gate and row["override_rank"] is None
    if gate == "stale_events":
        assert row["load_snapshot"]["stale_by_rank"] == ["event_ttl", None]
    assert row["routing_mode"] == "native" and req.data_parallel_rank is None
    assert sum(client.engine_inflight.values()) == 1


def test_manual_disable_file_is_polled_and_reversible_without_a_backend_restart(cfg, tmp_path):
    marker = tmp_path / "active.disable"
    client, state = active(cfg, tmp_path, disable_file=marker)
    marker.touch()
    state.poll_control()
    assert client.get_core_engine_for_request(request("disabled")) == client.core_engines[0]
    assert dispatch_rows(state)[-1]["fallback_reason"] == "manual_disable"
    marker.unlink()
    state.poll_control()
    assert client.get_core_engine_for_request(request("enabled")) == client.core_engines[1]
    assert not state.snapshot()["active_disabled_by_file"]


@pytest.mark.parametrize(
    "fields",
    [
        {"data_parallel_rank": 0},
        {"pooling_params": SimpleNamespace(engine_index=0)},
        {"cache_salt": "salt"},
        {"mm_features": [object()]},
        {"lora_request": object()},
    ],
)
def test_explicit_and_unsupported_requests_keep_the_native_dispatch_and_payload(cfg, tmp_path, fields):
    client, state = active(cfg, tmp_path)
    req = request(**fields)
    before = dict(vars(req))
    assert client.get_core_engine_for_request(req) == client.core_engines[0]
    assert vars(req) == before
    assert dispatch_rows(state)[0]["routing_mode"] == "native"
    assert sum(client.engine_inflight.values()) == 1
    if "data_parallel_rank" not in fields:
        assert not state.phases.entries  # Native inflight floor still covers unsupported work.
    assert state.policy.inflight_floor_ms == [1.0, 0.0]


def test_index_exception_disables_active_and_dispatches_natively_once(cfg, tmp_path):
    client, state = active(cfg, tmp_path)

    def corrupt(key):
        raise RuntimeError("index error")

    state.discovery.index.lookup = corrupt
    assert client.get_core_engine_for_request(request()) == client.core_engines[0]
    assert state.last_error and state.counters["observer_errors"] == 1
    assert sum(client.engine_inflight.values()) == 1 and not state.phases.entries
    client.get_core_engine_for_request(request("later"))
    assert dispatch_rows(state)[-1]["fallback_reason"] == "observer_disabled"


def test_native_selector_exception_restores_temporary_rank_without_retry(cfg, tmp_path):
    # Restore is tested even when the audited native body raises while reading the chosen engine.
    client, state = active(cfg, tmp_path)

    class RaisingList(list):
        def __getitem__(self, key):
            if key == 1:
                raise RuntimeError("native selector fault")
            return super().__getitem__(key)

    client.core_engines = RaisingList(client.core_engines)
    req = request()
    with pytest.raises(RuntimeError, match="native selector fault"):
        client.get_core_engine_for_request(req)
    assert req.data_parallel_rank is None
    assert not client.reqs_in_flight and not state.phases.entries


@pytest.mark.asyncio
async def test_send_failure_releases_own_estimate_without_rewriting_native_inflight(cfg, tmp_path):
    client, state = active(cfg, tmp_path)
    client.fail_send = True
    with pytest.raises(RuntimeError, match="native send failure"):
        await client.add_request_async(request())
    assert not state.pending and not state.phases.entries and not state.policy.reservations
    assert client.engine_inflight[client.core_engines[1]] == 1
    await client.process_engine_outputs(client, batch("r", 1))
    assert not client.reqs_in_flight and not any(client.engine_inflight.values())


@pytest.mark.parametrize("options", [{"budget_ms": 0}, {"budget_ms": float("nan")}, {"max_query_cuts": 0}])
def test_invalid_active_options_fail_before_any_hook_can_select_a_rank(cfg, tmp_path, options):
    with pytest.raises(ValueError):
        active(cfg, tmp_path, **options)


@pytest.mark.asyncio
async def test_cancelled_native_send_propagates_and_releases_active_work(cfg, tmp_path):
    client, state = active(cfg, tmp_path)

    class CancelSend:
        def __bool__(self):
            raise asyncio.CancelledError()

    client.fail_send = CancelSend()
    with pytest.raises(asyncio.CancelledError):
        await client.add_request_async(request())
    assert not state.pending and not state.phases.entries and not state.policy.reservations
    assert client.engine_inflight[client.core_engines[1]] == 1
    await client.process_engine_outputs(client, batch("r", 1))
    assert not any(client.engine_inflight.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", ["abort", "error"])
async def test_unsuccessful_requests_do_not_poison_cache_belief(cfg, tmp_path, failed):
    client, state = active(cfg, tmp_path)
    client.get_core_engine_for_request(request())
    result = batch("r", 1, cached=0)
    if failed == "abort":
        await client.abort_requests_async(["r"])
    else:
        result.outputs[0].finish_reason = 3
    await client.process_engine_outputs(client, result)
    assert state.policy.belief == [1.0, 1.0]
    assert not state.phases.entries and not state.pending


@pytest.mark.asyncio
@pytest.mark.parametrize("completion", [False, True])
async def test_server_r3_assessment_requires_real_lifecycle_and_rejects_broken_evidence(
    cfg, tmp_path, monkeypatch, completion
):
    if completion:
        from kvcompass_ascend.config import with_completion_reservation

        cfg = with_completion_reservation(cfg)
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("smoke_active", scripts / "smoke_active.py")
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)
    client, state = active(cfg, tmp_path)
    cases = []

    def dispatch(name, **fields):
        rid = uuid.uuid4().hex
        chosen = client.get_core_engine_for_request(request(rid, **fields))
        cases.append({"case": name, "id": rid, "cached_tokens": 4, "text": "deterministic"})
        return rid, client.core_engines.index(chosen)

    async def done(name, **fields):
        rid, rank = dispatch(name, **fields)
        if name == "abort":
            await client.abort_requests_async([rid])
        await client.process_engine_outputs(client, batch(rid, rank))

    await done("warm", data_parallel_rank=1)
    await done("idle")
    busy_id, busy_rank = dispatch("busy_0", data_parallel_rank=1, prompt_token_ids=[9] * 40)
    assert state.snapshot()["phase_reservations"]["prefill_counts"] == [0, 1]
    await done("busy_probe")
    await client.process_engine_outputs(client, batch(busy_id, busy_rank))
    for rank in range(2):
        await done(f"explicit_{rank}", data_parallel_rank=rank)
    await done("salt", cache_salt="unique")
    await done("stream")
    await done("abort")
    state.active_disabled_by_file = True
    await done("disabled")
    state.active_disabled_by_file = False
    await done("resumed")
    args = SimpleNamespace(
        workers=2,
        busy_requests=1,
        warm_rank=1,
        minimum_hit=4,
        expect_reservation_release=cfg.prefill_reservation_release,
    )
    rows, status = list(state.rows), state.snapshot()
    result = smoke.assess(rows, status, cases, args, state.started_at, True)
    assert result["passed"], result["checks"]
    if completion:
        assert not smoke.assess(
            rows, {**status, "prefill_reservation_release": "first_token"}, cases, args, 0, True
        )["passed"]
        broken = copy.deepcopy(rows)
        next(r for r in broken if r["type"] == "phase")["after_ms"] = 0
        assert not smoke.assess(broken, status, cases, args, 0, True)["passed"]
    assert not smoke.assess([], {}, [], args, 0, False)["passed"]
    for field, value, check in (
        ("engine_index", 9, "actual_engines_match_dispatch"),
        ("actual_cached_tokens", 0, "engine_cached_feedback"),
    ):
        broken = copy.deepcopy(rows)
        idle = next(c for c in cases if c["case"] == "idle")
        smoke.correlated(broken, idle, "finish")[0][field] = value
        assessment = smoke.assess(broken, status, cases, args, state.started_at, True)
        assert not assessment["passed"] and not assessment["checks"][check]
