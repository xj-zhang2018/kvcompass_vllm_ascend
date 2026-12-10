"""Completion-held work affects routing without falsifying phases or native lifecycle counters."""

import copy
import hashlib
import importlib.util
import json
from dataclasses import asdict
from pathlib import Path

import pytest
from test_active import active, dispatch_rows
from test_inprocess import batch, request

from kvcompass_ascend.config import Config, with_completion_reservation
from kvcompass_ascend.inprocess import InProcessRuntime
from kvcompass_ascend.service import create_app


def script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_existing_controls_keep_their_default_semantics_and_canonical_fingerprint(cfg):
    cfg.upstream = "http://127.0.0.1:2411"  # Original deployment used to pin this digest.
    original = asdict(cfg)
    original.pop("prefill_reservation_release")
    original.pop("affinity_native_pressure_guard")
    original.pop("affinity_native_gain_guard")
    for name in (
        "ssd_enabled",
        "ssd_gamma_ms_per_token",
        "engine_state_offload",
        "engine_state_host",
        "engine_state_base_port",
        "engine_state_period_s",
        "engine_state_timeout_s",
        "engine_contract",
        "native_filter_bits",
        "hbm_load_mode",
        "hbm_load_model",
    ):
        original.pop(name)
    expected = hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest()
    assert cfg.to_dict() == original and cfg.fingerprint() == expected
    # Frozen using the same control on the pre-tier branch (7c49a0d).
    assert cfg.fingerprint() == "b6ffeb4c7090c3f6a726a9cab4a9448c6c6acc329f6c6888046004bbf9802b30"
    assert cfg.prefill_reservation_release == "first_token"


def test_generator_changes_only_lifetime_and_preserves_source_and_overwrite_protection(cfg, tmp_path):
    source, target = tmp_path / "v5.json", tmp_path / "nested/v6.json"
    source.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    original = source.read_bytes()
    result = script("configure_completion_reservation").run(source, target)
    expected = {**cfg.to_dict(), "prefill_reservation_release": "completion"}
    candidate = Config.load(target)
    assert candidate.to_dict() == expected and cfg.prefill_reservation_release == "first_token"
    assert result["changed_fields"] == ["prefill_reservation_release"]
    assert result["source_config_sha256"] == cfg.fingerprint()
    assert result["candidate_config_sha256"] == candidate.fingerprint() != cfg.fingerprint()
    assert source.read_bytes() == original
    saved = target.read_bytes()
    with pytest.raises(ValueError, match="already exists"):
        script("configure_completion_reservation").run(source, target)
    assert target.read_bytes() == saved


@pytest.mark.parametrize("fault", ["beta", "admission", "phase", "policy", "already_completion"])
def test_generator_refuses_to_mix_factors(cfg, fault):
    if fault == "beta":
        cfg.beta_ms_per_token = [1.0, 2.0]
    elif fault == "admission":
        cfg.affinity_admission_enabled = True
    elif fault == "phase":
        from test_phase_load import enable

        enable(cfg)
    elif fault == "policy":
        cfg.policy = "least_load"
    else:
        cfg.prefill_reservation_release = "completion"
    with pytest.raises(ValueError):
        with_completion_reservation(cfg)


def test_completion_mode_rejects_proxy_shadow_and_unknown_lifetimes(cfg, tmp_path):
    cfg = with_completion_reservation(cfg)
    with pytest.raises(ValueError, match="in-process active"):
        create_app(cfg, start_background=False)
    with pytest.raises(ValueError, match="in-process active"):
        InProcessRuntime(cfg, tmp_path / "journal", tmp_path / "status", {}, mode="shadow")
    cfg.prefill_reservation_release = "done"
    with pytest.raises(ValueError, match="first_token or completion"):
        cfg.validate()


@pytest.mark.asyncio
@pytest.mark.parametrize("completion,chosen", [(False, 1), (True, 0)])
async def test_held_cold_work_changes_routing_but_not_physical_phase_or_single_dispatch(
    cfg, tmp_path, completion, chosen
):
    if completion:
        cfg = with_completion_reservation(cfg)
    client, runtime = active(cfg, tmp_path)
    busy = request("busy", data_parallel_rank=1, prompt_token_ids=[9] * 40)
    client.get_core_engine_for_request(busy)
    before = runtime.policy.reservations["busy"][1]
    await client.process_engine_outputs(client, batch("busy", 1, done=False, tokens=()))
    assert runtime.policy.reservations["busy"][1] == before == 41
    await client.process_engine_outputs(client, batch("busy", 1, done=False))
    snap = runtime.snapshot()
    assert snap["prefill_reservation_release"] == cfg.prefill_reservation_release
    assert snap["phase_reservations"]["prefill_counts"] == [0, 0]
    assert snap["phase_reservations"]["prefill_work_ms"] == [0, 0]
    assert snap["phase_reservations"]["decode_counts"] == [0, 1]
    assert snap["phase_reservations"]["retained_prefill_ms"] == [0, 40 if completion else 0]
    assert runtime.policy.reservations["busy"][1] == (41 if completion else 1)
    await client.process_engine_outputs(client, batch("busy", 1, done=False))
    phase_rows = [r for r in runtime.rows if r["type"] == "phase"]
    assert len(phase_rows) == 1
    assert phase_rows[0]["before_ms"] == 41
    assert phase_rows[0]["after_ms"] == (41 if completion else 1)
    probe = request("probe")
    original = copy.deepcopy(vars(probe))
    assert client.get_core_engine_for_request(probe) == client.core_engines[chosen]
    row = dispatch_rows(runtime)[-1]
    assert row["routing_mode"] == "active" and row["fallback_reason"] is None
    assert row["load_snapshot"]["retained_prefill_ms"] == [0, 40 if completion else 0]
    assert vars(probe) == original and sum(client.engine_inflight.values()) == 2
    await client.process_engine_outputs(client, batch("probe", chosen, cached=0 if chosen == 0 else 4))
    await client.process_engine_outputs(client, batch("busy", 1, cached=0))
    # Once completed, the warm holder can win again; retained costs do not leak.
    assert client.get_core_engine_for_request(request("again")) == client.core_engines[1]
    await client.process_engine_outputs(client, batch("again", 1))
    assert runtime.counters["dispatches"] == runtime.counters["finished"] == 3
    assert runtime.counters["reservation_created"] == runtime.counters["reservation_released"] == 3
    assert not runtime.pending and not runtime.phases.entries and not runtime.policy.reservations
    assert not client.reqs_in_flight and not any(client.engine_inflight.values())
    profile = script("analyze_router_log").analyze(list(runtime.rows))
    lifecycle = profile["reservation_lifecycle"]
    assert lifecycle["transition_policies"] == {cfg.prefill_reservation_release: 3}
    assert lifecycle["retained_prefill_ms_at_first_token"]["max"] == (40 if completion else 0)
    assert lifecycle["release_reasons"] == {"finish": 3}
    assert profile["phase_pressure"]["integrity_passed"]
    assert profile["phase_pressure"]["coverage"] == 1
    assert profile["phase_pressure"]["per_rank"]["1"]["dispatch_retained_prefill_ms"]["max"] == 0
    if completion:
        assert runtime.counters["prefill_retained_on_first_token"] == 3
        assert runtime.counters["prefill_released_on_first_token"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("terminal", ["finish", "abort", "error"])
async def test_terminal_paths_release_retained_work_once_and_preserve_native_ack(
    cfg, tmp_path, first, terminal
):
    client, runtime = active(with_completion_reservation(cfg), tmp_path)
    client.get_core_engine_for_request(request("r", data_parallel_rank=1, prompt_token_ids=[9] * 40))
    if first:
        await client.process_engine_outputs(client, batch("r", 1, done=False, cached=0))
        assert runtime.policy.reservations["r"][1] == 41
    result = batch("r", 1, cached=0, tokens=())
    if terminal == "abort":
        await client.abort_requests_async(["r"])
        await client.abort_requests_async(["r"])
        assert "r" in client.reqs_in_flight and sum(client.engine_inflight.values()) == 1
        assert not runtime.policy.reservations
    elif terminal == "error":
        result.outputs[0].finish_reason = 3
    await client.process_engine_outputs(client, result)
    await client.process_engine_outputs(client, result)
    assert runtime.counters["reservation_created"] == runtime.counters["reservation_released"] == 1
    assert runtime.counters["dispatches"] == runtime.counters["finished"] == 1
    assert not runtime.pending and not runtime.phases.entries and not runtime.policy.reservations
    assert not client.reqs_in_flight and not any(client.engine_inflight.values())
    assert not any(runtime.phases.snapshot()["retained_prefill_ms"])
    assert runtime.policy.belief == [1.0, 1.0]


@pytest.mark.asyncio
async def test_send_failure_and_close_drop_only_own_completion_reservations(cfg, tmp_path):
    client, runtime = active(with_completion_reservation(cfg), tmp_path)
    client.fail_send = True
    with pytest.raises(RuntimeError, match="native send failure"):
        await client.add_request_async(request("send", data_parallel_rank=1))
    assert not runtime.pending and not runtime.phases.entries and not runtime.policy.reservations
    assert client.engine_inflight[client.core_engines[1]] == 1
    await client.process_engine_outputs(client, batch("send", 1))
    client.fail_send = False
    client.get_core_engine_for_request(request("close", data_parallel_rank=1))
    await client.process_engine_outputs(client, batch("close", 1, done=False))
    runtime.close()
    runtime.close()
    assert not runtime.phases.entries and not runtime.policy.reservations
    assert client.engine_inflight[client.core_engines[1]] == 1
    await client.process_engine_outputs(client, batch("close", 1))
    assert not client.reqs_in_flight and not any(client.engine_inflight.values())
    assert runtime.counters["reservation_created"] == runtime.counters["reservation_released"] == 2
