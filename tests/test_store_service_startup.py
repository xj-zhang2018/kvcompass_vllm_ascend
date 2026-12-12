import json
from pathlib import Path

import pytest
from test_engine_state import layout

from kvcompass_ascend.config import Config


def test_calibration_pairs_use_the_same_prompt_with_guard_and_fresh_hbm(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import first_run_store_tiers as workflow

    path = tmp_path / "measure.json"
    path.write_text(json.dumps(Config().to_dict()))
    calls = []
    generation = [0]

    def invoke(script, command, *argv):
        calls.append((command, dict(zip(argv[::2], argv[1::2], strict=True))))

    def reset(client):
        generation[0] += 1
        calls.append(("reset", {}))

    monkeypatch.setattr(workflow, "run", invoke)
    monkeypatch.setattr(workflow, "prepare_lookahead", lambda *_: calls.append(("guard", {})))
    monkeypatch.setattr(workflow, "reset_local", reset)
    monkeypatch.setattr(workflow, "measurement_epoch", lambda *_: (1, 1.0))
    monkeypatch.setattr(
        workflow,
        "local_status",
        lambda *_: {"discovery": {"ranks": [{"recovery_generation": generation[0]}]}},
    )
    workflow.collect(tmp_path, tmp_path, object(), path, [128], 17, 0, 2)
    samples = [opts for op, opts in calls if op == "sample"]
    assert [o["--tier"] for o in samples] == ["hbm", "dram", "ssd", "hbm", "ssd", "dram"]
    for rep in range(2):
        group = samples[rep * 3 : rep * 3 + 3]
        assert {o["--hit-tokens"] for o in group} == {128}
        assert {o["--prompt-tokens"] for o in group} == {tmp_path / f"128-{rep}.tokens.json"}
    assert [opts["--tail-tokens"] for op, opts in calls if op == "prompt"] == [17, 17]
    assert [op for op, _ in calls].count("guard") == 6 and generation[0] == 4


def test_three_phases_share_layout_and_use_measured_costs_only(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from configure_from_log import generate_config, retarget_base
    from serve_store_tiers import launch

    for name in ("MMC_LOCAL_CONFIG_PATH", "MMC_META_CONFIG_PATH"):
        target = tmp_path / name
        target.touch()
        monkeypatch.setenv(name, str(target))
    monkeypatch.setenv("MODEL_PATH", str(tmp_path))
    monkeypatch.setenv("DP_SIZE", "2")
    monkeypatch.setenv("TP_SIZE", "4")
    monkeypatch.setenv("SERVED_MODEL_NAME", "probe")
    monkeypatch.setenv("KV_TRANSFER_CONFIG", '{"kv_connector_extra_config":{"channel":"host_shm"}}')
    base = retarget_base(Config(), workers=2, served_model="probe", namespace="v030-dp2")
    text = "\n".join(
        "KVCOMPASS_LAYOUT "
        + json.dumps(
            dict(
                layout(rank=r),
                vllm_version="0.30.0+empty",
                engine_state_enabled=True,
                engine_state_offload=True,
                ssd_enabled=True,
                cache_transfer_granularity=4,
                eagle_full_group_ids=[],
                sparse_event_adapter=True,
                store_hbm_prefix_alignment=2,
                store_use_eagle=False,
            )
        )
        for r in range(2)
    )
    bootstrap = launch("bootstrap", None, tmp_path / "bootstrap")
    assert bootstrap["KVCOMPASS_INPROCESS_MODE"] == "off" and bootstrap["KVCOMPASS_SSD_ENABLED"] == "1"
    m = generate_config(base, text, store_measurement=True)
    path = tmp_path / "measure.json"
    path.write_text(json.dumps(m.to_dict()))
    measure = launch("measure", path, tmp_path / "measure")
    assert measure["VLLM_SERVER_DEV_MODE"] == "1" and measure["KVCOMPASS_API_HOST"] == "127.0.0.1"
    assert measure["KVCOMPASS_ACTIVE_PASSTHROUGH"] == "1" and measure["KVCOMPASS_SSD_ENABLED"] == "0"
    costs = dict(config_sha256=m.fingerprint(), gamma_ms_per_token=0.016, ssd_gamma_ms_per_token=0.039)
    with pytest.raises(ValueError, match="must match"):
        generate_config(Config.load(path), text, store_costs={**costs, "config_sha256": "stale"})
    active = generate_config(Config.load(path), text, store_costs=costs)
    p = tmp_path / "active.json"
    p.write_text(json.dumps(active.to_dict()))
    env = launch("active", p, tmp_path / "active")
    assert env["KVCOMPASS_STORE_ROUTING"] == "adaptive"
    assert bootstrap["KVCOMPASS_STORE_ROUTING"] == measure["KVCOMPASS_STORE_ROUTING"] == "baseline"
    monkeypatch.setenv("KVCOMPASS_STORE_ROUTING", "baseline")
    assert launch("active", p, tmp_path / "baseline")["KVCOMPASS_STORE_ROUTING"] == "baseline"
    monkeypatch.setenv("KVCOMPASS_STORE_ROUTING", "typo")
    with pytest.raises(ValueError, match="KVCOMPASS_STORE_ROUTING"):
        launch("active", p, tmp_path / "bad")
    assert Config.load(p).engine_contract["cache_transfer_granularity"] == 4
    assert env["KVCOMPASS_ACTIVE_PASSTHROUGH"] == env["VLLM_SERVER_DEV_MODE"] == "0"
    assert env["KVCOMPASS_SSD_ENABLED"] == "1" and env["KVCOMPASS_API_HOST"] == "0.0.0.0"
    for phase in (bootstrap, measure, env):
        assert phase["KVCOMPASS_ENGINE_STATE_LOCAL_EVENTS"] == "1"
        assert json.loads(phase["KVCOMPASS_KV_EVENTS_CONFIG"]) == dict(
            enable_kv_cache_events=False, publisher="null"
        )
    assert active.upstream == "http://127.0.0.1:8811"
    assert json.loads(env["KV_TRANSFER_CONFIG"])["kv_connector_extra_config"] == dict(
        channel="host_shm",
        backend="memcache",
        load_async=True,
        use_layerwise=False,
        lookup_rpc_port="0",
    )
