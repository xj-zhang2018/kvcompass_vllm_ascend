"""The main model and the speculative runner can have opposite eager settings."""

import json
from pathlib import Path

import pytest

from kvcompass_ascend.engine_state import layout_contract


@pytest.fixture
def reference(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import store_reference

    return store_reference


def make_log(folder, *, eager=False, blocks=44, bad_rank=None):
    folder.mkdir(exist_ok=True)
    args = {
        "model": "/local/model",
        "served_model_name": ["example"],
        "max_num_seqs": 16,
        "max_model_len": 8192,
        "max_num_batched_tokens": 1024,
        "tensor_parallel_size": 2,
        "data_parallel_size": 2,
        "data_parallel_size_local": 2,
        "enable_prefix_caching": True,
        "mamba_cache_mode": "align",
        "async_scheduling": True,
        "gpu_memory_utilization": 0.75,
        "speculative_config": {"method": "mtp", "num_speculative_tokens": 3, "enforce_eager": True},
        "additional_config": {"enable_cpu_binding": True},
        "mm_processor_cache_gb": 0.0,
        "hf_overrides": {"text_config": {"rope_parameters": {"rope_type": "yarn", "factor": 4.0}}},
    }
    mode = "NONE" if eager else "FULL_DECODE_ONLY"
    if not eager:
        args["compilation_config"] = {"cudagraph_mode": mode, "cudagraph_capture_sizes": [1, 6, 24]}
    rows = [
        f"INFO non-default args: {args!r}",
        f"Initializing a V1 LLM engine (v0.30.0) with config: enforce_eager={eager}",
        f"(Worker_TP0) INFO [pool_worker.py:1240] num_blocks: {blocks}",
    ]
    for rank in range(2):
        rows.append(
            "KVCOMPASS_LAYOUT "
            + json.dumps(
                {
                    "rank": rank,
                    "capacity": {"num_blocks": blocks},
                    "execution": {
                        "enforce_eager": eager,
                        "cudagraph_mode": mode,
                        "speculative_enforce_eager": True,
                        "num_speculative_tokens": 1 if rank == bad_rank else 3,
                    },
                }
            )
        )
    log = folder / "vllm.log"
    log.write_text("\n".join(rows))
    return log


def test_match_all_phases_and_reject_wrong_calibration(reference, tmp_path, monkeypatch):
    log = make_log(tmp_path / "bootstrap")
    profile = reference.read_profile(log)
    env = {"MODEL_PATH": "/local/model", "EXECUTION_MODE": "eager"}
    with pytest.raises(ValueError, match="EXECUTION_MODE"):
        reference.configure(profile, env)
    assert env["EXECUTION_MODE"] == "eager" and "DP_SIZE" not in env
    del env["EXECUTION_MODE"]
    flags = reference.configure(profile, env)
    assert env["EXECUTION_MODE"] == "graph"
    assert json.loads(env["COMPILATION_CONFIG"])["cudagraph_capture_sizes"] == [1, 6, 24]
    assert json.loads(env["SPECULATIVE_CONFIG"])["enforce_eager"] is True
    assert env["MAX_NUM_BATCHED_TOKENS"] == "1024"
    assert "--additional-config" in flags and "--hf-overrides" in flags
    cfg = type("Config", (), {"engine_contract": dict(profile)})
    monkeypatch.setattr(reference.Config, "load", lambda _: cfg)
    reference.check_calibration(profile, tmp_path / "active.json")
    cfg.engine_contract["pool_blocks"] += 1
    with pytest.raises(ValueError, match="pool_blocks"):
        reference.check_calibration(profile, tmp_path / "active.json")
    cfg.engine_contract["pool_blocks"] -= 1
    make_log(log.parent, eager=True)
    with pytest.raises(ValueError, match="mode"):
        reference.check_calibration(profile, tmp_path / "active.json")


def test_verify_layout_on_each_rank_and_fail_closed(reference, tmp_path):
    profile = reference.read_profile(make_log(tmp_path / "ref"))
    run = tmp_path / "active"
    make_log(run, bad_rank=1)
    with pytest.raises(ValueError, match="conflicting"):
        reference.verify_run(run, profile)
    assert not (run / "execution-verified.json").exists()
    make_log(run, blocks=32)
    with pytest.raises(ValueError, match="pool_blocks"):
        reference.verify_run(run, profile)
    make_log(run)
    reference.verify_run(run, profile)
    assert json.loads((run / "execution-verified.json").read_text())["ranks"] == [0, 1]


def test_reject_untrusted_and_ambiguous_values(reference, tmp_path):
    log = make_log(tmp_path)
    baseline = log.read_text()
    profile = reference.read_profile(log)
    with pytest.raises(ValueError, match="MODEL_PATH"):
        reference.configure(profile, {"MODEL_PATH": "/other/model"})
    with pytest.raises(ValueError, match="REMOVE|remove"):
        reference.configure(profile, {"MODEL_PATH": "/local/model", "NUM_GPU_BLOCKS_OVERRIDE": "99"})
    for bad in (
        baseline + "\n[pool_worker.py:14] num_blocks: 22",
        baseline.replace("'rope_type': 'yarn'", "'unsupported': 1"),
        baseline.replace("'enable_cpu_binding': True", "'other_option': 1"),
        baseline.replace("'method': 'mtp'", "'method': 'custom'"),
        baseline.replace("'model': '/local/model'", "'model': some_function()"),
    ):
        log.write_text(bad)
        with pytest.raises(ValueError):
            reference.read_profile(log)


def test_execution_diagnostics_do_not_silently_rebind_cache_contract():
    from test_engine_state import layout

    raw = layout()
    assert layout_contract(raw) == layout_contract(dict(raw, execution={"enforce_eager": True}))


def test_reference_reaches_vllm_argv_without_forcing_target_eager(reference, tmp_path):
    import os
    import shutil
    import subprocess
    import sys

    if not shutil.which("bash") or os.name != "posix":
        pytest.skip("target launcher requires Bash")
    model = tmp_path / "directory with spaces"
    model.mkdir()
    log = make_log(tmp_path)
    log.write_text(log.read_text().replace("/local/model", str(model)))
    executable = tmp_path / "vllm"
    executable.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$*" == "serve --help=all" ]]; then\n'
        "echo --device-ids --kv-events-config --enable-prompt-tokens-details "
        "--mamba-cache-mode --scheduler-cls\n"
        "else\n"
        "printf '%s\\n' \"$@\"\n"
        "fi\n"
    )
    executable.chmod(0o755)
    env = {key: value for key, value in os.environ.items() if not key.startswith("KVCOMPASS_")}
    env.update(
        PATH=str(tmp_path) + os.pathsep + env["PATH"],
        MODEL_PATH=str(model),
        KVCOMPASS_STORE_REFERENCE_LOG=str(log),
        MMC_META_CONFIG_PATH=str(log),
        MMC_LOCAL_CONFIG_PATH=str(log),
        DEVICE_IDS="0,1,2,3",
    )
    for key in (
        "EXECUTION_MODE",
        "DP_SIZE",
        "TP_SIZE",
        "SPECULATIVE_CONFIG",
        "COMPILATION_CONFIG",
        "MAX_NUM_BATCHED_TOKENS",
        "MAX_NUM_SEQS",
        "MAX_MODEL_LEN",
        "GPU_MEMORY_UTILIZATION",
    ):
        env.pop(key, None)
    run = tmp_path / "run"
    result = subprocess.run(
        [sys.executable, "scripts/serve_store_tiers.py", "bootstrap", "--run", str(run)],
        check=True,
        text=True,
        capture_output=True,
        env=env,
    )
    args = result.stdout.splitlines()
    assert "--enforce-eager" not in args
    assert args[args.index("--port") + 1] == "8811" and str(model) in args
    assert json.loads(args[args.index("--speculative-config") + 1])["enforce_eager"]
    assert json.loads(args[args.index("--compilation-config") + 1])["cudagraph_capture_sizes"] == [1, 6, 24]
    assert json.loads(args[args.index("--additional-config") + 1])["enable_cpu_binding"]
    assert json.loads(args[args.index("--hf-overrides") + 1])["text_config"]["rope_parameters"]["factor"] == 4
    assert json.loads((run / reference.RECEIPT).read_text()) == reference.read_profile(log)


def test_benchmark_preflight_validates_reference_without_inference(reference, tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace as NS

    import check_store_service as probe

    log = make_log(tmp_path)
    config = NS(
        ssd_enabled=True,
        engine_state_offload=True,
        workers=2,
        served_model="example",
        upstream="http://127.0.0.1:8811",
        request_timeout_s=10,
    )
    monkeypatch.setattr(probe.Config, "load", lambda _: config)
    monkeypatch.setattr(probe.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "probe",
            "--config",
            "active.json",
            "--run",
            str(tmp_path),
            "--before-benchmark",
            "--expect-routing",
            "adaptive",
        ],
    )
    status = dict(
        mode="active",
        store_routing="adaptive",
        shared_store_verified=True,
        engine_progress=[dict(available=True, schema="store-progress-v1")] * 2,
    )
    (tmp_path / "status.json").write_text(json.dumps(status))
    with pytest.raises(SystemExit, match="REFERENCE_LOG"):
        probe.main()
    (tmp_path / reference.RECEIPT).write_text(json.dumps(reference.read_profile(log)))
    requests = []

    def get(self, path):
        requests.append(path)
        return NS(raise_for_status=lambda: None, json=lambda: dict(data=[dict(id="example")]))

    monkeypatch.setattr(probe.httpx.Client, "get", get)
    monkeypatch.setattr(probe, "complete", lambda *a, **k: pytest.fail("no inference before the bench"))
    probe.main()
    assert requests == ["/health", "/v1/models"]
