"""Native launch purity, temporal pairing and honest per-metric benefit reports."""

import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from kvcompass_ascend.config import Config
from kvcompass_ascend.native_build import save_progress


@pytest.fixture
def scripts(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benefit_protocol

    # Exercise integrity checks against an isolated frozen fixture. The real v0.6.3
    # freeze remains immutable and correctly rejects later inference code.
    root = tmp_path / "frozen"
    (root / "evidence").mkdir(parents=True)
    (root / "fixture.py").write_bytes(b"fixture")
    (root / "evidence/benefit_core_freeze_v063.json").write_text(
        json.dumps({"files": {"fixture.py": hashlib.sha256(b"fixture").hexdigest()}})
    )
    monkeypatch.setattr(benefit_protocol, "ROOT", root)


def conditions():
    return json.loads(
        (Path(__file__).resolve().parents[1] / "configs/r4_conditions.example.json").read_text()
    )


def argv(arm):
    c = conditions()
    args = ["python", "vllm", "serve", c["model_path"]]
    values = {
        "--served-model-name": c["served_model"],
        "--port": c["api_port"],
        "--api-server-count": 1,
        "--distributed-executor-backend": "mp",
        "--data-parallel-size": 4,
        "--data-parallel-size-local": 4,
        "--tensor-parallel-size": 2,
        "--device-ids": "0,1,2,3,4,5,6,7",
        "--max-model-len": c["max_model_len"],
        "--max-num-batched-tokens": c["max_num_batched_tokens"],
        "--max-num-seqs": c["max_num_seqs"],
        "--gpu-memory-utilization": 0.9,
        "--mamba-cache-mode": "align",
        "--generation-config": "vllm",
        "--compilation-config": json.dumps(
            {"cudagraph_mode": c["graph_mode"], "cudagraph_capture_sizes": c["graph_capture_sizes"]}
        ),
    }
    if arm == "A3":
        values.update(
            {
                "--scheduler-cls": "kvcompass_ascend.diagnostics.InspectAsyncScheduler",
                "--kv-events-config": json.dumps(
                    {"enable_kv_cache_events": True, "publisher": "zmq", "topic": "kvcompass"}
                ),
            }
        )
    for k, v in values.items():
        args += [k, str(v)]
    return args + [
        "--enable-prefix-caching",
        "--enable-prompt-tokens-details",
        "--async-scheduling",
        "--api-key",
        "DO_NOT_PRINT_SECRET",
    ]


def launch(arm, epoch, when):
    import benefit_protocol as protocol

    return {
        "passed": True,
        "arm": arm,
        "identity": {"epoch": epoch},
        "captured_at_unix": when,
        "options": protocol.safe_options(argv(arm)),
        "environment": {
            "KVCOMPASS_INPROCESS_MODE": "off" if arm == "A0" else "active",
            "KVCOMPASS_OBSERVE_EVENTS": "0" if arm == "A0" else "1",
        },
        "installed_versions": {"vllm": "0.30.0"},
        "core_freeze_sha256": protocol.core_freeze(),
    }


@pytest.mark.parametrize("arm", ["A0", "A3"])
def test_proc_capture_finds_spawn_parent_and_never_persists_secrets(tmp_path, monkeypatch, scripts, arm):
    import benefit_protocol as protocol

    for pid, parent, cmd in ((10, 9, ["python", "-c", "spawn_main"]), (9, 1, argv(arm))):
        folder = tmp_path / str(pid)
        folder.mkdir()
        fields = ["R", str(parent)] + ["0"] * 17 + ["12345"]
        (folder / "stat").write_text(f"{pid} (API (worker)) " + " ".join(fields))
        (folder / "cmdline").write_bytes(b"\0".join(s.encode() for s in cmd) + b"\0")
    (tmp_path / "stat").write_text("btime 1000\n")
    (tmp_path / "10" / "environ").write_bytes(
        b"API_TOKEN=DO_NOT_PRINT_SECRET\0KVCOMPASS_INPROCESS_MODE="
        + (b"off" if arm == "A0" else b"active")
        + b"\0KVCOMPASS_OBSERVE_EVENTS="
        + (b"0" if arm == "A0" else b"1")
        + b"\0"
    )
    monkeypatch.setattr(
        protocol.os if hasattr(protocol, "os") else __import__("os"), "sysconf", lambda _: 100, raising=False
    )
    monkeypatch.setattr(protocol.importlib.metadata, "version", lambda _: "installed")
    evidence = protocol.capture(10, arm, conditions(), tmp_path)
    assert evidence["launch_pid"] == 9 and evidence["identity"]["epoch"] == "10:1123.450"
    assert "DO_NOT_PRINT_SECRET" not in json.dumps(evidence) and "API_TOKEN" not in json.dumps(evidence)


@pytest.mark.parametrize("fault", ["scheduler", "events", "active_env", "batch", "graph"])
def test_native_baseline_rejects_observation_or_changed_execution(scripts, fault):
    import benefit_protocol as protocol

    evidence = launch("A0", "8:2000", 0)
    if fault == "scheduler":
        evidence["options"]["--scheduler-cls"] = "custom"
    elif fault == "events":
        evidence["options"]["kv_events"] = {}
    elif fault == "active_env":
        evidence["environment"]["KVCOMPASS_INPROCESS_MODE"] = "active"
    elif fault == "batch":
        evidence["options"]["--max-num-batched-tokens"] = "8192"
    else:
        evidence["options"]["--enforce-eager"] = True
    with pytest.raises(ValueError):
        protocol.validate_options(evidence["options"], evidence["environment"], conditions(), "A0")


def p1_fixture(tmp_path):
    p1 = tmp_path / "p1"
    p1.mkdir()
    cfg = Config.load(Path(__file__).resolve().parents[1] / "evidence/server_config_v2_reported.json")
    cfg.upstream = f"http://127.0.0.1:{conditions()['api_port']}"
    trace = tmp_path / "trace.jsonl"
    trace.write_text(
        "".join(
            json.dumps({"model": cfg.served_model, "prompt": [i, i, 99], "max_tokens": 1}) + "\n"
            for i in range(1, 5)
            for _ in range(2)
        )
    )
    digest = hashlib.sha256(trace.read_bytes()).hexdigest()
    now = time.time()
    status = {
        "pid": 7,
        "mode": "active",
        "index_backend": "exact-reference",
        "policy": "kvcompass",
        "metrics_fresh": True,
        "pending_tracking": 0,
        "reservation_count": 0,
        "discovery": {
            "metadata_expiration": "verified_stream_inactivity",
            "ranks": [{"fresh": True}] * 4,
            "counters": {},
        },
    }
    warm = {
        "passed": True,
        "require_cold": True,
        "workload_sha256": digest,
        "families": [
            {"family_order": i, "rank": i, "tokens": 2, "cached_tokens": 0, "complete_stream": True}
            for i in range(4)
        ],
    }
    summary = {
        "url": cfg.upstream,
        "schema_version": 3,
        "label": "A3:P1:fixture",
        "seed": 101,
        "requested_rate": 1e8,
        "requests": 8,
        "successful": 8,
        "failures": 0,
        "workload_sha256": digest,
        "started_at_unix": now - 100,
        "finished_at_unix": now - 90,
        "router_status_before": status,
        "router_status_after": status,
        "journal_correlation": {
            "dispatch_coverage": 1,
            "finish_coverage": 1,
            "duplicates": 0,
            "rank_mismatches": 0,
        },
        "inprocess_routing_modes": {"active": 8},
        "slo": {"ttft_ms": 1000, "e2e_ms": 5000, "arrival_goodput_req_s": 1},
        "concurrency": 1,
        "timeout_s": 5,
        "usage_coverage": 1,
        "cache_feedback_coverage": 1,
        "client_queue_p99_ms": 0,
        "cached_tokens": 16,
        "completion_tokens": 8,
        "ttft_p50_ms": 100,
        "ttft_p95_ms": 200,
        "ttft_p99_ms": 300,
        "e2e_p99_ms": 400,
    }
    manifest = {
        "observed_api_identity": {"epoch": "7:1000"},
        "reference_conditions": conditions(),
        "workload_sha256": digest,
    }
    for name, data in (
        ("config.json", cfg.to_dict()),
        ("manifest.json", manifest),
        ("run.json", {"passed": True}),
        ("diagnosis.json", {"passed": True}),
        ("benchmark.summary.json", summary),
        ("warmup.json", warm),
    ):
        save_progress(p1 / name, data)
    (p1 / "benchmark.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "request": i,
                    "failed": False,
                    "planned_offset_s": i / 1e8,
                    "ttft_ms": 100,
                    "cached_tokens": 2,
                }
            )
            + "\n"
            for i in range(8)
        )
    )
    save_progress(tmp_path / "candidate.launch.json", launch("A3", "7:1000", now - 1))
    return p1, trace


def baseline_run(tmp_path, monkeypatch):
    import run_native_trial as runner

    p1, trace = p1_fixture(tmp_path)
    calls = []

    def handle(req):
        body = json.loads(req.content)
        warming = "request_id" not in body
        assert ("X-data-parallel-rank" in req.headers) is warming
        calls.append(body)
        data = {
            "choices": [{"text": "x"}],
            "usage": {
                "prompt_tokens": len(body["prompt"]),
                "completion_tokens": 1,
                "prompt_tokens_details": {"cached_tokens": 0 if warming else 1},
            },
        }
        return httpx.Response(200, content=("data: " + json.dumps(data) + "\n\ndata: [DONE]\n\n").encode())

    original_client, original_async = httpx.Client, httpx.AsyncClient
    monkeypatch.setattr(
        runner.httpx, "Client", lambda **kw: original_client(transport=httpx.MockTransport(handle), **kw)
    )
    monkeypatch.setattr(
        runner.httpx, "AsyncClient", lambda **kw: original_async(transport=httpx.MockTransport(handle), **kw)
    )
    monkeypatch.setattr(runner.benchmark, "router_status", _no_status)
    monkeypatch.setattr(runner, "capture", lambda *a: launch("A0", "8:2000", time.time()))
    output = tmp_path / "native"
    output.mkdir()
    result = {"passed": False}
    args = SimpleNamespace(
        p1_dir=str(p1),
        candidate_launch=str(tmp_path / "candidate.launch.json"),
        api_pid=8,
        workload=str(trace),
        max_pair_gap_hours=6,
    )
    runner.execute(args, output, result)
    return output, result, calls


async def _no_status(_):
    return None


def test_native_runner_real_clients_measure_without_inference_instrumentation(tmp_path, monkeypatch, scripts):
    output, result, calls = baseline_run(tmp_path, monkeypatch)
    assert result["passed"] and len(calls) == 12
    summary = json.loads((output / "benchmark.summary.json").read_text())
    assert summary["rank_coverage"] == 0 and summary["request_balance"]["hhi"] is None
    benefit = json.loads((output / "benefit.json").read_text())
    assert benefit["capacity_gain_demonstrated"] is False
    assert (
        benefit["comparisons"]["rates"]["100000000.0"]["metrics"]["ttft_p99_ms"]["seed_bootstrap_95pct_ci"]
        is None
    )
    assert result["baseline_failures"] == 0


@pytest.mark.parametrize(
    "fault",
    [
        "old_manifest",
        "stale_pair",
        "slo",
        "environment",
        "missing_launch_after",
        "warm_stream",
        "core",
        "epoch",
    ],
)
def test_benefit_report_rejects_legacy_or_mixed_controls(tmp_path, monkeypatch, scripts, fault):
    import report_benefit as reporter

    output, _, _ = baseline_run(tmp_path, monkeypatch)
    manifest = json.loads((output / "benefit.manifest.json").read_text())
    if fault == "old_manifest":
        manifest.pop("protocol")
    elif fault == "core":
        manifest["protocol"]["core_freeze_sha256"] = "different"
    elif fault == "epoch":
        manifest["trials"][0]["backend_epoch"] = "wrong"
    elif fault == "missing_launch_after":
        (output / "launch.after.json").unlink()
    elif fault in ("stale_pair", "slo"):
        data = json.loads((output / "candidate.summary.json").read_text())
        if fault == "slo":
            data["slo"]["ttft_ms"] = 10
        else:
            data["started_at_unix"] -= 100000
        save_progress(output / "candidate.summary.json", data)
    elif fault == "warm_stream":
        data = json.loads((output / "warmup.json").read_text())
        data["families"][0]["complete_stream"] = False
        save_progress(output / "warmup.json", data)
    else:
        data = json.loads((output / "candidate.launch.json").read_text())
        data["installed_versions"]["vllm"] = "other"
        save_progress(output / "candidate.launch.json", data)
    with pytest.raises((ValueError, FileNotFoundError, KeyError)):
        reporter.report(manifest, output)


def test_smaller_max_share_can_still_have_more_concentration_and_unknown_is_not_one_rank(scripts):
    import benchmark

    old = benchmark.request_balance([i for i, n in enumerate((115, 156, 226, 503)) for _ in range(n)])
    new = benchmark.request_balance([i for i, n in enumerate((324, 489, 94, 93)) for _ in range(n)])
    assert new["max_share"] < old["max_share"] and new["hhi"] > old["hhi"]
    assert new["top_two_share"] == pytest.approx(0.813)
    assert benchmark.request_balance([None] * 1000)["hhi"] is None
