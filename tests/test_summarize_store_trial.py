"""Fixed-output checks must catch a false green AISBench result in an isolated run."""

import importlib
import json
import sys
from pathlib import Path

import pytest

BENCH = """[2026-12-12 05:03:37,842] [ais_bench] [INFO] Start warmup
[2026-12-12 05:04:07,437] [ais_bench] [INFO] Warmup finished Total Count: 1 Success Count: 1 Failed Count: 0
[2026-12-12 05:04:07,549] [ais_bench] [INFO] Traffic request rate: 0 RPS with burstiness 1.0.
[2026-12-12 05:07:44,906] [ais_bench] [INFO] Inference tasks completed.
│ Total Requests │ total │ 2 │
│ Failed Requests │ total │ 0 │
│ Success Requests │ total │ 2 │
│ Max Concurrency │ total │ 3 │
│ Total Generated Tokens │ total │ 10 │
│ OutputTokens │ total │ 5 │ 5 │ 5 │ 5 │ 5 │ 5 │ 5 │ 2 │
│ TTFT │ total │ 10 ms │ 7 ms │ 25 ms │ 10 ms │ 13 ms │ 15 ms │ 18 ms │ 2 │
│ TPOT │ total │ 2 ms │
│ Output Token Throughput │ total │ 39.3 token/s │
"""


def trial_metrics(after):
    rows = []
    for reason in ("length", "error", "abort"):
        count = 3 if after and reason == "length" else 0
        rows.append(f'vllm:request_success_total{{engine="0",finished_reason="{reason}"}} {count}')
    for key, n in (
        ("generation_tokens_total", 15),
        ("num_preemptions_total", 0),
        ("prefix_cache_queries_total", 300),
        ("prefix_cache_hits_total", 20),
        ("external_prefix_cache_hits_total", 40),
        ("request_prefill_kv_computed_tokens_sum", 240),
    ):
        rows.append(f'vllm:{key}{{engine="0"}} {n if after else 0}')
    return "\n".join(rows) + "\n"


def events(i, when):
    base = dict(request_id=f"private-{i}", pid=12)
    hint = dict(candidate_rank=0, shared_tokens_hint=18, progress_tokens=10, applied=True)
    store = dict(decode_step_ms=[3], inflight_prefix=hint)
    return [
        dict(
            **base,
            type="dispatch",
            time=when,
            monotonic_ns=i * 100,
            requested_output_tokens=5,
            dispatch_rank=0,
            prompt_tokens=100,
            decision=dict(store=store),
            shadow_us=100,
            routing_mode="active",
        ),
        dict(**base, type="first_token", time=when + 1, monotonic_ns=i * 100 + 10, engine_index=0),
        dict(
            **base,
            type="finish",
            time=when + 2,
            monotonic_ns=i * 100 + 50,
            engine_index=0,
            generated_tokens=5,
            actual_local_cached_tokens=10 if i else 0,
            actual_external_cached_tokens=20 if i else 0,
            actual_cached_tokens=30 if i else 0,
        ),
    ]


@pytest.fixture
def trial(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    summary = importlib.import_module("summarize_store_trial")
    profile = dict(
        workers=1,
        tensor_parallel_size=1,
        pool_blocks=120,
        mode="graph",
        speculative_config=dict(num_speculative_tokens=3, enforce_eager=True),
        compilation_config=dict(cudagraph_mode="FULL_DECODE_ONLY"),
    )
    verified = dict(
        passed=True,
        ranks=[0],
        pool_blocks=120,
        enforce_eager=False,
        speculative_enforce_eager=True,
        num_speculative_tokens=3,
        cudagraph_mode="FULL_DECODE_ONLY",
    )
    monkeypatch.setattr(summary, "read_profile", lambda path: profile)
    status = dict(
        pid=12,
        config_sha256="abc",
        mode="active",
        readiness={"ready": True},
        effective_active=True,
        shared_store_verified=True,
        store_routing="adaptive",
        store_load=dict(feedback_by_tier=[0, 0]),
        store_confidence=dict(hbm=[0.9], dram=0.8, ssd=1, samples_dram=1, samples_ssd=0),
    )
    window = summary.aisbench_evidence(BENCH)
    rows = [
        dict(type="start", pid=12, store_routing="adaptive", config_sha256="abc"),
        *events(0, window["warmup_start"]),
        *events(1, window["business_start"]),
        *events(2, window["business_start"] + 10),
    ]
    audit = summary.assess(rows, status, 5, 2, aisbench=window)
    for name, obj in (
        ("execution-reference", profile),
        ("execution-verified", verified),
        ("status", status),
        ("routing-audit", audit),
    ):
        (tmp_path / f"{name}.json").write_text(json.dumps(obj))
    (tmp_path / "journal.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "metrics.before.prom").write_text(trial_metrics(False))
    (tmp_path / "metrics.after.prom").write_text(trial_metrics(True))
    (tmp_path / "aisbench.stdout.log").write_text(BENCH)
    (tmp_path / "result.rows.csv").write_text("m,t,100,5,2,3,2,0,0,10,15,2,3,0.3,39.3\n")
    for filename in ("deploy.log", "vllm.log"):
        (tmp_path / filename).write_text("private-model-location")
    return summary


def test_pasteable_summary_reconciles_business_and_server_windows(trial, tmp_path):
    status = tmp_path / "status.json"
    info = json.loads(status.read_text())
    # Idle engine refreshes carry on between writing the audit and running the summary.
    info["engine_progress"] = [{"registry": {"tier_refresh": {"refreshes": 100}}}]
    status.write_text(json.dumps(info))
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    ok, text = trial.summarize(tmp_path, 2, 5)
    assert ok and "定长完成 3/3" in text and "业务 2/2" in text
    assert "2/2/2/2/2/2" in text and "P0 单轮压力覆盖 2" in text and "置信度" in text
    assert "private" not in text and before == {p: p.read_bytes() for p in tmp_path.iterdir()}


@pytest.mark.parametrize(
    "filename,old,new,expected",
    [
        ("metrics.after.prom", 'reason="error"} 0', 'reason="error"} 1', "error 1"),
        ("metrics.after.prom", 'reason="abort"} 0', 'reason="abort"} 1', "abort 1"),
        ("metrics.after.prom", "} 15", "} 10", "输出量不符"),
        ("metrics.before.prom", 'reason="error"} 0', 'reason="error"} 1', "计数器连续性"),
        ("metrics.after.prom", 'reason="error"', 'reason="unknown"', "计数器连续性"),
        ("metrics.after.prom", "} 240", "} 220", "重算计数"),
        ("execution-verified.json", '"passed": true', '"passed": false', "启动验收不符"),
        ("status.json", '"effective_active": true', '"effective_active": false', "未保持 active"),
        ("status.json", '"store_routing": "adaptive"', '"store_routing": "baseline"', "adaptive 主动调度"),
        ("journal.jsonl", '"generated_tokens": 5', '"generated_tokens": 4', "实际输出不符"),
        ("journal.jsonl", '"requested_output_tokens": 5', '"requested_output_tokens": 3', "未通过"),
        ("routing-audit.json", '"completed_requests": 2', '"completed_requests": 1', "复算不符"),
        ("result.rows.csv", ",39.3", ",98.1", "结果行"),
        ("aisbench.stdout.log", "Tokens │ total │ 10", "Tokens │ total │ 9", "客户端请求数"),
        ("vllm.log", "private-model-location", "Failing 1 request(s) due to KV load failure", "KV 回载失败"),
    ],
)
def test_false_green_is_rejected(trial, tmp_path, filename, old, new, expected):
    path = tmp_path / filename
    assert old in path.read_text()
    path.write_text(path.read_text().replace(old, new, 1))
    ok, text = trial.summarize(tmp_path, 2, 5)
    assert not ok and expected in text and "private" not in text


def test_offonly_cli_refuses_backend_load_failure(trial, tmp_path, monkeypatch, capsys):
    (tmp_path / "journal.jsonl").unlink()
    monkeypatch.setattr(
        sys,
        "argv",
        ["summary", "--offonly", "--run", str(tmp_path), "--expected-requests", "2", "--output-tokens", "5"],
    )
    trial.main()
    assert "数据完整" in capsys.readouterr().out
    (tmp_path / "deploy.log").write_text("Failed to get 3 keys out of 57. private-metadata")
    with pytest.raises(SystemExit, match="1"):
        trial.main()
    text = capsys.readouterr().out
    assert "KV 回载失败" in text and "private" not in text


def test_runner_exit_version_and_concurrency_are_verified(trial, tmp_path):
    (tmp_path / "trial.exit").write_text("124")
    (tmp_path / "commit.txt").write_text("ffbbffb")
    ok, text = trial.summarize(tmp_path, 2, 5, commit="abcdef0", expected_concurrency=64)
    assert not ok and "退出异常" in text and "提交号不同" in text and "实际并发" in text
