"""Fixed-output checks must catch a false green AISBench result in an isolated run."""

import importlib
import json
import os
import subprocess
import sys
import tarfile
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
    assert "请求 [2]，重算 token [140]" in text and "无原生快照 2" in text
    assert "private" not in text and before == {p: p.read_bytes() for p in tmp_path.iterdir()}


def test_summary_separates_live_gates_and_old_snapshot_failure(trial, tmp_path):
    info = trial.load(tmp_path, "status.json")
    info.update(
        effective_active=False,
        readiness=dict(ready=False, disabled_reasons=["engine_views_verified", "private"]),
        discovery=dict(
            ranks=[
                dict(
                    rank=0,
                    state_error_kind="snapshot_error",
                    state_error="ValueError: snapshot lacks a resident prefix's ancestor descriptors",
                    recovery_generation=3,
                    fresh=False,
                )
            ]
        ),
    )
    (tmp_path / "status.json").write_text(json.dumps(info))
    journal = tmp_path / "journal.jsonl"
    rows = [json.loads(row) for row in journal.read_text().splitlines()]
    event = dict(type="discovery_invalidation", pid=12, rank=0, reason="engine_state_bootstrap")
    rows.insert(1, event)
    rows.append(dict(event, forgotten_prefixes=83, forgotten_nodes=1160, last_sync_age_s=0.25))
    rows.append(dict(event, reason="engine_state_error", error_kind="snapshot_error", forgotten_prefixes=0))
    journal.write_text("".join(json.dumps(row) + "\n" for row in rows))
    (tmp_path / "vllm.log").write_text(
        "WARNING KVCompass state rank 0: snapshot lacks a resident prefix's ancestor descriptors\n"
    )
    ok, text = trial.summarize(tmp_path, 2, 5)
    assert not ok and "未保持 active" in text and "未就绪（engine_views_verified）" in text
    assert "共享池验证失败" not in text and "private" not in text
    assert "非初始 bootstrap 1，另清前缀/节点 83/1160，DP0=1" in text
    assert "清目录/暂停 1/0，遗忘前缀 0，DP0 snapshot_error=1" in text
    assert "DP0 0/3/-/snapshot_missing_ancestor" in text and "DP0 snapshot_missing_ancestor=1" in text

    info.update(effective_active=True, readiness=dict(ready=True), shared_store_verified=False)
    info["discovery"]["ranks"][0].update(
        fresh=True, state_error=None, state_error_kind=None, quarantined_nodes=7
    )
    (tmp_path / "status.json").write_text(json.dumps(info))
    ok, text = trial.summarize(tmp_path, 2, 5)
    assert not ok and "共享池验证失败" in text and "未保持 active" not in text and "未就绪" not in text
    assert "DP0 1/3/7/无" in text


def test_warning_classification_is_exact_bounded_and_independent_of_journal(trial, tmp_path):
    (tmp_path / "vllm.log").write_text(
        "KVCompass state rank 0: unusable engine state: snapshot_expired_or_invalid\n"
        "KVCompass state rank 0: cache state invalidated; restore a new snapshot\n"
        "KVCompass state rank 0: snapshot descriptor cycle\x1b[0m\n"
        "KVCompass state rank 0: incomplete snapshot\n"
        "KVCompass state rank 1: incomplete snapshot\n"
        "KVCompass state rank 0: incomplete snapshot private\n"
        "KVCompass state rank 0: private\n"
        "KVCompass state rank 2: private\n"
        "unrelated private snapshot descriptor cycle\n"
    )
    status = dict(discovery=dict(ranks=[dict(rank=0, state_error_kind="private", state_error="private")]))
    rows = [dict(type="discovery_invalidation", rank=r, reason="engine_state_bootstrap") for r in (0, 1)]
    status["discovery"]["counters"] = dict(ancestor_descriptors_absent=2, ancestor_descriptors_recovered=3)
    for causes in (["catch_up", "event_ttl"], ["catch_up", None], ["private", "tier_lease"]):
        rows.append(
            dict(type="dispatch", fallback_reason="stale_events", load_snapshot={"stale_by_rank": causes})
        )
    text = "\n".join(trial.state_lines(tmp_path, status, rows, 2))
    assert "DP0 catch_up=2 DP1 event_ttl=1 DP1 tier_lease=1" in text
    assert "找回描述符 3，引擎缺失哈希 2" in text
    assert "非初始" not in text and "private" not in text and "DP2" not in text
    for kind in ("snapshot_expired", "snapshot_invalidation", "snapshot_cycle", "snapshot_error"):
        assert f"DP0 {kind}=1" in text
    assert "DP1 snapshot_error=1" in text and "DP0 其他=2" in text
    assert "DP0 -/-/-/其他" in text


def test_business_tail_uses_latest_actual_finish_and_distinguishes_suspension(trial):
    rows = [dict(type="start", pid=12)]
    business, finished = [], {}
    for i, (rank, end) in enumerate(((0, 8), (3, 5), (0, 4), (1, 7)), 1):
        d, first, f = events(i, i)
        d.update(monotonic_ns=i * 10**9, dispatch_rank=rank)
        first.update(engine_index=rank, monotonic_ns=i * 10**9 + 1)
        f.update(engine_index=rank, monotonic_ns=end * 10**9)
        if i <= 2:
            d.update(fallback_reason="stale_events", routing_mode="native")
        else:
            d["load_snapshot"] = {"native_lb": {"rank": 0}}
        rows.extend((d, first, f))
        business.append(d)
        finished[d["request_id"]] = f
    for rank, reason, kind, when, forgotten in (
        (1, "engine_state_suspended", "timeout", 1_700_000_000, 0),
        (0, "engine_state_error", "revision_gap", 1_300_000_000, 19),
        (1, "engine_state_suspended", "private-error-text", 5_000_000_000, 0),
    ):
        rows.append(
            dict(
                pid=12,
                type="discovery_invalidation",
                rank=rank,
                reason=reason,
                error_kind=kind,
                monotonic_ns=when,
                forgotten_prefixes=forgotten,
            )
        )
    report = trial.assess(rows, output_tokens=5, expected_requests=4)
    assert report["integrity"]["passed"]
    text = "\n".join(trial.dispatch_lines(business, finished, 4, report))
    assert "请求 [2, 1, 0, 1]，重算 token [140, 70, 0, 70]" in text
    assert "[0.00, 1.00, -, 3.00]" in text  # DP2 has no business completion.
    assert "无原生快照 2，原生回退 stale_events=2" in text
    assert "清目录/暂停 1/2，遗忘前缀 19" in text
    assert "DP1 timeout=1" in text and "DP0 revision_gap=1" in text and "private" not in text
    assert "stale_events 有/无先前状态异常 1/1，距最近一次任意 DP 异常 300.0~300.0 ms" in text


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


def test_tail_summary_separates_elapsed_over_budget_from_actual_fallbacks(trial):
    windows = []
    for i, reason in enumerate(("hash_budget", "selection_budget", "hint_budget")):
        windows.append(
            dict(
                shadow_us=11000 + i * 1000,
                timing_us=dict(
                    identity=8000 + i * 1000,
                    index_and_holder_scan=1000,
                    queue_and_score=1500,
                    eligibility_and_guards=500,
                ),
                decision=dict(store=dict(optional_skipped=reason)),
            )
        )
    report = dict(routing=dict(fallback_reasons=dict(time_budget=1)), selection_us=dict(p99=12980))
    text = "\n".join(trial.timing_lines(windows, dict(active_options=dict(budget_ms=10)), report))
    assert "超预算/回退 3/1" in text and "跳过哈希/评分/P1 1/1/1" in text
    assert "9.98/1.00/1.50/0.50" in text
    assert "#3 13.00 [10.00/1.00/1.50/0.50]" in text and "#1 " not in text


def test_final_rank_not_recommendation_controls_attribution(trial):
    requests, finished = [], {}
    for i, (reason, mode, actual, stage) in enumerate(
        (
            ("decode", "active", 1, None),
            ("decode", "active", 2, "predicted"),
            ("capacity", "native", 1, None),
            ("capacity", "active", 1, None),
            ("same", "native", 2, "observed"),
            ("same", "active", 2, "observed"),
        )
    ):
        d, _, f = events(i + 1, 0)
        d.update(dispatch_rank=actual, routing_mode=mode)
        store = d["decision"]["store"]
        store["joint"] = dict(original_rank=0, rank=1, reason=reason)
        store["capacity"] = dict(spare_blocks=[50, i - 1, None])
        store["inflight_prefix"] = dict(
            candidate_rank=2,
            shared_tokens_hint=30,
            reason="waiting",
            progress_tokens=5 if stage == "observed" else 0,
            stage=stage,
            applied=bool(stage),
        )
        requests.append(d)
        finished[d["request_id"]] = f
    text = "\n".join(trial.admission_lines(requests, finished, {}))
    assert "Decode 最终采用/提议 1/2，容量 1/2" in text
    assert "余量为负/有估算 1/3" in text
    assert "6/2/3/2/2/2" in text and "采用/机会 1/1、1/2" in text
    assert "等待/缺样本" in text and "6/0/0/0/0/0/0/0/0" in text


def test_backlog_counts_only_final_overrides_relative_to_the_guard(trial):
    requests, finished = [], {}
    for i, (reason, proposed, actual, mode, hint_stage, adjusted) in enumerate(
        (
            ("backlog", 0, 0, "active", None, False),  # Revert to the initial rank.
            ("backlog", 2, 2, "active", None, False),
            ("backlog", 2, 2, "native", "predicted", True),  # Guard vetoed P1 and reranker.
            ("backlog", 2, 0, "active", "predicted", True),  # Only P1 was applied.
            ("same", 1, 0, "active", "observed", True),  # Never credit an observed hint.
            ("same", 1, 0, "active", "predicted", False),
        ),
        1,
    ):
        d, _, f = events(i, i)
        d.update(dispatch_rank=actual, routing_mode=mode)
        store = d["decision"]["store"]
        store["decode_counts"] = [0, int(i < 6), 0]
        store["decode_rate_source"] = ("floor", "fresh", "prior")[i % 3]
        store["joint"] = dict(
            original_rank=0, prior_rank=1, rank=proposed, reason=reason, backlog_ms=[24.5, 35.0, 20.0]
        )
        store["inflight_prefix"] = (
            dict(
                shared_tokens_hint=20,
                stage=hint_stage,
                applied=True,
                candidate_rank=0,
                queue_adjusted=adjusted,
            )
            if hint_stage
            else {}
        )
        requests.append(d)
        finished[d["request_id"]] = f
    text = "\n".join(trial.admission_lines(requests, finished, {}))
    assert "新鲜/近期同负载/配置下限 2/2/1" in text
    assert "积压估算覆盖 6，改派提议 4，相对初选/保护后实际改派 1/2" in text
    assert "预计积压累计变化（实派−保护后）-25.5 ms" in text
    assert "各自采用/机会 2/3、1/1，其中预测采用更早就绪估算 1" in text


def test_fail_fast_v3_dataset_selection(trial, tmp_path):
    wrong = tmp_path / "32k_228" / "gsm8k.jsonl"
    wrong.parent.mkdir()
    wrong.write_text("{}\n" * 233)
    with pytest.raises(ValueError, match="228"):
        trial.dataset_spec(wrong)
    wrong.write_text("{}\n" * 227 + "\n")
    with pytest.raises(ValueError, match="228"):
        trial.dataset_spec(wrong)
    with pytest.raises(ValueError, match="数量"):
        trial.dataset_spec(tmp_path / "status.json")
    assert not trial.summarize(tmp_path, 2, 5, dataset_label="hit30")[0]


@pytest.mark.parametrize(
    "name,folder,expected,arm",
    [
        ("hit80", "32k_228", 228, "adaptive"),
        ("hit50", "32k_233_hit50_mean20", 233, "adaptive"),
        ("hit30", "32k_190_hit30_mean20", 190, "adaptive"),
        ("hit80", "32k_228", 228, "offonly"),
    ],
)
def test_single_bench_command_uses_actual_dataset_and_keeps_client_clean(
    tmp_path, name, folder, expected, arm
):
    runner = Path(__file__).resolve().parents[1] / "scripts" / "bench_store_hit50.sh"
    ds = tmp_path / folder / "gsm8k.jsonl"
    ds.parent.mkdir()
    ds.write_text("\n".join(["{}"] * expected))  # No trailing newline.
    tools, run, client, out = [tmp_path / k for k in ("tools", "run", "AIS copy", "results")]
    for path in (tools, run, client):
        path.mkdir()

    # No live inference, external service calls, sleep, or changes to a deployed runner.
    def stub(name, source):
        dst = tools / name
        dst.write_text("#!/bin/sh\nset -eu\n" + source + "\n")
        dst.chmod(0o755)

    stub("curl", 'echo "$@" >> "$TMP_TOOLS/requests"; echo sample')
    stub("sleep", 'test "$1" = 30')
    stub("git", "echo abcdef0")
    stub(
        "timeout",
        """echo "$@" > "$TMP_TOOLS/test.args"
echo 'result' >> aisbench_result.csv
echo 'fake AISBench'
""",
    )
    stub(
        "python",
        """case "$1" in
    -) exec "$REAL_PYTHON" "$@" ;;
    scripts/check_store_service.py) echo "$@" > "$TMP_TOOLS/service.args" ;;
    scripts/store_media_check.py) echo "$@" > "$TMP_TOOLS/media.args"; test ! -f "$TMP_TOOLS/fail-media" ;;
    scripts/audit_store_routing.py) echo "$@" > "$TMP_TOOLS/audit.args"; echo '{}' ;;
    scripts/summarize_store_trial.py) echo "$@" > "$TMP_TOOLS/summary.args"; echo OK ;;
    *) exit 1 ;;
esac""",
    )
    env = dict(
        os.environ,
        PATH=str(tools) + os.pathsep + os.environ["PATH"],
        REAL_PYTHON=sys.executable,
        KVCOMPASS_TRIAL_OUTPUT_BASE=str(out),
        TMP_TOOLS=str(tools),
    )
    env["PYTHONPATH"] = str(runner.parents[1] / "src") + os.pathsep + env.get("PYTHONPATH", "")
    (run / "commit.txt").write_text("abcdef0")
    offonly = arm == "offonly"
    cli = ["--offonly"] if offonly else []
    if name == "hit80":
        (run / "store-media.json").write_text(json.dumps(dict(mode="hbm", config_sha256="a" * 64)))
    if offonly:
        (run / "deploy.log").write_text("vLLM")
        (run / "execution-reference.json").write_text("{}")
    else:
        startup_status = {"inflight_producers": 0, "store_confidence": {"pool_verified": True}}
        (run / "status.json").write_text(json.dumps(startup_status))
        for p in ("vllm.log", "execution-reference.json", "execution-verified.json", "journal.jsonl"):
            (run / p).touch()
    (client / "config.py").write_text('OUTPUT_DIR = "original"\n')
    (client / "aisbench_test.py").write_text("# fake")
    before = {p: p.read_bytes() for p in client.iterdir()}

    def invoke(*args):
        return subprocess.run(["bash", runner, *args], env=env, capture_output=True, text=True, timeout=12)

    assert invoke("--check-dataset", ds).stdout.strip() == f"{name} {expected}"
    if offonly:
        (run / "journal.jsonl").touch()
        assert invoke(*cli, run, client, ds).returncode != 0
        (run / "journal.jsonl").unlink()
        (tools / "fail-media").touch()
        assert invoke(*cli, run, client, ds).returncode != 0
        (tools / "fail-media").unlink()
        assert not (run / "bench.started").exists() and not (tools / "test.args").exists()
    result = invoke(*cli, run, client, ds)
    assert result.returncode == 0, result.stderr
    assert (tools / "test.args").read_text().strip() == (
        f"4500 python aisbench_test.py --test_type stream --dataset {ds.resolve()} "
        "--concurrency 64 --output_len 512 --dp 4 --npu_num 8"
    )
    for script in ("summary",) if offonly else ("summary", "audit"):
        command = (tools / f"{script}.args").read_text()
        assert f"--expected-requests {expected}" in command and "--output-tokens 512" in command
    assert f"--dataset-label {name}" in (tools / "summary.args").read_text()
    assert ("--offonly" in (tools / "summary.args").read_text()) == offonly
    assert len(list(out.glob(f"{name}_{arm}.*"))) == 1
    assert before == {p: p.read_bytes() for p in client.iterdir()}
    assert (run / "evidence.tgz").is_file() and (run / "summary.txt").read_text() == "OK\n"
    with tarfile.open(run / "evidence.tgz") as archive:
        files = set(archive.getnames())
    assert ("store-media.json" in files) == (name == "hit80")
    assert "execution-reference.json" in files
    assert ("deploy.log" in files) == offonly
    assert ("journal.jsonl" in files) != offonly
    if offonly:
        assert (tools / "media.args").read_text().strip().endswith(f"verify --run {run.resolve()} --offonly")
        assert "127.0.0.1:8811/health" in (tools / "requests").read_text()
        assert not (tools / "service.args").exists() and not (tools / "audit.args").exists()
    else:
        assert "--expect-routing adaptive --before-benchmark" in (tools / "service.args").read_text()
    assert invoke(*cli, run, client, ds).returncode != 0


def test_partial_hit_does_not_validate_a_deeper_forecast(trial):
    d, _, f = events(1, 0)
    hint = d["decision"]["store"]["inflight_prefix"]
    hint.update(stage="predicted", predicted_tokens=40, progress_tokens=0)
    text = "\n".join(trial.admission_lines([d], {d["request_id"]: f}, {}))
    assert "覆盖预测长度 HBM/任意层/总数 0/0/1" in text


@pytest.mark.parametrize("fault", [None, "bad_epoch", "unready", "dropped", "pending", "no_close", "error"])
def test_adaptive_post_stop_requires_clean_close_and_verified_live_status(trial, tmp_path, fault):
    from kvcompass_ascend.store_media import FULL, receipt_digest

    fields = dict(
        mode=FULL, hbm_bytes=0, dram_bytes=16 * 2**30, media=1, storage=True, protocol="device_rdma"
    )
    receipt = dict(fields, arm="adaptive", config_sha256=receipt_digest(fields))
    (tmp_path / "store-media.json").write_text(json.dumps(receipt))
    (tmp_path / "vllm.log").write_text(
        "ock.mmc.local_service.hbm.size is 0, ock.mmc.local_service.dram.size is 17179869184\n"
    )
    live = dict(trial.load(tmp_path, "status.json"), closed=False, started_at=1.0, updated_at=2.0)
    final = dict(live, closed=True, updated_at=3.0, effective_active=False, readiness={"ready": False})
    if fault == "bad_epoch":
        live["started_at"] += 0.1
    if fault == "unready":
        live["readiness"]["ready"] = False
    if fault == "dropped":
        final["counters"] = {"journal_dropped": 1}
    if fault == "error":
        final["last_error"] = "error"
    (tmp_path / "status.json").write_text(json.dumps(final))
    (tmp_path / "benchmark-status.json").write_text(json.dumps(live))
    if fault != "no_close":
        with (tmp_path / "journal.jsonl").open("a") as stream:
            stream.write(
                json.dumps(dict(type="close", pid=live["pid"], pending_tracking=int(fault == "pending")))
                + "\n"
            )
    ok, text = trial.summarize(tmp_path, 2, 5)
    assert ok == (fault is None), text
