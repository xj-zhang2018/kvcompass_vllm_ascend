"""A rejected adaptive trial may be replaced only once, never reclassified."""

import hashlib
import importlib
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import pytest

from kvcompass_ascend.store_media import BUSINESS, FULL, LOCAL, SHM, SHM_FULL, business_fields, receipt_digest


@pytest.fixture
def pair(tmp_path, monkeypatch, capsys, request):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    tool = importlib.import_module("resume_store_trial")
    for kind in ("LOCAL", "META"):
        monkeypatch.delenv(f"MMC_{kind}_CONFIG_PATH", raising=False)
        monkeypatch.delenv(f"KVCOMPASS_TRIAL_MMC_{kind}", raising=False)
    mode, hit = getattr(request, "param", (FULL, "hit80"))
    count = tool.V3_DATASETS[hit][1]
    work = tmp_path if mode == FULL else tmp_path / "prepared"
    off = (work if mode in BUSINESS else tmp_path) / f"{mode}.{hit}.offonly.first"
    work.mkdir(exist_ok=True)
    old = work / f"{mode}.{hit}.active.first"
    (tmp_path / "hbm.hit80.offonly.invalid").mkdir()
    client = tmp_path / "private-client"
    client.mkdir()
    for name in ("config.py", "aisbench_test.py"):
        (client / name).write_text("# client")
    data = tmp_path / "private.jsonl"
    data.write_text("{}\n" * count)
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    fields = dict(
        mode=mode,
        hbm_bytes=0 if mode == FULL else 2**30,
        dram_bytes=0 if mode == "hbm" else 16 * 2**30,
        media=int(mode == FULL),
        storage=mode == FULL,
        protocol="device_rdma",
    )
    fields["config_sha256"] = receipt_digest(fields)
    if mode in BUSINESS:
        fields = business_fields(mode)

    def write_trial(run, passed):
        arm = "offonly" if run == off else "adaptive"
        (run / "store-media.json").write_text(json.dumps(dict(fields, arm=arm)))
        if mode in (SHM, SHM_FULL):
            for phase, reads in (("before", 0), ("after", 3)):
                (run / f"pool.{phase}.json").write_text(
                    json.dumps(dict(get_hit_dram=reads, get_hit_ssd=0, rewarm=0, rewarm_fail=0))
                )
        (run / "dataset.sha256").write_text(f"{digest}  {data}\n")
        commit = ("a" if run in (old, off) else "b") * 40
        (run / "commit.txt").write_text(commit)
        (run / "benchmark-status.json").write_text('{"config_sha256":"calibration"}')
        if run != off:
            (run / "journal.jsonl").write_text('{"type":"dispatch"}\n')
        (run / "trial.exit").write_text("0" if passed else "1")
        verdict = "数据完整" if passed else "无效"
        name = ("native" if mode == LOCAL else "offonly") if run == off else "KVCompass adaptive"
        (run / "summary.txt").write_text(f"【{name} {hit} {commit} 单轮】{verdict}\nprivate\n")
        (run / "result.rows.csv").write_text(f"m,t,100,512,{count},64,0,0,0,95,0,10,0,0,105\n")

    for run in (off, old):
        run.mkdir()
        write_trial(run, run == off)

    flags = []
    if hasattr(request, "param"):
        flags = ["--hit", hit, "--media", mode]
    if mode != FULL:
        flags.extend(["--offonly", off])
        (work / "bootstrap").mkdir()
        for p in (work / "active.json", work / "bootstrap/vllm.log", off / "deploy.log"):
            p.write_bytes(b"reference")

    def summarize(run, rows, tokens, *, offonly, commit="", expected_concurrency, dataset_label):
        assert (rows, tokens, expected_concurrency, dataset_label) == (count, 512, 64, hit)
        assert offonly == (run == off)
        valid = (run / "trial.exit").read_text() == "0"
        return valid, commit + (" 数据完整" if valid else " snapshot_error=3")

    def profile(path):
        return {"mode": "graph", "pool_blocks": 1258}

    for mod in (tool, sys.modules["compare_store_pair"]):
        monkeypatch.setattr(mod, "summarize", summarize)
        monkeypatch.setattr(mod, "read_profile", profile)
    monkeypatch.setattr(tool, "current", lambda mode: fields)
    monkeypatch.setattr(tool, "check_calibration", lambda profile, path: None)
    monkeypatch.setattr(tool.Config, "load", lambda path: SimpleNamespace(fingerprint=lambda: "calibration"))
    calls = []

    def launch(cmd, *, cwd, stdout, stderr):
        assert cmd[:5] == ["bash", "scripts/start_store_v3.sh", "--media", mode, "--stop-after-benchmark"]
        assert cmd[6:] == [client, data] and cwd == tool.ROOT
        run = cmd[5]
        assert run.parent == work and not list(run.iterdir())
        calls.append(run)
        stdout.write("private\n")
        write_trial(run, True)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(tool.subprocess, "run", launch)

    def invoke(*extra, rc=1):
        argv = ["resume", "--work", work, "--ais", client, "--dataset", data, *flags, *extra]
        monkeypatch.setattr(sys, "argv", list(map(str, argv)))
        assert tool.main() == rc
        captured = capsys.readouterr()
        report = Path(captured.err.splitlines()[0].removeprefix("汇总报告 "))
        assert report.name == "report.txt"
        if "--brief" in extra:
            assert len(report.read_text()) > len(captured.out)
            assert all(line in report.read_text() for line in captured.out.splitlines())
        else:
            assert report.read_text() == captured.out
        assert "private" not in captured.out and str(tmp_path) not in captured.out
        return captured.out

    return SimpleNamespace(
        tool=tool, work=work, off=off, old=old, data=data, calls=calls, invoke=invoke, write=write_trial
    )


@pytest.mark.parametrize(
    "pair", [(m, h) for m in (*BUSINESS, FULL) for h in ("hit30", "hit50", "hit80")], indirect=True
)
def test_review_and_resume_once_even_if_report_moves(pair, monkeypatch):
    monkeypatch.setattr(pair.tool, "verify_business_calibration", lambda *a: None)
    before = {f: f.read_bytes() for d in (pair.off, pair.old) for f in d.iterdir()}
    text = pair.invoke()
    assert "snapshot_error=3" in text and "仅离线" in text and not pair.calls
    text = pair.invoke("--run-if-needed", rc=0)
    assert "非同期对照" in text and "a" * 40 in text and "b" * 40 in text and "吞吐" in text
    assert "保留原判定" in text and "配对复核通过" in text
    for args in ((), ("--run-if-needed", "--output", pair.work / "other")):
        assert "不重复拉起" in pair.invoke(*args, rc=0)
    assert len(pair.calls) == 1 and all(f.read_bytes() == data for f, data in before.items())


@pytest.mark.parametrize("pair", [("hbm", "hit50"), ("hbm-dram", "hit80")], indirect=True)
def test_legacy_pool_receipts_can_be_reviewed_but_never_relaunched(pair):
    assert "旧池内 HBM 模式仅可离线复核" in pair.invoke("--run-if-needed")
    pair.write(pair.old, True)
    assert "原两臂均通过" in pair.invoke(rc=0)
    assert not pair.calls


@pytest.mark.parametrize("kind", ["META", "LOCAL"])
def test_replay_uses_launchers_private_config(pair, monkeypatch, kind):
    monkeypatch.setenv(f"KVCOMPASS_TRIAL_MMC_{kind}", str(pair.work / "private.conf"))
    assert "配置路径" in pair.invoke("--run-if-needed") and not pair.calls
    monkeypatch.setenv(f"MMC_{kind}_CONFIG_PATH", str(pair.work / "private.conf"))
    assert "配对复核通过" in pair.invoke("--run-if-needed", rc=0)


def test_already_valid_pair_and_ambiguous_sources_never_launch(pair):
    pair.write(pair.old, True)
    assert "原两臂均通过" in pair.invoke("--run-if-needed", rc=0)
    (pair.work / "hit80.active.other").mkdir()
    assert "唯一" in pair.invoke("--run-if-needed")
    assert "原两臂均通过" in pair.invoke("--adaptive", pair.old, rc=0)
    assert not pair.calls


@pytest.mark.parametrize("pair", [(LOCAL, "hit50"), (SHM, "hit80"), (SHM_FULL, "hit30")], indirect=True)
def test_business_resume_binds_direct_calibration_before_retry(pair, monkeypatch):
    mode = pair.off.name.split(".")[0]
    calls = []

    def verify(work, fields):
        assert work == pair.work and fields == business_fields(mode)
        calls.append(mode)
        if len(calls) == 1:
            raise ValueError("bad calibration")

    monkeypatch.setattr(pair.tool, "verify_business_calibration", verify)
    assert "标定回执" in pair.invoke("--run-if-needed")
    assert not pair.calls
    report = pair.invoke("--run-if-needed", rc=0)
    assert len(calls) == 2 and len(pair.calls) == 1
    assert ("adaptive 相对 native" if mode == LOCAL else "adaptive 相对 offonly") in report
    assert "配对复核通过" in pair.invoke(rc=0)
    assert len(calls) == 2 and len(pair.calls) == 1


@pytest.mark.parametrize(
    "failure", ["invalid_off", "hash", "data", "media", "profile", "calibration", "exit", "forged"]
)
def test_evidence_or_input_mismatch_blocks_retry(pair, failure, monkeypatch):
    if failure == "invalid_off":
        pair.write(pair.off, False)
    elif failure == "hash":
        (pair.old / "dataset.sha256").write_text("c" * 64)
    elif failure == "data":
        pair.data.write_text('{"private": 1}\n' * 228)
    elif failure == "media":
        monkeypatch.setattr(pair.tool, "current", lambda mode: {"dram_bytes": 8 * 2**30})
    elif failure == "profile":
        monkeypatch.setattr(pair.tool, "read_profile", lambda path: {"eager": path.parent == pair.old})
    elif failure == "calibration":
        (pair.old / "benchmark-status.json").write_text('{"config_sha256":"different"}')
    elif failure == "forged":
        (pair.old / "summary.txt").write_text("【private】无效")
    else:
        (pair.old / "trial.exit").write_text("0")
    assert "配对未通过" in pair.invoke("--run-if-needed")
    assert not pair.calls and not list(pair.work.glob("hit80.resume.*"))


def test_failed_deployment_retains_report_and_reservation(pair, monkeypatch):
    def fail(cmd, **kwargs):
        pair.calls.append(cmd)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(pair.tool.subprocess, "run", fail)
    for _ in range(2):
        assert "补测未完成" in pair.invoke("--run-if-needed")
    assert len(pair.calls) == 1


def test_interrupted_or_failed_stop_never_retries_or_accepts(pair):
    pair.invoke("--run-if-needed", rc=0)
    marker = pair.calls[0] / "launcher.exit"
    marker.write_text("1")
    assert "停服失败" in pair.invoke("--run-if-needed")
    marker.unlink()
    assert "中断" in pair.invoke("--run-if-needed")
    assert len(pair.calls) == 1


@pytest.mark.parametrize("reason", ["engine_state_error", "engine_state_suspended", "engine_state_bootstrap"])
def test_recovered_end_state_cannot_mask_loss_during_retry(pair, reason):
    pair.invoke("--run-if-needed", rc=0)
    with (pair.calls[0] / "journal.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(type="discovery_invalidation", reason=reason)) + "\n")
    assert "补测仍发生目录异常" in pair.invoke("--run-if-needed")
    assert len(pair.calls) == 1


@pytest.mark.parametrize("pair", [(mode, "hit80") for mode in (*BUSINESS, FULL)], indirect=True)
def test_real_trial_summary_audit_clean_shutdown_and_comparison(pair, monkeypatch):
    """Replay v3-format records with the production audit, log and metrics parsers."""
    import store_reference
    import summarize_store_trial as summary
    from test_store_reference import make_log
    from test_summarize_store_trial import BENCH, events, trial_metrics

    for mod in (pair.tool, sys.modules["compare_store_pair"]):
        monkeypatch.setattr(mod, "summarize", summary.summarize)
        monkeypatch.setattr(mod, "read_profile", store_reference.read_profile)
    monkeypatch.setattr(pair.tool, "verify_business_calibration", lambda *a: None)
    mode = pair.off.name.split(".")[0]
    local = mode == LOCAL
    scope = {}
    if mode in BUSINESS:
        scope = dict(store_media_mode=mode, store_media_config_sha256=business_fields(mode)["config_sha256"])

    bench = (
        BENCH.replace("Requests │ total │ 2 │", "Requests │ total │ 228 │")
        .replace("Concurrency │ total │ 3 │", "Concurrency │ total │ 64 │")
        .replace("Tokens │ total │ 10 │", "Tokens │ total │ 116736 │")
        .replace("│ 5 ", "│ 512 ")
    )
    window = summary.aisbench_evidence(bench)
    rows = [dict(type="start", pid=12, store_routing="adaptive", config_sha256="calibration", **scope)]
    for i in range(229):
        d, first, f = events(i, window["business_start"] + i / 10 if i else window["warmup_start"])
        d["requested_output_tokens"] = f["generated_tokens"] = 512
        if mode in BUSINESS:
            d["decision"]["tier_tokens"] = [[10, 0 if local else 20, 0], [0, 0, 0]]
            d["decision"]["store"].update(mode="adaptive", feedback_by_tier=[0, 0])
        if local:
            f.update(actual_cached_tokens=f["actual_local_cached_tokens"], actual_external_cached_tokens=0)
        rows.extend((d, first, f))
    before = trial_metrics(False)
    after = trial_metrics(True).replace("} 3\n", "} 229\n").replace("} 15\n", "} 117248\n")
    gauges = ""
    if local:
        after = after.replace("} 40\n", "} 0\n").replace("} 240\n", "} 280\n")
        gauges = "".join(
            f'vllm:cache_config_info{{engine="{r}",num_gpu_blocks="1258",block_size="32",'
            'cache_dtype="auto",enable_prefix_caching="True",mamba_cache_mode="align"} 1\n'
            for r in (0, 1)
        )

    def evidence(run):
        off = run == pair.off
        valid = run != pair.old
        log = make_log(run, blocks=1258)
        if local:
            clean = "\n".join(line for line in log.read_text().splitlines() if "pool_worker" not in line)
            clean = clean.replace(
                "KVCOMPASS_LAYOUT {", 'KVCOMPASS_LAYOUT {"native_hbm":true, "engine_state_offload":false,'
            )
            log.write_text(clean)
            (run / "cache-capacity.prom").write_text(gauges)
            if off:
                (pair.work / "bootstrap/vllm.log").write_text(clean)
                (pair.work / "bootstrap/cache-capacity.prom").write_text(gauges)
        if off:
            startup = log.read_text().split("KVCOMPASS_LAYOUT")[0]
            log = run / "deploy.log"
            log.write_text(startup)
        if not local:
            with log.open("a") as stream:
                stream.write(
                    "\nock.mmc.local_service.hbm.size is 0, ock.mmc.local_service.dram.size is 17179869184\n"
                )
        profile = store_reference.read_profile(log)
        (run / "execution-reference.json").write_text(json.dumps(profile))
        (run / "aisbench.stdout.log").write_text(bench)
        (run / "result.rows.csv").write_text("m,t,100,512,228,64,0,0,0,10,15,2,3,0.3,39.3\n")
        for label, body in (("before", before), ("after", after)):
            metrics = body + before.replace('engine="0"', 'engine="1"') + gauges
            (run / f"metrics.{label}.prom").write_text(metrics)
        if not off:
            with redirect_stdout(None):
                store_reference.verify_run(run, profile)
            live = dict(
                pid=12,
                config_sha256="calibration",
                mode="active",
                readiness=dict(ready=valid),
                effective_active=valid,
                shared_store_verified=not local,
                engine_state_offload=not local,
                ssd_enabled=not local,
                store_routing="adaptive",
                store_load=dict(feedback_by_tier=[0, 0]),
                closed=False,
                started_at=1,
                updated_at=2,
                **scope,
            )
            (run / "status.json").write_text(json.dumps(live))
            (run / "benchmark-status.json").write_text(json.dumps(live))
            (run / "journal.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            audit = summary.assess(rows, live, 512, 228, aisbench=window)
            (run / "routing-audit.json").write_text(json.dumps(audit))
        # The runner writes the client exit code before the live summary,
        # then sets the final exit code and closes the service.
        sha = (run / "commit.txt").read_text()
        (run / "trial.exit").write_text("0\n")
        passed, text = summary.summarize(
            run, 228, 512, offonly=off, commit=sha, expected_concurrency=64, dataset_label="hit80"
        )
        assert passed == valid, text
        (run / "summary.txt").write_text(text + "\n")
        (run / "trial.exit").write_text(f"{int(not passed)}\n")
        if not off:
            final = dict(live, closed=True, updated_at=3, effective_active=False, readiness={"ready": False})
            (run / "status.json").write_text(json.dumps(final))
            with (run / "journal.jsonl").open("a") as stream:
                stream.write('{"type":"close","pid":12,"pending_tracking":0}\n')

    for run in (pair.off, pair.old):
        evidence(run)
    launch = pair.tool.subprocess.run

    def replay(cmd, **kwargs):
        result = launch(cmd, **kwargs)
        evidence(pair.calls[0])
        return result

    monkeypatch.setattr(pair.tool.subprocess, "run", replay)
    text = pair.invoke("--run-if-needed", rc=0)
    assert text.count("定长完成 229/229") == 3 and "未保持 active" in text and "非同期对照" in text
    assert "配对复核通过" in pair.invoke(rc=0) and len(pair.calls) == 1
    brief = pair.invoke("--brief", "--run-if-needed", rc=0)
    assert "异常/派发后重建/stale_events 0/0/0" in brief and "非同期对照" in brief
    assert "未保持 active" in brief and "配对复核通过" in brief and len(pair.calls) == 1
    if local:
        assert "adaptive 相对 native" in brief
        with (pair.off / "deploy.log").open("a") as stream:
            stream.write("\nUnexpected AscendStoreConnector\n")
        assert "配对未通过" in pair.invoke()
    if mode in (SHM, SHM_FULL):
        assert ("实际外池命中对应共享 DRAM" if mode == SHM else "SSD 回载调价反馈为零") in text
        with (pair.off / "deploy.log").open("a") as stream:
            stream.write("\nock.mmc.local_service.hbm.size is 1073741824\n")
        assert "配对未通过" in pair.invoke()
