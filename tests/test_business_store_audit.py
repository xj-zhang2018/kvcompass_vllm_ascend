"""Offline trial gates for connector-free HBM and a DRAM-only host_shm pool."""

import json
import sys
from types import SimpleNamespace

import pytest
from test_compare_store_pair import pair as pair
from test_summarize_store_trial import trial as trial

from kvcompass_ascend.store_media import BUSINESS, LOCAL, SHM, SHM_FULL, business_fields, receipt_digest


def manifest(run, mode, arm="adaptive", **overrides):
    fields = business_fields(mode)
    fields.pop("config_sha256")
    fields.update(overrides)
    receipt = dict(fields, arm=arm, config_sha256=receipt_digest(fields))
    (run / "store-media.json").write_text(json.dumps(receipt))
    if mode in (SHM, SHM_FULL):
        for phase, reads in (("before", 0), ("after", 3)):
            (run / f"pool.{phase}.json").write_text(
                json.dumps(dict(get_hit_dram=reads, get_hit_ssd=0, rewarm=0, rewarm_fail=0))
            )
    return receipt


@pytest.fixture
def business_run(trial, tmp_path):
    run = tmp_path / "active"
    run.mkdir()
    for path in tmp_path.iterdir():
        if path.is_file():
            path.rename(run / path.name)
    return run


def local_metrics(run, *, external="absent"):
    gauge = (
        'vllm:cache_config_info{engine="0",num_gpu_blocks="120",block_size="32",'
        'cache_dtype="auto",enable_prefix_caching="True",mamba_cache_mode="align"} 1\n'
    )
    (run.parent / "bootstrap").mkdir(exist_ok=True)
    (run.parent / "bootstrap/cache-capacity.prom").write_text(gauge)
    (run / "cache-capacity.prom").write_text(gauge)
    for phase in ("before", "after"):
        path = run / f"metrics.{phase}.prom"
        lines = []
        for line in path.read_text().splitlines():
            if "external_prefix_cache_hits_total" in line:
                if external == "absent":
                    continue
                if external in ("zero", "query"):
                    line = line.replace("} 40", "} 0")
            if external != "hit":
                line = line.replace("} 240", "} 280")
            lines.append(line)
        path.write_text("\n".join(lines) + "\n" + gauge)


def prepare(trial, run, mode, *, inject=None, external="absent"):
    local = mode == LOCAL
    receipt = manifest(run, mode)
    if local:
        local_metrics(run, external=external)
    else:
        (run / "vllm.log").write_text(
            "ock.mmc.local_service.hbm.size is 0, ock.mmc.local_service.dram.size is 17179869184\n"
        )
    status = trial.load(run, "status.json")
    rows = [json.loads(row) for row in (run / "journal.jsonl").read_text().splitlines()]
    for record in (status, rows[0]):
        record.update(store_media_mode=mode, store_media_config_sha256=receipt["config_sha256"])
    status.update(shared_store_verified=not local, ssd_enabled=not local, engine_state_offload=not local)
    status["store_confidence"]["samples_dram"] = int(not local)
    status["engine_progress"] = [{"registry": {"tier_refresh": {"readable_samples_cpu": int(not local)}}}]
    for row in rows:
        if row["type"] == "dispatch":
            row["decision"]["tier_tokens"] = [[10, 0 if local else 20, 0]]
            row["decision"]["store"].update(mode="adaptive", feedback_by_tier=[0, 0])
        if local and row["type"] == "finish":
            row.update(
                actual_cached_tokens=row["actual_local_cached_tokens"], actual_external_cached_tokens=0
            )
    if inject:
        inject(rows, status)
    window = trial.aisbench_evidence((run / "aisbench.stdout.log").read_text())
    audit = trial.assess(rows, status, 5, 2, aisbench=window)
    (run / "routing-audit.json").write_text(json.dumps(audit))
    (run / "journal.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (run / "status.json").write_text(json.dumps(status))
    return audit


@pytest.mark.parametrize("external", ["absent", "zero", "hit", "query"])
def test_local_without_connector_metric_or_with_explicit_zero(trial, business_run, external):
    audit = prepare(trial, business_run, LOCAL, external=external)
    if external == "query":
        for phase, count in (("before", 0), ("after", 10)):
            with (business_run / f"metrics.{phase}.prom").open("a") as stream:
                stream.write(f'vllm:external_prefix_cache_queries_total{{engine="0"}} {count}\n')
    assert audit["store_media_mode"] == LOCAL and audit["actual"]["external_hit_fraction"] == 0
    passed, text = trial.summarize(business_run, 2, 5)
    assert passed == (external in ("absent", "zero")), text
    if external == "absent":
        assert "未上报/未上报" in text
    if external == "query":
        assert "出现外池命中或查询" in text
    assert "仅 vLLM 本地 HBM" in text and "P0 单轮压力覆盖 2" in text
    assert "共享池验证失败" not in text and "DRAM/SSD 累计反馈" not in text


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("warmup", "未通过"),
        ("pool", "关闭外池"),
        ("cost", "回载代价"),
        ("source", "跨 DP 外池来源"),
        ("prediction", "禁用层"),
        ("feedback", "调价反馈"),
        ("pending", "待回载"),
        ("samples", "置信度"),
    ],
)
def test_local_never_accepts_external_activity(trial, business_run, fault, reason):
    def inject(rows, status):
        decision = rows[4]["decision"]
        if fault == "warmup":
            rows[3]["actual_external_cached_tokens"] = 1
        elif fault == "pool":
            status["shared_store_verified"] = True
        elif fault == "cost":
            decision["reload_ms"] = [0.03]
        elif fault == "source":
            decision["store"]["external_sources"] = [0]
        elif fault == "prediction":
            decision["tier_tokens"] = [[1, 10, 0]]
        elif fault == "feedback":
            decision["store"]["feedback_by_tier"] = [1, 0]
        elif fault == "pending":
            decision["store"]["pending_tier_tokens"] = [[1, 0]]
        else:
            status["store_confidence"]["samples_dram"] = 1

    prepare(trial, business_run, LOCAL, inject=inject)
    passed, text = trial.summarize(business_run, 2, 5)
    assert not passed and reason in text, text


@pytest.mark.parametrize("fault", ["none", "hbm", "ssd", "unverified", "ssd_feedback", "missing_metrics"])
def test_shm_needs_verified_dram_and_all_metrics(trial, business_run, fault):
    def inject(rows, status):
        refresh = status["engine_progress"][0]["registry"]["tier_refresh"]
        if fault == "hbm":
            refresh["readable_samples_store_hbm"] = 1
        elif fault == "ssd":
            refresh["readable_samples_ssd"] = 1
        elif fault == "unverified":
            status["shared_store_verified"] = False
        elif fault == "ssd_feedback":
            status["store_load"]["feedback_by_tier"] = [1, 1]

    audit = prepare(trial, business_run, SHM, inject=inject)
    assert "shared-memory DRAM" in audit["scope"]
    if fault == "missing_metrics":
        local_metrics(business_run)
    passed, text = trial.summarize(business_run, 2, 5)
    assert passed == (fault == "none"), text
    if passed:
        assert "host_shm" in text and "0/16 GiB" in text and "可能含池内 HBM" not in text


@pytest.mark.parametrize("mode", BUSINESS)
def test_pair_control_names_and_physical_identity(pair, mode):
    tool, adaptive, off = pair
    manifest(adaptive, mode)
    manifest(off, mode, arm="offonly")
    valid, text = tool.compare(adaptive, off, "hit50")
    assert valid and ("adaptive 相对 native" if mode == LOCAL else "adaptive 相对 offonly") in text
    # Both arms using the same incorrect physical settings cannot validate each other.
    for arm, run in (("adaptive", adaptive), ("offonly", off)):
        manifest(run, mode, arm=arm, dram_bytes=8 << 30)
    valid, text = tool.compare(adaptive, off, "hit50")
    assert not valid and "未计算收益" in text and "%" not in text


@pytest.mark.parametrize("pool_hbm", [False, True])
def test_host_shm_ssd_allows_ssd_but_forbids_shared_hbm(trial, business_run, pool_hbm):
    def inject(rows, status):
        refresh = status["engine_progress"][0]["registry"]["tier_refresh"]
        refresh.update(readable_samples_ssd=3, readable_samples_store_hbm=int(pool_hbm))
        status["store_load"]["feedback_by_tier"] = [1, 2]
        status["store_confidence"]["samples_ssd"] = 1
        decision = rows[4]["decision"]
        decision["store"].update(feedback_by_tier=[1, 1], pending_tier_tokens=[[10, 5]])
        decision["tier_tokens"] = [[10, 15, 5]]

    prepare(trial, business_run, SHM_FULL, inject=inject)
    passed, text = trial.summarize(business_run, 2, 5)
    assert passed == (not pool_hbm), text
    assert "DRAM 和 SSD 合计" in text and "累计反馈 [1, 2]" in text
    assert "SSD 回载调价反馈为零" not in text


def test_two_host_shm_modes_cannot_be_paired(pair):
    tool, adaptive, off = pair
    manifest(adaptive, SHM)
    manifest(off, SHM_FULL, arm="offonly")
    valid, text = tool.compare(adaptive, off, "hit50")
    assert not valid and "未计算收益" in text and "%" not in text


def test_local_service_preflight_requires_positive_local_contract(trial, business_run, monkeypatch, capsys):
    import check_store_service as check
    import store_media_check
    import store_reference

    prepare(trial, business_run, LOCAL)
    config = SimpleNamespace(
        ssd_enabled=False,
        engine_state_offload=False,
        engine_contract={"native_hbm": True},
        workers=1,
        served_model="example",
        upstream="http://127.0.0.1:8811",
        request_timeout_s=5,
    )
    status = trial.load(business_run, "status.json")
    status.update(engine_progress=[dict(available=True, schema="store-progress-v1")])
    (business_run / "status.json").write_text(json.dumps(status))
    monkeypatch.setattr(check.Config, "load", lambda _: config)
    monkeypatch.setattr(check.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(store_reference, "verify_run", lambda *a: None)
    monkeypatch.setattr(store_media_check, "verify", lambda run, status: business_fields(LOCAL))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check",
            "--config",
            "active.json",
            "--run",
            str(business_run),
            "--before-benchmark",
            "--expect-routing",
            "adaptive",
        ],
    )

    def get(self, path):
        assert path in ("/health", "/v1/models")
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: dict(data=[dict(id="example")]))

    monkeypatch.setattr(check.httpx.Client, "get", get)
    check.main()
    assert '"inference_probes": 0' in capsys.readouterr().out
    (business_run / "status.json").write_text(json.dumps(dict(status, shared_store_verified=True)))
    with pytest.raises(SystemExit, match="without an external store"):
        check.main()
    config.engine_contract = {}
    with pytest.raises(SystemExit):
        check.main()


@pytest.mark.parametrize("fault", ["rewarm_fail", "get_hit_ssd", "reset", "missing"])
def test_shm_pool_counter_gates(trial, business_run, fault):
    prepare(trial, business_run, SHM)
    after = business_run / "pool.after.json"
    if fault == "missing":
        after.unlink()
    elif fault == "reset":
        (business_run / "pool.before.json").write_text(
            json.dumps(dict(get_hit_dram=10, get_hit_ssd=0, rewarm=0, rewarm_fail=0))
        )
    else:
        values = json.loads(after.read_text())
        values[fault] = 2
        after.write_text(json.dumps(values))
    passed, text = trial.summarize(business_run, 2, 5)
    assert not passed and "MemCache 计数" in text
