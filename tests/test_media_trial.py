"""Only compare trials with the same physical pool, including unselected DP candidates."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from test_compare_store_pair import pair as pair  # pytest fixture
from test_summarize_store_trial import trial as trial  # pytest fixture

from kvcompass_ascend.store_media import FULL, receipt_digest


def write_receipt(run, mode, digest=None, *, offonly=False, scale=1):
    fields = dict(
        mode=mode,
        hbm_bytes=(0 if mode == FULL else 2**30) * scale,
        dram_bytes=(0 if mode == "hbm" else 16 * 2**30) * scale,
        media=int(mode == FULL),
        storage=mode == FULL,
        protocol="device_rdma",
    )
    receipt = dict(
        fields, arm="offonly" if offonly else "adaptive", config_sha256=digest or receipt_digest(fields)
    )
    (run / "store-media.json").write_text(json.dumps(receipt))
    (run / ("deploy.log" if offonly else "vllm.log")).write_text(
        f"ock.mmc.local_service.hbm.size is {fields['hbm_bytes']}, "
        f"ock.mmc.local_service.dram.size is {fields['dram_bytes']}\n"
    )
    return receipt


def prepare(trial, run, mode="hbm", *, change=None):
    receipt = write_receipt(run, mode)
    rows = list(map(json.loads, (run / "journal.jsonl").read_text().splitlines()))
    status = trial.load(run, "status.json")
    for record in (status, rows[0]):
        record.update(store_media_mode=mode, store_media_config_sha256=receipt["config_sha256"])
    dram = mode == "hbm-dram"
    status["store_load"]["feedback_by_tier"] = [int(dram), 0]
    status["store_confidence"]["samples_dram"] = int(dram)
    for row in rows:
        if row["type"] == "dispatch":
            row["decision"]["tier_tokens"] = [[10, 20 if dram else 0, 0]]
            row["decision"]["store"].update(mode="adaptive", feedback_by_tier=[0, 0])
    if change:
        change(rows, status)
    (run / "status.json").write_text(json.dumps(status))
    (run / "journal.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    window = trial.aisbench_evidence((run / "aisbench.stdout.log").read_text())
    audit = trial.assess(rows, status, 5, 2, aisbench=window)
    (run / "routing-audit.json").write_text(json.dumps(audit))
    return rows, status, audit


@pytest.mark.parametrize("mode,totals", [("hbm", "[20, 0, 0]"), ("hbm-dram", "[20, 40, 0]")])
def test_reduced_summary_separates_predictions_from_pool_hits(trial, tmp_path, mode, totals):
    prepare(trial, tmp_path, mode)
    passed, text = trial.summarize(tmp_path, 2, 5)
    assert passed and f"存储模式 {mode}" in text
    assert totals in text and "外池 20.00%" in text and "池内 HBM" in text
    assert "private-" not in text and trial.media_receipt(tmp_path)["config_sha256"] not in text


@pytest.mark.parametrize("failure", ["missing", "bad_mode", "bad_hash", "journal", "status", "allocation"])
def test_receipt_matches_epoch_and_status(trial, tmp_path, failure):
    def change(rows, status):
        if failure == "journal":
            rows[0].pop("store_media_mode")
        if failure == "status":
            status["store_media_config_sha256"] = "3" * 64

    prepare(trial, tmp_path, change=change)
    if failure == "missing":
        (tmp_path / "store-media.json").unlink()
    if failure == "bad_mode":
        write_receipt(tmp_path, "hbm-dram")
    if failure == "bad_hash":
        write_receipt(tmp_path, "hbm", "private")
    if failure == "allocation":
        (tmp_path / "vllm.log").write_text("ock.mmc.local_service.hbm.size is 1\n")
    passed, text = trial.summarize(tmp_path, 2, 5)
    assert not passed and "private" not in text


@pytest.mark.parametrize(
    "failure,reason",
    [
        ("stale", "stale_events"),
        ("error", "状态异常"),
        ("passive", "未观察到 adaptive"),
        ("missing", "分层预测"),
        ("forbidden", "分层预测"),
        ("status_feedback", "调价反馈"),
        ("journal_feedback", "调价反馈"),
    ],
)
def test_reject_faults_and_hidden_media_leaks(trial, tmp_path, failure, reason):
    def change(rows, status):
        d = rows[4]  # first business dispatch
        if failure == "stale":
            d.update(routing_mode="native", fallback_reason="stale_events", decision=None)
        if failure == "error":
            rows.append(dict(type="discovery_invalidation", pid=12, rank=0, reason="engine_state_error"))
        if failure == "passive":
            for dispatch in (d, rows[7]):
                dispatch.update(routing_mode="native")
        if failure == "missing":
            d["decision"].pop("tier_tokens")
        if failure == "forbidden":
            d["decision"]["tier_tokens"] = [[10, 1, 0]]
        if failure == "status_feedback":
            status["store_load"]["feedback_by_tier"] = [1, 0]
        if failure == "journal_feedback":
            d["decision"]["store"]["feedback_by_tier"] = [0, 1]

    prepare(trial, tmp_path, change=change)
    passed, text = trial.summarize(tmp_path, 2, 5)
    assert not passed and reason in text


def test_check_all_candidates_even_when_fallen_back(trial, tmp_path):
    rows, status, report = prepare(trial, tmp_path, "hbm-dram")
    d = rows[4]
    d.update(routing_mode="native", fallback_reason="time_budget")
    d["decision"]["tier_tokens"].append([0, 0, 5])
    issues = []
    trial.check_media(trial.media_receipt(tmp_path), rows, status, report, [d], 2, [], issues)
    assert "禁用层" in issues[0]


@pytest.mark.parametrize("mode", ["hbm", "hbm-dram", FULL])
def test_same_mode_and_same_pool_required(pair, mode):
    module, adaptive, offonly = pair
    write_receipt(adaptive, mode)
    valid, text = module.compare(adaptive, offonly, "hit80")
    assert not valid and "仅趋势" in text and "达标" not in text
    for other, kwargs in (
        ("hbm" if mode == FULL else FULL, dict(offonly=True)),
        (mode, dict(offonly=True, scale=2)),
        (mode, dict(offonly=True, digest="0" * 64)),
        (mode, dict(offonly=True, digest="private")),
        (mode, dict(offonly=False)),  # copied adaptive receipt
    ):
        write_receipt(offonly, other, **kwargs)
        valid, text = module.compare(adaptive, offonly, "hit80")
        assert not valid and "未计算收益" in text and "%" not in text and "private" not in text
    write_receipt(offonly, mode, offonly=True)
    valid, text = module.compare(adaptive, offonly, "hit80")
    assert valid and mode in text and "达标" in text


@pytest.mark.parametrize("failure", [None, "missing", "short", "inspect", "journal", "wrong_arm"])
def test_offonly_receipt_requires_its_own_log_and_complete_reference(trial, tmp_path, monkeypatch, failure):
    write_receipt(tmp_path, "hbm", offonly=True)
    monkeypatch.setattr(sys.modules["store_media_check"], "read_profile", trial.read_profile)
    (tmp_path / "status.json").unlink()
    if failure != "journal":
        (tmp_path / "journal.jsonl").unlink()
    reference = tmp_path / "execution-reference.json"
    if failure == "missing":
        reference.unlink()
    if failure == "short":
        reference.write_text("{}")
    if failure == "inspect":
        with (tmp_path / "deploy.log").open("a") as stream:
            stream.write("kvcompass_ascend.diagnostics.Inspect\n")
    if failure == "wrong_arm":
        write_receipt(tmp_path, "hbm", offonly=False)
    passed, text = trial.summarize(tmp_path, 2, 5, offonly=True)
    assert passed == (failure is None)
    if passed:
        assert "纯卸载存储模式 hbm" in text
    else:
        assert ("实验臂" if failure == "wrong_arm" else "执行凭证") in text


def test_scan_samples_are_separate_from_completions(trial, tmp_path):
    def observations(rows, status):
        status["engine_progress"] = [
            dict(registry=dict(tier_refresh=dict(readable_samples_store_hbm=31, readable_samples_cpu=2))),
            dict(registry=dict(tier_refresh=dict(readable_samples_store_hbm=1))),
        ]

    prepare(trial, tmp_path, "hbm-dram", change=observations)
    passed, text = trial.summarize(tmp_path, 2, 5)
    assert passed and "HBM/DRAM/SSD [32, 2, 0]" in text
    assert "1/16 GiB" in text and "batch_alloc.media=0" in text
    prepare(trial, tmp_path, "hbm", change=observations)
    passed, text = trial.summarize(tmp_path, 2, 5)
    assert not passed and "禁用层的可读副本" in text


def test_reject_partial_store_failure(trial, tmp_path):
    prepare(trial, tmp_path)
    with (tmp_path / "vllm.log").open("a") as f:
        f.write("Failed to put 1 keys out of 128\n")
    passed, text = trial.summarize(tmp_path, 2, 5)
    assert not passed and "外池写入失败" in text


@pytest.mark.parametrize("offonly", [False, True])
def test_transport_errors_alone_invalidate_both_arms(trial, tmp_path, monkeypatch, offonly):
    if offonly:
        write_receipt(tmp_path, "hbm", offonly=True)
        monkeypatch.setattr(sys.modules["store_media_check"], "read_profile", trial.read_profile)
        for name in ("status.json", "journal.jsonl"):
            (tmp_path / name).unlink()
    else:
        prepare(trial, tmp_path)
    assert trial.summarize(tmp_path, 2, 5, offonly=offonly)[0]
    with (tmp_path / ("deploy.log" if offonly else "vllm.log")).open("a") as stream:
        stream.write("ERROR [HYBM device_rdma_transport_manager.cpp:465 WriteRemoteAsync] failed, ret: -2\n")
    passed, text = trial.summarize(tmp_path, 2, 5, offonly=offonly)
    assert not passed and "HYBM RDMA" in text and "WriteRemoteAsync=1@L2" in text
    assert "KV 回载失败" not in text and "KV 外池写入失败" not in text


def test_historical_summaries_keep_their_original_gate(trial, tmp_path):
    data = "WriteRemoteAsync failed, ret: -2\nFailed to put 1 keys out of 4\n"
    (tmp_path / "vllm.log").write_text(data)
    passed, text = trial.summarize(tmp_path, 2, 5)
    assert passed and "传输故障" not in text
    prepare(trial, tmp_path)
    with (tmp_path / "vllm.log").open("a") as stream:
        stream.write(data + "Failed to get 1 keys out of 2\nFailing 1 request(s) due to KV load failure\n")
    passed, text = trial.summarize(tmp_path, 2, 5)
    assert not passed and "KV 回载失败" in text and "KV 外池写入失败" in text
    assert "get=1@" in text and "load_failure=1@" in text


def test_transport_cli_counts_lines_without_identifiers(tmp_path):
    log = tmp_path / "private-location.log"
    script = Path(__file__).resolve().parents[1] / "scripts" / "store_transport.py"

    def check(code):
        proc = subprocess.run(
            [sys.executable, script, "--log", log], capture_output=True, text=True, timeout=5
        )
        assert proc.returncode == code
        for field in ("private", "0x123", str(tmp_path), "HYBM device", "chatcmpl", "scheduler.py"):
            assert field not in proc.stdout + proc.stderr
        return proc.stdout

    check(2)
    log.touch()
    check(2)
    log.write_text("ReadRemoteAsync success\nWriteRemoteAsync failed=0\nGetRegAddress ok\n")
    assert "匹配 0 行" in check(0)
    data = (
        "[2026-12-14 04:15:06.348] [HYBM device GetRegAddress] Input address not register, addr:0x123\n"
        "[HYBM device GetRegAddress] Input address not register, private\n"
        "[HYBM device CorrectHostRegWr] rAddr not register: size: 49152\n"
        "[HYBM device CorrectHostRegWr] lAddr not register: size: 49152\n"
        "[HYBM device RemoteIO] CorrectHostRegWr failed : -2\n"
        "[HYBM device WriteRemoteAsync] failed, ret: -2 WriteRemoteAsync failed\n"
        "[HYBM device ReadRemoteAsync] failed, ret: -2\n"
        "ERROR 12-14 04:15:17 [scheduler.py:3231] Failing 1 request(s) due to KV load failure chatcmpl\n"
        "Failed to store KV cache for request private\n"
        "Failed to put 1 keys out of 6. private\n"
        "Failed to get 1 keys out of 6. private\n"
    ).encode()
    log.write_bytes(b"\xff\x1b[0m" + data)
    text = check(1)
    assert "匹配 11 行" in text and "GetRegAddress=2@L1(04:15:06)" in text
    assert "load_failure=1@L8(04:15:17)" in text and "put=2@L9" in text and "get=1@L11" in text
    for key in ("rAddr", "lAddr", "CorrectHostRegWr", "WriteRemoteAsync", "ReadRemoteAsync"):
        assert key + "=1@" in text
    assert log.read_bytes() == b"\xff\x1b[0m" + data


def test_transport_reports_ranges_without_exposing_addresses(trial, tmp_path):
    from store_transport import scan_transport

    def error(start, *, repeat=False):
        region = "RegMemResult(size=1024, addr: 0x3000, regAddress: 0x4000), "
        return (
            "[GetRegAddress] Input address not register, size: 128, map: "
            + region * (2 if repeat else 1)
            + ", inputAddr: "
            + start
            + "\n"
        )

    log = tmp_path / "deploy.log"
    log.write_text(
        error("0x2fff")
        + error("0x3400")
        + error("0x3381")
        + error("0x3380")
        + error("0x3300", repeat=True)
        + error("masked")
    )
    text, issues = scan_transport(log)
    assert issues and "0x" not in text and "1024" not in text
    for category in ("起点在区间前=1", "起点在区间后=1", "尾部越界=1", "打印区间内=1", "无法判别=2"):
        assert category in text
