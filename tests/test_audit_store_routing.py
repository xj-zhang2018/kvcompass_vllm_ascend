"""Check that service-journal audits distinguish observation, prediction and actual dispatch."""

import importlib
import json
import sys
from pathlib import Path

import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("audit_store_routing")


def start():
    return dict(type="start", pid=1, config_sha256="abc", store_routing="adaptive")


def request(rid="r"):
    base = dict(pid=1, request_id=rid)
    store = {
        "mode": "adaptive",
        "external_sources": [None, 0],
        "decode_ms": [0, 4],
        "progress_ranks": [False, True],
        "static_reload_ms": [0, 2],
    }
    dispatch = dict(
        **base,
        type="dispatch",
        dispatch_rank=1,
        prompt_tokens=100,
        requested_output_tokens=512,
        monotonic_ns=0,
        load_snapshot={"native_lb": {"rank": 0}, "native_inflight": [0, 2]},
        shadow_us=17,
        routing_mode="active",
        decision={"store": store, "tier_tokens": [[20, 0, 0], [0, 20, 10]], "reload_ms": [0, 3]},
    )
    first = dict(**base, type="first_token", engine_index=1, monotonic_ns=2_000_000)
    finish = dict(
        **base,
        type="finish",
        engine_index=1,
        monotonic_ns=10_000_000,
        actual_local_cached_tokens=10,
        actual_external_cached_tokens=20,
    )
    return [dispatch, first, finish]


def test_active_uses_selected_rank_and_matches_out_of_order_finishes(audit):
    a, b = request("a"), request("b")
    b[0]["load_snapshot"]["native_lb"]["rank"] = 1
    b[0]["decision"] = {"tier_tokens": [[0, 99, 0], [20, 0, 0]]}
    b[1]["monotonic_ns"] = 4_000_000
    b[2]["actual_external_cached_tokens"] = 40
    report = audit.assess([start(), a[0], b[0], a[1], b[1], b[2], a[2]])
    assert report["integrity"]["passed"] and report["completed_requests"] == 2
    assert report["routing"]["changed_fraction_of_comparable"] == 0.5
    assert report["dispatch_to_first_token_ms"]["mean"] == 3
    assert report["selection_us"]["p95"] == 17
    assert report["per_rank"]["0"]["requests"] == 0
    assert report["per_rank"]["1"]["max_decode"] == 2
    assert report["actual"]["external_hit_fraction"] == 0.3
    assert report["prediction"]["external"]["false_negative_rate"] == 0.5
    assert report["prediction"]["local"]["mean_absolute_error_tokens"] == 10
    assert report["prediction"]["external"]["mean_predicted_minus_actual_tokens"] == -15
    assert report["selected_reload_estimate_over_static"]["mean"] == 1.5
    for key in ("cross_rank_selected", "progress_selected", "adjusted_with_external_hit"):
        assert report["coverage"][key] == 1


def test_manual_disable_old_epoch_with_probe_filter(audit, tmp_path, monkeypatch, capsys):
    epoch = start()
    epoch.pop("store_routing")
    rows = request()
    rows[0].update(routing_mode="native", decision=None, fallback_reason="manual_disable", load_snapshot={})
    probe, pinned = request("probe"), request("pinned")
    probe[0]["requested_output_tokens"] = 1
    pinned[0]["explicit_rank"] = 0
    invalidation = dict(type="discovery_invalidation", pid=1, rank=1, reason="engine_state_error")
    events = [epoch, *rows, *probe, *pinned, invalidation]
    journal = tmp_path / "journal.jsonl"
    journal.write_text("".join(json.dumps(row) + "\n" for row in events))
    monkeypatch.setattr(sys, "argv", ["audit", "--run", str(tmp_path), "--output-tokens", "512"])
    audit.main()
    report = json.loads(capsys.readouterr().out)
    assert report["completed_requests"] == 1 and report["store_routing"] == "legacy"
    assert report["routing"]["fallback_reasons"] == {"manual_disable": 1}
    assert report["epoch_invalidations"] == {"engine_state_error": 1}
    assert report["routing"]["changed_fraction_of_comparable"] is None
    assert report["prediction"]["external"]["samples"] == 0
    assert report["actual"]["external_hit_fraction"] == 0.2
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--expected-requests", "2"])
    with pytest.raises(SystemExit, match="1"):
        audit.main()
    assert json.loads(capsys.readouterr().out)["integrity"]["issues"] == {"unexpected_request_count": 1}


def test_failures_are_visible_and_excluded_from_metrics(audit):
    bad_rank, bad_clock, failed = request("mismatch"), request("order"), request("failed")
    bad_rank[1]["engine_index"] = 0
    bad_clock[1]["monotonic_ns"] = 20_000_000
    failed[2]["abort_requested"] = True
    rows = [start(), *bad_rank, *bad_clock, *failed, *request("pending")[:2], *request("ok")]
    report = audit.assess(rows, {"pid": 1, "counters": {"journal_dropped": 9}})
    assert report["completed_requests"] == 1
    assert not report["integrity"]["passed"] and len(report["integrity"]["issues"]) == 5
    with pytest.raises(ValueError, match="single API epoch"):
        audit.assess([*rows, start()])
    with pytest.raises(ValueError, match="different API epochs"):
        audit.assess(rows, {"pid": 9})


def test_store_check_excludes_only_verified_probe_even_without_output_filter(
    audit, tmp_path, monkeypatch, capsys
):
    check = importlib.import_module("check_store_service")
    client_id = "a" * 32
    probe = request(f"cmpl-{client_id}-0")
    probe[0]["requested_output_tokens"] = 1
    business = [request(f"business-{i}") for i in range(233)]
    business[0][0]["requested_output_tokens"] = 1  # genuine one-token business request
    rows = [start(), *probe, *(event for group in business for event in group)]
    (tmp_path / "journal.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert audit.assess(rows)["completed_requests"] == 234
    check.record_probe(tmp_path, start(), probe[0], client_id)
    monkeypatch.setattr(sys, "argv", ["audit", "--run", str(tmp_path), "--expected-requests", "233"])
    audit.main()
    report = json.loads(capsys.readouterr().out)
    assert report["integrity"]["passed"]
    assert report["completed_requests"] == report["selection_us"]["samples"] == 233
    assert report["excluded_service_probe_ids"] == [probe[0]["request_id"]]


def test_probe_must_match_epoch_and_cannot_hide_an_incomplete_request(audit, tmp_path):
    check = importlib.import_module("check_store_service")
    client_id = "b" * 32
    probe = request("internal")
    probe[0].update(requested_output_tokens=1, external_request_id=f"cmpl-{client_id}-0")
    with pytest.raises(RuntimeError, match="restarted"):
        check.record_probe(tmp_path, {"pid": 2}, probe[0], client_id)
    check.record_probe(tmp_path, start(), probe[0], client_id)
    receipt = json.loads((tmp_path / "service-probes.jsonl").read_text())
    rows = [start(), *request("business"), *probe]
    report = audit.assess(rows[:-1], output_tokens=512, probes=[receipt])
    assert report["integrity"]["issues"] == {"missing_or_duplicate_first_or_finish": 1}
    for change in (dict(pid=2), dict(dispatch_ns=1), dict(client_request_id="x"), dict(request_id="r")):
        with pytest.raises(ValueError, match="unmatched service probe"):
            audit.assess(rows, probes=[{**receipt, **change}])
    with pytest.raises(ValueError, match="duplicate"):
        audit.assess(rows, probes=[receipt, receipt])


def test_error_kinds_and_timing_before_stale_dispatches(audit):
    before, after = request("before"), request("after")
    for dispatch, _, _ in (before, after):
        dispatch.update(routing_mode="native", decision=None, fallback_reason="stale_events")
    after[0]["monotonic_ns"] = 2_000_000
    error = dict(type="discovery_invalidation", pid=1, rank=0, reason="engine_state_error")
    old = dict(error, monotonic_ns=500_000)
    new = dict(error, monotonic_ns=1_000_000, error_kind="timeout", last_sync_age_s=2, forgotten_prefixes=7)
    bootstrap = dict(error, reason="engine_state_bootstrap", monotonic_ns=1_900_000)
    later = dict(error, rank=1, monotonic_ns=3_000_000)
    rows = [start(), *before, old, new, bootstrap, *after, later]
    report = audit.assess(rows)
    assert report["epoch_invalidations"] == {"engine_state_error": 3, "engine_state_bootstrap": 1}
    summary = report["engine_state"]
    assert summary["errors_by_rank"]["0"]["kinds"] == {"unknown": 1, "timeout": 1}
    assert summary["errors_by_rank"]["0"]["forgotten_prefixes"] == 7
    assert summary["errors_by_rank"]["0"]["last_sync_age_s"]["p50"] == 2
    assert summary["stale_events_without_prior_error"] == 1
    assert summary["stale_events_ms_since_last_error_any_rank"]["mean"] == 1


BENCH = """[2026-12-12 05:03:37,842] [ais_bench] [\x1b[32mINFO\x1b[0m] Start warmup, run with concurrency: 64
[2026-12-12 05:04:07,437] [ais_bench] [INFO] Warmup finished Total Count: 1 Success Count: 1 Failed Count: 0
[2026-12-12 05:04:07,549] [ais_bench] [INFO] Traffic request rate: 0 RPS with burstiness 1.0.
[2026-12-12 05:07:44,906] [ais_bench] [INFO] Inference tasks completed.
│ Total Requests          │ total   │ 2                  │
│ Failed Requests         │ total   │ 0                  │
│ Success Requests        │ total   │ 2                  │
"""


def timed_request(rid, when):
    rows = request(rid)
    for i, event in enumerate(rows):
        event["time"] = when + i
    return rows


def test_excludes_only_aisbench_warmup_by_phase_and_completed_counts(audit, tmp_path, monkeypatch, capsys):
    window = audit.aisbench_evidence(BENCH)
    business = window["business_start"]
    assert audit.aisbench_evidence(BENCH, "Asia/Shanghai")["business_start"] == business - 8 * 3600
    rows = [
        start(),
        *timed_request("repeat-a", business + 1),
        *timed_request("warmup", window["warmup_start"] + 1),
        *timed_request("repeat-b", business + 2),
    ]
    # All three prompts have the same length and request 512 tokens. Order is not evidence.
    assert not audit.assess(rows, output_tokens=512, expected_requests=2)["integrity"]["passed"]
    (tmp_path / "journal.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    log = tmp_path / "aisbench.stdout.log"
    log.write_text(BENCH)
    args = ["audit", "--run", str(tmp_path), "--output-tokens", "512", "--expected-requests", "2"]
    monkeypatch.setattr(sys, "argv", [*args, "--aisbench-log", str(log)])
    audit.main()
    report = json.loads(capsys.readouterr().out)
    assert report["integrity"]["passed"] and report["completed_requests"] == 2
    assert report["excluded_aisbench_warmup_ids"] == ["warmup"]


@pytest.mark.parametrize("problem", ["extra", "outside", "missing", "mixed", "other_epoch", "corrupt"])
def test_never_drops_an_ambiguous_request(audit, problem):
    window = audit.aisbench_evidence(BENCH)
    business, warm = window["business_start"], window["warmup_start"]
    probe = timed_request("warmup", warm + 1)
    rows = [start(), *probe, *timed_request("a", business + 1), *timed_request("b", business + 2)]
    if problem == "extra":
        rows.extend(timed_request("other", business + 3))
    elif problem == "outside":
        rows.extend(timed_request("other", warm - 4))
    elif problem == "missing":
        del probe[0]["time"]
    elif problem == "mixed":
        probe[-1]["time"] = business + 1
    elif problem == "other_epoch":
        window = audit.aisbench_evidence(BENCH, "Asia/Shanghai")
    elif problem == "corrupt":
        probe[-1]["engine_error"] = True
    report = audit.assess(rows, expected_requests=2, aisbench=window)
    assert not report["integrity"]["passed"]
    assert not report["excluded_aisbench_warmup_ids"]


@pytest.mark.parametrize(
    "bad",
    [
        BENCH + BENCH,
        BENCH.replace("Start warmup", "No warmup"),
        BENCH.replace("Failed Count: 0", "Failed Count: 1"),
        BENCH.replace("│ 0 ", "│ 1 "),
        BENCH.replace("05:04:07,549", "05:04:07,437"),
    ],
)
def test_aisbench_log_requires_one_complete_successful_run(audit, bad):
    with pytest.raises(ValueError, match="AISBench"):
        audit.aisbench_evidence(bad)
