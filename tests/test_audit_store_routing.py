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
