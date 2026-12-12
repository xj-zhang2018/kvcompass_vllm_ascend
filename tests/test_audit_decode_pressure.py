"""Frozen features must not see subsequent completions or unverified progress."""

import importlib
import json
from collections import Counter
from pathlib import Path

import pytest
from test_summarize_store_trial import BENCH, events


@pytest.fixture
def example(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    mod = importlib.import_module("audit_decode_pressure")
    # At dispatch 4 the existing decoders each have one request. Longer context
    # means *less* generation left here. Request 3 already released its slot.
    rows = []
    for i, when, end, rank in ((1, 10, 25, 0), (2, 11, 35, 1), (3, 12, 18, 1), (4, 20, 39, 1)):
        dispatch, first, finish = events(i, when)
        dispatch.update(monotonic_ns=when, dispatch_rank=rank, load_snapshot=dict(metrics_fresh=True))
        first.update(monotonic_ns=when + 1, engine_index=rank)
        finish.update(monotonic_ns=end, engine_index=rank, time=end)
        if i == 4:
            dispatch["decision"]["store"] = dict(
                progress_ranks=[True, True],
                matched_progress=[1, 1],
                decode_counts=[1, 1],
                decode_context_tokens=[103, 101],
                decode_ms_per_sequence=2,
            )
        rows.extend([dispatch, first, finish])
    return mod, sorted(rows, key=lambda r: r["monotonic_ns"])


def test_causal_features_and_fixed_cohort_label(example):
    mod, rows = example
    snapshot = list(mod.snapshots(rows, set(), 3, 2, Counter()))
    assert [r[-1] for r in snapshot[0][1]] == [1, 3]
    group = mod.compare(rows, set(), 3, 2)["groups"]["same_count"]
    assert group["pairs"] == 1
    assert group["concordance"] == dict(count=0.5, step=0, remaining=1)
    # Swap only the end times: the target flips, features stay identical.
    rows[-3]["monotonic_ns"], rows[-2]["monotonic_ns"] = 35, 25
    rows.sort(key=lambda r: r["monotonic_ns"])
    assert snapshot == list(mod.snapshots(rows, set(), 3, 2, Counter()))
    assert mod.compare(rows, set(), 3, 2)["groups"]["all"]["concordance"]["remaining"] == 0


@pytest.mark.parametrize("bad", ["stale", "partial", "preempt", "future_preempt", "invalid", "label_tie"])
def test_exclude_unverifiable_pairs(example, bad):
    mod, rows = example
    store = next(r for r in rows if r["monotonic_ns"] == 20)["decision"]["store"]
    if bad == "stale":
        store["progress_ranks"][0] = False
    if bad == "partial":
        store["matched_progress"][1] = 0
    if bad == "invalid":
        store["decode_context_tokens"][1] = 105
    if bad in ("preempt", "future_preempt"):
        rows.append(
            dict(
                type="engine_preemption", request_id="private-1", monotonic_ns=13 if bad == "preempt" else 24
            )
        )
        rows.sort(key=lambda r: r["monotonic_ns"])
    if bad == "label_tie":
        rows[-3]["monotonic_ns"] = rows[-2]["monotonic_ns"]
    with pytest.raises(ValueError, match="no complete"):
        mod.compare(rows, set(), 3, 2)


def test_read_only_original_audit_reconciliation(example, tmp_path):
    mod, rows = example
    bench = BENCH.replace("total │ 2 │", "total │ 4 │").replace("total │ 10 │", "total │ 20 │")
    (tmp_path / "aisbench.stdout.log").write_text(bench)
    (tmp_path / "result.rows.csv").write_text("m,t,100,5,4,3,2,0,0,10,15,2,3,0.3,39.3\n")
    issues = []
    window, _ = mod.client(tmp_path, 4, 5, [], issues)
    assert not issues
    for r in rows:
        r["time"] += window["business_start"]
        r["monotonic_ns"] += 100
    base = dict(pid=12, config_sha256="abc", store_routing="adaptive")
    status = dict(
        **base,
        shared_store_verified=True,
        discovery=dict(
            ranks=[
                dict(rank=i, engine_epoch=str(i), layout_verified=True, coverage="complete") for i in range(2)
            ]
        ),
    )
    rows = [
        dict(**base, type="start", monotonic_ns=0),
        *(
            dict(
                pid=12, type="discovery_invalidation", rank=i, reason="engine_state_bootstrap", monotonic_ns=0
            )
            for i in range(2)
        ),
        dict(pid=12, type="preemption_sample", counts=[0, 0], monotonic_ns=0),
        *events(0, window["warmup_start"]),
        *rows,
    ]

    def save():
        report = mod.assess(rows, status, 5, 4, aisbench=window)
        (tmp_path / "journal.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (tmp_path / "status.json").write_text(json.dumps(status))
        (tmp_path / "routing-audit.json").write_text(json.dumps(report))

    save()
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    report = mod.compare(*mod.read_run(tmp_path))
    assert report["business_requests"] == 4 and report["concurrency"] == 3
    assert "private" not in str(report) and before == {p: p.read_bytes() for p in tmp_path.iterdir()}
    rows[1]["reason"] = "engine_state_error"
    save()
    with pytest.raises(ValueError, match="uninterrupted"):
        mod.read_run(tmp_path)
