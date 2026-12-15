"""Reproduce the reported paired TTFT signs. Receive intervals here are synthetic, not NPU results."""

import json
import sys
from pathlib import Path

import pytest
from test_calib_store_tiers import sample_row
from test_host_shm_calibration import shm_rows

from kvcompass_ascend.store_media import SHM, SHM_FULL, business_fields


@pytest.fixture
def calibration(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import calibrate_store_tiers

    return calibrate_store_tiers


def timed(rows):
    """Add distinct, isolated request windows and a known positive wait rate."""
    for index, row in enumerate(rows, start=1):
        tier = row["tier"]
        if tier == "hbm":
            continue
        start = index * 1_000_000_000
        elapsed_ns = row["hit_tokens"] * (2000 if tier == "dram" else 8000)
        rid = "engine-" + row["request_id"]
        row.update(
            engine_request_id=rid,
            request_start_ns=start - 100,
            request_end_ns=start + elapsed_ns + 100,
            receive=dict(
                request_id=rid,
                rank=row["rank"],
                engine_epoch=row["engine_epoch"],
                started_ns=start,
                completed_ns=start + elapsed_ns,
                prompt_tokens=row["prompt_tokens"],
                external_tokens=row["external_tokens"],
                load_elapsed_ms=elapsed_ns / 1_000_000,
            ),
        )
    return rows


@pytest.mark.parametrize(
    "deltas,slope",
    [
        ((1.99, -0.57, -1.46), -0.00018563988095238),
        ((1.94, 7.23, -38.67), -0.00514434523809524),
        ((10.96, 3.22, -27.88), -0.0035014880952381),
        ((0, 0, 0), 0),
    ],
)
def test_paired_signs_replayed_without_clipping(calibration, deltas, slope, tmp_path, monkeypatch):
    rows = []
    for length, delta in zip((1280, 2560, 5120), deltas, strict=True):
        for repeat in range(3):
            for tier in ("hbm", "dram"):
                row = sample_row(tier, length, repeat)
                row.update(
                    store_media_mode=SHM,
                    store_media_config_sha256=business_fields(SHM)["config_sha256"],
                    media_before={"DRAM": 12},
                    media_after={"DRAM": 12},
                    ttft_ms=90 + (delta if tier == "dram" else 0),
                )
                rows.append(row)
    with pytest.raises(ValueError, match="no positive finite"):
        calibration.fit(rows, media=SHM)
    samples, report = tmp_path / "samples.jsonl", tmp_path / "reload.json"
    samples.write_text("".join(json.dumps(x) + "\n" for x in timed(rows)))
    monkeypatch.setattr(
        sys, "argv", ["calibrate", "fit", "--media", SHM, "--samples", str(samples), "--output", str(report)]
    )
    calibration.main()
    fitted = json.loads(report.read_text())
    assert fitted["gamma_ms_per_token"] == pytest.approx(0.002)
    assert "ssd_gamma_ms_per_token" not in fitted
    q = fitted["fit_quality"]["dram"]
    assert q["price_source"] == "receive_wait" and q["receive_samples"] == q["external_samples"] == 9
    assert q["paired_slope_ms_per_token"] == pytest.approx(slope)
    assert list(q["paired_median_ms"].values()) == pytest.approx(deltas)
    assert q["median_residual_rmse_ms"] == pytest.approx(0)


@pytest.mark.parametrize("failed_tier", ["dram", "ssd", "both", None])
def test_three_tier_keeps_positive_tier_price(calibration, failed_tier):
    rows = timed(shm_rows(SHM_FULL))
    for row in rows:
        if row["tier"] != "hbm" and failed_tier in ("both", row["tier"]):
            row["ttft_ms"] = 41
    report = calibration.fit(rows, media=SHM_FULL)
    for tier, price_key, ttft, wait in (
        ("dram", "gamma_ms_per_token", 0.02, 0.002),
        ("ssd", "ssd_gamma_ms_per_token", 0.07, 0.008),
    ):
        use_wait = failed_tier in ("both", tier)
        assert report[price_key] == pytest.approx(wait if use_wait else ttft)
        assert report["fit_quality"][tier]["price_source"] == ("receive_wait" if use_wait else "paired_ttft")


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "bad_ns",
        "wrong_epoch",
        "reuse",
        "nan",
        "invalid_hit",
        "negative_histogram",
        "unverified_get",
        "wrong_rank",
        "wrong_tokens",
    ],
)
def test_timing_cannot_authorize_bad_evidence(calibration, fault):
    rows = timed(shm_rows())
    for row in rows:
        row["ttft_ms"] = 42
    sample = rows[1]
    if fault == "missing":
        del sample["receive"]
    elif fault == "bad_ns":
        sample["receive"]["completed_ns"] += 1
    elif fault == "wrong_epoch":
        sample["receive"]["engine_epoch"] = "not-ours"
    elif fault == "reuse":
        sample["engine_request_id"] = rows[3]["engine_request_id"]
        sample["receive"]["request_id"] = rows[3]["engine_request_id"]
    elif fault == "nan":
        sample["ttft_ms"] = float("nan")
    elif fault == "invalid_hit":
        sample["local_tokens"] = False
    elif fault == "negative_histogram":
        sample.update(key_count=-1, media_before={"DRAM": -1}, media_after={"DRAM": -1})
    elif fault == "unverified_get":
        sample["counters_after"] = sample["counters_before"]
    elif fault == "wrong_rank":
        sample["receive"]["rank"] = 1
    elif fault == "wrong_tokens":
        sample["receive"]["external_tokens"] += 1
    with pytest.raises(ValueError):
        calibration.fit(rows, media=SHM)


def test_arbitrary_lengths_and_timing_outlier(calibration):
    rows = timed(
        [
            dict(
                sample_row(tier, n, i),
                store_media_mode=SHM,
                media_before={"DRAM": 12},
                media_after={"DRAM": 12},
                store_media_config_sha256=business_fields(SHM)["config_sha256"],
            )
            for n in (256, 768, 3584, 9216)
            for i in range(5)
            for tier in ("hbm", "dram")
        ]
    )
    rows[1]["receive"]["completed_ns"] += 500000
    rows[1]["receive"]["load_elapsed_ms"] += 0.5
    rows[1]["request_end_ns"] += 500000
    result = calibration.fit(reversed(rows), media=SHM)
    assert result["gamma_ms_per_token"] == pytest.approx(0.002)
    assert result["fit_quality"]["dram"]["receive_samples"] == 20
