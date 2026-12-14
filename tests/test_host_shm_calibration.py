"""Exercise both host_shm calibration paths without a live MemCache pool or NPU."""

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from test_calib_store_tiers import sample_row
from test_engine_state import layout
from test_store_reference import make_log

from kvcompass_ascend.config import Config
from kvcompass_ascend.store_media import SHM, SHM_FULL, business_fields


@pytest.fixture
def calibration(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import calibrate_store_tiers

    return calibrate_store_tiers


def shm_rows(media=SHM):
    return [
        dict(
            sample_row(tier, hit, repeat),
            media_before={"SSD" if tier == "ssd" else "DRAM": 12},
            media_after={"DRAM+SSD" if tier == "ssd" else "DRAM": 12},
            store_media_mode=media,
            store_media_config_sha256=business_fields(media)["config_sha256"],
        )
        for hit in (320, 1280, 5120)
        for repeat in range(3)
        for tier in (("hbm", "dram") if media == SHM else ("hbm", "dram", "ssd"))
    ]


@pytest.mark.parametrize("media", [SHM, SHM_FULL])
def test_host_shm_fit_cli_measured_only(calibration, monkeypatch, tmp_path, media):
    samples, output = tmp_path / "samples.jsonl", tmp_path / "reload.json"
    rows = shm_rows(media)
    samples.write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.setattr(
        sys,
        "argv",
        ["calibrate", "fit", "--media", media, "--samples", str(samples), "--output", str(output)],
    )
    calibration.main()
    report = json.loads(output.read_text())
    assert report["store_media_mode"] == media
    assert report["store_media_config_sha256"] == business_fields(media)["config_sha256"]
    if media == SHM:
        assert report["ssd_calibrated"] is False and "ssd_gamma_ms_per_token" not in report
    else:
        assert report["ssd_calibrated"] is True and report["ssd_gamma_ms_per_token"] == pytest.approx(0.07)
    assert report["gamma_ms_per_token"] == pytest.approx(0.02)
    expected = {"dram"} if media == SHM else {"dram", "ssd"}
    assert set(report["fit_quality"]) == expected
    for hit, values in report["matched_delta_ms_by_hit_tokens"].items():
        assert set(values) == expected and values["dram"] == pytest.approx([int(hit) * 0.02] * 3)
    with pytest.raises(ValueError, match="mode"):
        calibration.fit(rows)


@pytest.mark.parametrize("fault", ["no_ssd", "missing_rewarm", "pool", "mixed"])
def test_host_shm_ssd_requires_paired_physical_ssd_reads(calibration, fault):
    records = shm_rows(SHM_FULL)
    if fault == "no_ssd":
        records = [row for row in records if row["tier"] != "ssd"]
    elif fault == "missing_rewarm":
        records[2]["counters_after"]["rewarm"] = records[2]["counters_before"]["rewarm"]
    elif fault == "pool":
        records[2]["store_media_config_sha256"] = business_fields(SHM)["config_sha256"]
    else:
        records[2]["media_before"] = {"DRAM+SSD": 12}
    with pytest.raises(ValueError):
        calibration.fit(records, media=SHM_FULL)


@pytest.mark.parametrize(
    "fault",
    ["missing", "placement", "rewarm", "missing_get", "pool", "config", "epoch", "prompt", "tier", "cost"],
)
def test_host_shm_rejects_invalid_measurements(calibration, fault):
    records = shm_rows()
    row = records[1]
    if fault == "missing":
        records.pop()
    elif fault == "placement":
        row["media_before"] = {"DRAM+SSD": 12}
    elif fault == "rewarm":
        row["counters_after"]["rewarm"] += 1
    elif fault == "missing_get":
        row["counters_after"] = row["counters_before"].copy()
    elif fault == "pool":
        row["store_media_config_sha256"] = "b" * 64
    elif fault == "config":
        row["config_sha256"] = "other"
    elif fault == "epoch":
        row["engine_epoch"] = "other"
    elif fault == "prompt":
        row["prompt_sha256"] = "other"
    elif fault == "tier":
        row["tier"] = "ssd"
    elif fault == "cost":
        for record in records:
            record["ttft_ms"] = 90
    with pytest.raises(ValueError):
        calibration.fit(records, media=SHM)


@pytest.mark.parametrize("media", [SHM, SHM_FULL])
def test_host_shm_calibration_keeps_wire_layout_and_fences_costs(calibration, media):
    from configure_from_log import generate_config, retarget_base

    text = "\n".join(
        "KVCOMPASS_LAYOUT "
        + json.dumps(
            dict(
                layout(rank=rank),
                global_dp_size=4,
                tp_size=2,
                vllm_version="0.30.0",
                engine_state_enabled=True,
                engine_state_offload=True,
                ssd_enabled=True,
                cache_transfer_granularity=4,
                eagle_full_group_ids=[0],
                sparse_event_adapter=True,
                store_hbm_prefix_alignment=2,
                store_use_eagle=True,
            )
        )
        for rank in range(4)
    )

    def measure(namespace):
        cfg = retarget_base(Config(), workers=4, served_model="probe", namespace=namespace)
        return generate_config(cfg, text, store_measurement=True)

    base = measure(f"probe:{media}:test")
    samples = shm_rows(media)
    for row in samples:
        row.update(config_sha256=base.fingerprint(), model=base.served_model)
    costs = calibration.fit(samples, media=media)
    wrong = measure("probe:other")
    with pytest.raises(ValueError, match="host_shm"):
        generate_config(wrong, text, store_costs=dict(costs, config_sha256=wrong.fingerprint()))
    wrong_shm = measure(f"probe:{SHM_FULL if media == SHM else SHM}:test")
    with pytest.raises(ValueError, match="dedicated"):
        generate_config(wrong_shm, text, store_costs=dict(costs, config_sha256=wrong_shm.fingerprint()))
    with pytest.raises(ValueError, match="dedicated"):
        generate_config(base, text, store_costs=dict(costs, ssd_calibrated=media != SHM_FULL))
    active = generate_config(base, text, store_costs=costs)
    assert active.engine_contract["eagle_full_group_ids"] == [0]
    assert active.ssd_enabled and active.cpu_enabled
    assert active.gamma_ms_per_token == pytest.approx(0.02)
    assert active.ssd_gamma_ms_per_token == pytest.approx(0.07 if media == SHM_FULL else 0.02)


@pytest.mark.parametrize("media", [SHM, SHM_FULL])
def test_host_shm_collect_only_moves_replicas_with_storage(calibration, tmp_path, monkeypatch, media):
    import first_run_store_tiers as workflow

    cfg = tmp_path / "measure.json"
    cfg.write_text(json.dumps(Config().to_dict()))
    calls = []
    monkeypatch.setattr(workflow, "run", lambda script, command, *args: calls.append((command, args)))
    monkeypatch.setattr(workflow, "wait_for_measurement", lambda *args, **kwargs: None)
    monkeypatch.setattr(workflow, "prepare_lookahead", lambda *args: calls.append(("guard", ())))
    monkeypatch.setattr(workflow, "reset_local", lambda client: calls.append(("reset", ())))
    monkeypatch.setattr(
        workflow,
        "local_status",
        lambda path: {"discovery": {"ranks": [{"recovery_generation": 0}]}},
    )
    workflow.collect(tmp_path, tmp_path, object(), cfg, [320, 1280], 321, 0, 3, media=media)
    samples = [dict(zip(args[::2], args[1::2], strict=True)) for name, args in calls if name == "sample"]
    assert all(args["--media"] == media for args in samples)
    assert calls[-1][1][:2] == ("--media", media)
    if media == SHM_FULL:
        assert [args["--tier"] for args in samples] == (
            ["hbm", "dram", "ssd", "hbm", "ssd", "dram", "hbm", "dram", "ssd"] * 2
        )
        assert [args[1] for name, args in calls if name == "place"] == [
            args["--tier"] for args in samples if args["--tier"] != "hbm"
        ]
        return
    assert [name for name, _ in calls] == [
        "prompt",
        "seed",
        "guard",
        "sample",
        "guard",
        "reset",
        "sample",
    ] * 6 + ["fit"]
    assert [args["--tier"] for args in samples] == ["hbm", "dram"] * 6
    for hbm, dram in zip(samples[::2], samples[1::2], strict=True):
        assert dram == {**hbm, "--tier": "dram"}


@pytest.mark.parametrize(
    "media,blocks,eager,dram,error",
    [
        (None, 44, False, 16, None),
        (None, 42, False, 16, "pool_blocks"),
        (SHM, 42, False, 16, None),
        (SHM, 42, True, 16, "mode"),
        (SHM, 42, False, 8, "runtime allocations"),
        (SHM_FULL, 42, False, 16, None),
        (SHM_FULL, 42, False, 8, "runtime allocations"),
    ],
)
def test_bootstrap_reference_and_physical_checks(
    calibration, monkeypatch, tmp_path, media, blocks, eager, dram, error
):
    import first_run_store_tiers as workflow
    import store_media_check

    monkeypatch.setenv("KVCOMPASS_STORE_REFERENCE_LOG", str(make_log(tmp_path / "reference")))
    actual = make_log(tmp_path / "observed", blocks=blocks, eager=eager).read_text()
    client, process = MagicMock(), MagicMock()
    client.get.return_value.is_success = True
    process.poll.return_value = None
    starts = []

    def start(command, *, stdout, **kwargs):
        starts.append(command)
        stdout.write(actual + "\nock.mmc.local_service.hbm.size is 0\n")
        stdout.write(f"ock.mmc.local_service.dram.size is {dram * 1024**3}\n")
        stdout.flush()
        return process

    monkeypatch.setattr(workflow.subprocess, "Popen", start)
    monkeypatch.setattr(workflow.socket, "socket", MagicMock())
    monkeypatch.setattr(workflow.httpx, "Client", lambda **_: nullcontext(client))
    monkeypatch.setattr(store_media_check, "current", business_fields)
    with pytest.raises(ValueError, match=error) if error else nullcontext():
        with workflow.server("bootstrap", tmp_path, None, [], 10, media=media) as (run, _):
            proof = json.loads((run / "execution-verified.json").read_text())
            assert proof["pool_blocks"] == blocks
            assert proof["cudagraph_mode"] == "FULL_DECODE_ONLY"
            assert proof["speculative_enforce_eager"] is True and proof["num_speculative_tokens"] == 3
    script = str(workflow.SCRIPTS / "serve_store_tiers.py")
    args = [sys.executable, script, "bootstrap", "--run", str(tmp_path / "bootstrap")]
    assert starts == [args + (["--media", media] if media else [])]
    process.terminate.assert_called_once_with()
