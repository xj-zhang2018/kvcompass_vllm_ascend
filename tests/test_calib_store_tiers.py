import importlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from kvcompass_ascend.store_media import SHM, SHM_FULL, business_fields


@pytest.fixture
def calibration(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("calibrate_store_tiers")


def sample_row(tier, hit, repeat):
    counters = dict(get_hit_dram=20, get_hit_ssd=10, rewarm=10, rewarm_fail=0)
    after = counters.copy()
    if tier != "hbm":
        after["get_hit_" + tier] += 12
    if tier == "ssd":
        after["rewarm"] += 12
    return dict(
        tier=tier,
        pair=f"{hit}-{repeat}",
        request_id=f"{hit}-{repeat}-{tier}",
        rank=0,
        local_tokens=hit if tier == "hbm" else 0,
        external_tokens=0 if tier == "hbm" else hit,
        client_cached_tokens=hit,
        prompt_tokens=hit + 1,
        hit_tokens=hit,
        prompt_sha256=str(hit),
        manifest_sha256=f"keys-{hit}",
        model="m",
        endpoint="test",
        config_sha256="cfg",
        api_pid=3,
        api_started_at=123.45,
        engine_epoch="epoch1",
        key_count=12,
        media_before={"SSD" if tier == "ssd" else "DRAM+SSD": 12},
        counters_before=counters,
        counters_after=after,
        ttft_ms=42 + hit * {"hbm": 0.0, "dram": 0.02, "ssd": 0.07}[tier],
    )


def rows():
    return [
        sample_row(tier, hit, repeat)
        for hit in (256, 512)
        for repeat in range(3)
        for tier in ("hbm", "dram", "ssd")
    ]


def test_fits_actual_paired_incremental_slope(calibration):
    samples = rows()
    # Repeated reads of a shared SSD-only key can hit the newly warmed DRAM replica.
    samples[2]["counters_after"]["get_hit_dram"] += 1
    result = calibration.fit(samples)
    assert result["gamma_ms_per_token"] == pytest.approx(0.02)
    assert result["ssd_gamma_ms_per_token"] == pytest.approx(0.07)
    assert result["config_sha256"] == "cfg"
    assert (result["api_pid"], result["api_started_at"], result["engine_epoch"]) == (3, 123.45, "epoch1")


def test_reports_fixed_overhead_model_mismatch_and_paired_scatter(calibration):
    samples = rows()
    for sample in samples:
        if sample["tier"] == "dram":
            sample["ttft_ms"] += 8 + int(sample["pair"].split("-")[1]) - 1
    result = calibration.fit(samples)
    diag = result["fit_quality"]["dram"]
    assert result["gamma_ms_per_token"] > 0.02
    assert diag["diagnostic_free_slope_ms_per_token"] == pytest.approx(0.02)
    assert diag["diagnostic_free_intercept_ms"] == pytest.approx(8)
    assert diag["by_hit_tokens"][256]["median_absolute_deviation_ms"] == pytest.approx(1)
    assert diag["by_hit_tokens"][256]["observed_minus_predicted_ms"] > 0
    assert diag["by_hit_tokens"][512]["observed_minus_predicted_ms"] < 0
    assert diag["median_residual_rmse_ms"] > 0


def test_nonpositive_cost_does_not_produce_an_active_price(calibration):
    samples = rows()
    for sample in samples:
        if sample["tier"] == "dram" and sample["hit_tokens"] == 256:
            sample["ttft_ms"] = 41
    assert calibration.fit(samples)["fit_quality"]["dram"]["nonpositive_median_hit_lengths"] == [256]
    for sample in samples:
        if sample["tier"] == "dram":
            sample["ttft_ms"] = 41
    with pytest.raises(ValueError, match="no positive finite reload slope"):
        calibration.fit(samples)


@pytest.mark.parametrize(
    "fault",
    [
        "stale",
        "mixed_shards",
        "mixed_reads",
        "reset",
        "preempted",
        "unpaired",
        "no_ssd_get",
        "rewarm_failed",
        "wrong_prompt",
        "wrong_config",
        "missing_epoch",
        "changed_engine",
        "changed_api",
        "reused_pid",
        "duplicate",
    ],
)
def test_refuses_unsupported_costs(calibration, fault):
    samples = rows()
    ssd = samples[2]
    if fault == "stale":
        ssd["media_before"] = {"SSD": 1}
    elif fault == "mixed_shards":
        ssd["media_before"] = {"SSD": 11, "DRAM+SSD": 1}
    elif fault == "mixed_reads":
        samples[1]["counters_after"]["get_hit_ssd"] += 1
    elif fault == "reset":
        ssd["counters_after"]["get_hit_dram"] = 0
    elif fault == "preempted":
        ssd["external_tokens"] -= 1
    elif fault == "no_ssd_get":
        ssd["counters_after"]["get_hit_ssd"] = ssd["counters_before"]["get_hit_ssd"]
    elif fault == "rewarm_failed":
        ssd["counters_after"]["rewarm_fail"] += 2
    elif fault == "wrong_prompt":
        ssd["prompt_sha256"] = "other"
    elif fault == "wrong_config":
        ssd["config_sha256"] = "other"
    elif fault == "missing_epoch":
        del ssd["engine_epoch"]
    elif fault == "changed_engine":
        ssd["engine_epoch"] = "epoch2"
    elif fault == "changed_api":
        ssd["api_pid"] += 1
    elif fault == "reused_pid":
        ssd["api_started_at"] += 1
    elif fault == "duplicate":
        samples.append(ssd)
    else:
        samples.pop()
    with pytest.raises(ValueError):
        calibration.fit(samples)


@pytest.mark.parametrize("engine_restarted", [False, True])
@pytest.mark.parametrize("media", [None, SHM, SHM_FULL])
def test_real_sse_and_journal_feedback_with_pool_snapshots(
    calibration, cfg, monkeypatch, tmp_path, engine_restarted, media
):
    import store_media_check

    from kvcompass_ascend import measure_receive

    if media:
        monkeypatch.setattr(store_media_check, "current", business_fields)
        cfg.namespace = f"{cfg.served_model}:{media}:test"
    receipt = {}
    tokens = [1, 2, 3, 4, 6]
    cfg.engine_state_enabled = cfg.engine_state_offload = True
    cfg.validate()
    journal = tmp_path / "journal.jsonl"
    journal.touch()
    status = tmp_path / "status.json"
    status.write_text(
        json.dumps(
            dict(
                pid=3,
                started_at=time.time() - 5,
                updated_at=time.time(),
                config_sha256=cfg.fingerprint(),
                mode="active",
                effective_active=False,
                engine_state_offload=True,
                ssd_enabled=False,
                active_options=dict(passthrough=True),
                readiness=dict(ready=True),
            )
        )
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            dict(
                schema=1,
                keys=["a"],
                keys_sha256=calibration.digest(["a"]),
                endpoint="local",
                rank=0,
                model=cfg.served_model,
                prompt_sha256=calibration.digest(tokens),
                hit_tokens=4,
                config_sha256=cfg.fingerprint(),
                engine_epoch="epoch1",
            )
        )
    )
    args = SimpleNamespace(
        command="sample",
        journal=journal,
        manifest=manifest,
        rank=0,
        tier="dram" if media == SHM else "ssd",
        media=media,
        hit_tokens=None,
        pair="a",
        samples=tmp_path / "samples.jsonl",
        evidence_window_s=10,
        status=None,
    )

    class Pool:
        endpoint = "local"
        nget = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def media(self, keys):
            if media == SHM:
                return {"a": {"DRAM"}}
            return {"a": {"DRAM", "SSD"} if self.nget else {"SSD"}}

        def counters(self):
            if media == SHM:
                return dict(get_hit_dram=3 + self.nget, get_hit_ssd=0, rewarm=0, rewarm_fail=0)
            return dict(get_hit_dram=3, get_hit_ssd=self.nget, rewarm=self.nget, rewarm_fail=0)

    monkeypatch.setitem(sys.modules, "store_calibration_pool", SimpleNamespace(StorePool=Pool))
    probes = []

    class State:
        def __init__(self, config, rank):
            assert config is cfg and rank == 0

        async def call(self, payload):
            if payload["op"] == "measure_receive":
                assert media and payload == dict(
                    op="measure_receive", epoch="epoch1", request_id=receipt["request_id"]
                )
                return {"receive": receipt}
            assert payload == {"op": "hello", "epoch": "epoch1"}
            probes.append(payload)
            if engine_restarted and len(probes) == 2:
                raise ValueError("engine epoch changed")

        def close(self):
            pass

    monkeypatch.setattr(calibration, "StateClient", State)
    monkeypatch.setattr(measure_receive, "StateClient", State)

    def handle(request):
        if request.url.path == "/health":
            return httpx.Response(200)
        input_json = json.loads(request.content)
        assert request.headers["X-data-parallel-rank"] == "0" and input_json["prompt"] == tokens
        Pool.nget += 1
        rid = "cmpl-" + input_json["request_id"] + "-0"
        receipt.update(
            request_id=rid,
            rank=0,
            engine_epoch="epoch1",
            started_ns=time.monotonic_ns(),
            prompt_tokens=len(tokens),
            external_tokens=4,
        )
        event = dict(
            type="dispatch", dispatch_rank=0, request_id=rid, pid=3, monotonic_ns=time.monotonic_ns()
        )
        end = dict(
            event,
            type="finish",
            engine_index=0,
            engine_error=False,
            abort_requested=False,
            actual_local_cached_tokens=0,
            actual_external_cached_tokens=4,
        )
        journal.write_text(json.dumps(event) + "\n" + json.dumps(end) + "\n")
        receipt["completed_ns"] = time.monotonic_ns()
        output = {
            "choices": [{"text": "x"}],
            "usage": {
                "prompt_tokens": 5,
                "prompt_tokens_details": {"cached_tokens": 4},
                "completion_tokens": 1,
            },
        }
        return httpx.Response(200, content="data: " + json.dumps(output) + "\n\ndata: [DONE]\n\n")

    with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(handle)) as client:
        if engine_restarted:
            with pytest.raises(ValueError, match="engine epoch changed"):
                calibration.run_request(args, cfg, client, tokens)
            assert not args.samples.exists()
            return
        calibration.run_request(args, cfg, client, tokens)
    row = json.loads(args.samples.read_text())
    assert row["ttft_ms"] > 0
    if media == SHM:
        assert row["media_before"] == row["media_after"] == {"DRAM": 1}
    else:
        assert row["media_before"] == {"SSD": 1} and row["media_after"] == {"DRAM+SSD": 1}
    if media:
        assert calibration.verified_receive_ms(row, media) > 0
    else:
        assert "receive" not in row
    assert row["config_sha256"] == cfg.fingerprint() and row["external_tokens"] == 4
    assert len(probes) == 2 and row["engine_epoch"] == "epoch1" and row["api_pid"] == 3


@pytest.mark.asyncio
async def test_measurement_accepts_ready_passthrough_with_modern_engine_snapshots(calibration, cfg, tmp_path):
    from test_active import active
    from test_engine_state import DirectClient, layout

    from kvcompass_ascend.engine_state import EngineRegistry
    from kvcompass_ascend.engine_subscriber import EngineStateSubscriber

    cfg.engine_state_enabled = cfg.engine_state_offload = True
    client, state = active(cfg, tmp_path, passthrough=True)
    state.attach_client(client)
    for rank in range(cfg.workers):
        record = dict(layout(rank=rank), vllm_abi=None, vllm_version="0.30.0", engine_state_offload=True)
        subscriber = EngineStateSubscriber(
            cfg, state.discovery, rank, client=DirectClient(EngineRegistry(record))
        )
        await subscriber.restore()
    status = state.snapshot()
    assert status["readiness"]["ready"] and not status["effective_active"]
    path = tmp_path / "measure.status.json"
    path.write_text(json.dumps(status))
    assert calibration.measurement_epoch(path, cfg) == (status["pid"], status["started_at"])
    for key, invalid in [
        ("config_sha256", "other"),
        ("effective_active", True),
        ("engine_state_offload", False),
    ]:
        path.write_text(json.dumps({**status, key: invalid}))
        with pytest.raises(ValueError, match="measurement passthrough"):
            calibration.measurement_epoch(path, cfg)


def test_long_calibration_uses_a_unique_short_seed_and_exact_token_count(calibration):
    payloads = []

    def tokenize(request):
        body = json.loads(request.content)
        assert request.url.path == "/tokenize" and body["add_special_tokens"] is False
        assert len(body["prompt"]) < 100
        payloads.append(body["prompt"])
        return httpx.Response(200, json={"tokens": [len(payloads), 3, 4]})

    with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(tokenize)) as client:
        long = calibration.calibration_prompt(client, "m", 128 * 1024 + 1)
        short = calibration.calibration_prompt(client, "m", 1)
    assert len(long) == 128 * 1024 + 1 and long[:4] == [1, 3, 4, 1]
    assert short == [2] and payloads[0] != payloads[1]
