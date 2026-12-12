"""Replay a pre-upgrade journal without using the future completion for the current choice."""

import copy
from pathlib import Path

import pytest
from test_shared_store import TOKENS, seed
from test_store_load import runtime


def test_screen_old_control_then_check_generation_and_score(cfg, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from replay_store_admission import screen

    service = runtime(cfg, tmp_path)
    seed(service.discovery, 0, "CPU")
    status = service.snapshot()
    window = dict(
        warmup_start=0, warmup_end=1, warmup_count=0, business_start=2, business_end=8, business_count=1
    )
    decision = service.policy.decide(TOKENS).to_dict()
    decision["store"].pop("confidence")
    decision["store"].pop("decode_step_ms")
    rank = decision["rank"]
    preview = dict(rank=1 - rank, scores=[2, 1], waiting=[1, 0], kv_usage=[0.9, 0.4])
    common = dict(request_id="request", pid=status["pid"])
    rows = [
        service.rows[0],
        dict(
            **common,
            type="dispatch",
            dispatch_rank=rank,
            routing_mode="active",
            time=3,
            monotonic_ns=3,
            decision=decision,
            prompt_tokens=len(TOKENS),
            load_snapshot=dict(metrics_fresh=True, native_lb=preview),
        ),
        dict(**common, type="first_token", engine_index=rank, time=4, monotonic_ns=4),
        dict(
            **common,
            type="finish",
            engine_index=rank,
            time=5,
            monotonic_ns=5,
            actual_local_cached_tokens=0,
            actual_external_cached_tokens=8,
            actual_cached_tokens=8,
        ),
    ]
    report = screen(cfg, rows, status, window)
    assert report["old_overrides"] == 1 and report["proposed_overrides"] == 0
    assert report["differences"][0]["reason"] == "store_decode_pressure"
    assert report["confidence"]["samples_dram"] == 1
    assert screen(cfg, rows, status, window) == report
    bad = copy.deepcopy(rows)
    bad[1]["decision"]["scores_ms"][0] += 1
    with pytest.raises(ValueError, match="reproduce"):
        screen(cfg, bad, status, window)
    with pytest.raises(ValueError, match="generation"):
        screen(
            cfg,
            rows + [dict(type="discovery_invalidation", pid=status["pid"], reason="reset")],
            status,
            window,
        )
    with pytest.raises(ValueError, match="verified"):
        screen(cfg, rows, dict(status, shared_store_verified=False), window)
