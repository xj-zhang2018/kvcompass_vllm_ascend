"""Check active readiness, warm a prefix, then correlate one unpinned request with the routing journal."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx
from calibrate_prefill import calibration_prompt
from probe_cache_locality import complete
from smoke_active import correlated

from kvcompass_ascend.config import Config
from kvcompass_ascend.store_load import STORE_MODES
from kvcompass_ascend.store_media import LOCAL


def record_probe(run, status, dispatch, client_id):
    """Keep successful unpinned health checks separate from business requests."""
    if dispatch["pid"] != status["pid"]:
        raise RuntimeError("API restarted during the store check")
    probe = {
        "pid": dispatch["pid"],
        "config_sha256": status["config_sha256"],
        "request_id": dispatch["request_id"],
        "dispatch_ns": dispatch["monotonic_ns"],
        "client_request_id": client_id,
    }
    with (run / "service-probes.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(probe) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--expect-routing", choices=STORE_MODES)
    parser.add_argument(
        "--before-benchmark",
        action="store_true",
        help="require reference parity and readiness without injecting inference traffic",
    )
    args = parser.parse_args()
    cfg = Config.load(args.config)
    # A local run must carry the positive, measured no-connector contract.
    # An arbitrary non-offload config or a dropped pool does not qualify.
    local = (getattr(cfg, "engine_contract", None) or {}).get("native_hbm") is True
    if local:
        if cfg.ssd_enabled or cfg.engine_state_offload or not (args.run / "store-media.json").is_file():
            parser.error("local HBM requires its own no-connector calibration and media receipt")
    elif not cfg.ssd_enabled or not cfg.engine_state_offload:
        parser.error("supply the measured Store configuration")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "kvcompass_ascend.readiness",
            "--mode",
            "active",
            "--config",
            args.config,
            "--status",
            str(args.run / "status.json"),
            "--timeout",
            "600",
        ],
        check=True,
    )
    args.model, args.output_tokens, args.ignore_eos = cfg.served_model, 1, True
    status = json.loads((args.run / "status.json").read_text())
    from store_reference import RECEIPT, verify_run

    reference = args.run / RECEIPT
    if reference.is_file():
        verify_run(args.run, json.loads(reference.read_text()))
    elif args.before_benchmark:
        raise SystemExit("pre-benchmark verification requires KVCOMPASS_STORE_REFERENCE_LOG at launch")
    if (args.run / "store-media.json").exists() or "store_media_mode" in status:
        from store_media_check import verify

        print(json.dumps(verify(args.run, status=status)), flush=True)
    routing = status.get("store_routing", "baseline")
    if args.expect_routing and routing != args.expect_routing:
        raise SystemExit(f"expected {args.expect_routing} routing, got {routing}")
    if local:
        if (
            status.get("store_media_mode") != LOCAL
            or status.get("shared_store_verified") is not False
            or status.get("engine_state_offload") is not False
            or status.get("ssd_enabled") is not False
            or routing != "adaptive"
        ):
            raise SystemExit("expected active local HBM routing without an external store")
    elif routing != "baseline" and not status.get("shared_store_verified"):
        raise SystemExit("DP replicas lack a verified shared store identity; inspect EngineState status")
    if routing in ("phases", "adaptive"):
        progress = status.get("engine_progress", [])
        if len(progress) != cfg.workers or not all(
            p.get("available") and p.get("schema") == "store-progress-v1" for p in progress
        ):
            raise SystemExit(f"missing store progress on one or more ranks: {progress}")
    journal = args.run / "journal.jsonl"
    with httpx.Client(base_url=cfg.upstream, timeout=cfg.request_timeout_s, trust_env=False) as client:
        client.get("/health").raise_for_status()
        models = client.get("/v1/models")
        models.raise_for_status()
        if args.model not in [m["id"] for m in models.json()["data"]]:
            raise RuntimeError("the expected model is missing from /v1/models")
        if args.before_benchmark:
            print(
                json.dumps(
                    dict(
                        store_routing=routing,
                        shared_store_verified=status.get("shared_store_verified"),
                        mode=status["mode"],
                        inference_probes=0,
                    )
                )
            )
            return
        alignment = (
            cfg.engine_contract["geometry"]["hit_alignment_tokens"]
            if local
            else cfg.engine_contract["cache_transfer_granularity"]
        )
        maximum = cfg.engine_contract["runtime_limits"]["max_model_len"]
        tokens = calibration_prompt(client, args.model, min(maximum - 1, max(2049, alignment * 2 + 1)))
        if complete(client, args, tokens, 0, "warm", [])["failed"]:
            raise RuntimeError("pinned warm request failed")
        offset = journal.stat().st_size
        probe = complete(client, args, tokens, None, "route", [])
        if probe["failed"]:
            raise RuntimeError(f"unpinned request failed: {probe}")
    case = {"id": probe["client_request_id"]}
    for _ in range(60):
        with journal.open("rb") as f:
            f.seek(offset)
            rows = [json.loads(line) for line in f if line.endswith(b"\n")]
        dispatch = correlated(rows, case, "dispatch")
        finish = correlated(rows, case, "finish")
        if len(dispatch) == len(finish) == 1:
            row, end = dispatch[0], finish[0]
            decision = row.get("decision") or {}
            print(
                json.dumps(
                    dict(
                        request_id=row["request_id"],
                        store_routing=routing,
                        shared_store_verified=status.get("shared_store_verified"),
                        store=decision.get("store"),
                        rank=row["dispatch_rank"],
                        routing_mode=row.get("routing_mode"),
                        fallback=row.get("fallback_reason"),
                        tier_tokens=decision.get("tier_tokens"),
                        reload_ms=decision.get("reload_ms"),
                        local=end.get("actual_local_cached_tokens"),
                        external=end.get("actual_external_cached_tokens"),
                    ),
                    indent=2,
                )
            )
            if (
                row.get("routing_mode") != "active"
                or row.get("fallback_reason") is not None
                or decision.get("tier_tokens") is None
                or (routing != "baseline" and (decision.get("store") or {}).get("mode") != routing)
                or row.get("explicit_rank") is not None
                or row["request_id"] != end["request_id"]
                or row["dispatch_rank"] != end["engine_index"]
                or (local and end.get("actual_external_cached_tokens") != 0)
                or end["engine_error"]
                or end["abort_requested"]
            ):
                raise SystemExit("request completed without a verified tier decision; inspect the journal")
            record_probe(args.run, status, row, case["id"])
            return
        time.sleep(0.25)
    raise SystemExit(f"no matching dispatch and finish for {case['id']} in {journal}")


if __name__ == "__main__":
    main()
