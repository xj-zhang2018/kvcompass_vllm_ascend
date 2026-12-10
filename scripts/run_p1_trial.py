"""Run one clean A3 diagnostic after an operator-managed full backend restart."""

import argparse
import asyncio
import contextlib
import hashlib
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import benchmark
import httpx
from p1_diagnostics import backend_identity, diagnose, load_json, reference_trial, require, warm_layout
from smoke_active import wait_for
from smoke_inprocess import read_status
from warm_workload import unique_prefixes, warm

from kvcompass_ascend import __version__
from kvcompass_ascend.config import Config
from kvcompass_ascend.native_build import save_progress


def execute(args, output, result):
    cfg = Config.load(args.config)
    require(
        cfg.index_backend == "exact" and cfg.policy == "kvcompass" and cfg.affinity_enabled,
        "P1 requires calibrated exact kvcompass affinity",
    )
    require(not cfg.cpu_enabled and not cfg.migration_enabled, "P1 uses the accepted HBM-only path")
    payload = Path(args.workload).read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    rows = [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]
    prefixes = unique_prefixes(rows, args.prefix_tokens)
    require(all(row.get("model") == cfg.served_model for row in rows), "workload model differs from config")
    conditions, reference, old_summary, old_warm = reference_trial(
        args.reference_manifest, digest, args.seed, args.rate
    )
    old_audit = load_json(args.reference_audit) if args.reference_audit else None
    if old_audit is not None:
        require(
            old_audit.get("pids") == [old_summary["router_status_after"]["pid"]],
            "reference visibility audit uses another API PID",
        )
        audited = old_audit.get("backend_visibility", {}).get("eligible_decisions")
        require(
            type(audited) is int
            and audited > 0
            and audited == old_summary.get("inprocess_routing_modes", {}).get("active"),
            "reference audit request population differs from reference trial",
        )
    require(
        conditions.get("dp") == cfg.workers == 4 and conditions.get("tp") == 2,
        "expected the recorded DP4 x TP2 deployment",
    )
    require(len(rows) == old_summary["requests"] and prefixes, "trace request count differs from reference")
    require(
        cfg.fingerprint() == old_summary["router_status_after"].get("config_sha256"),
        "P1 config differs from old A3",
    )
    require(cfg.upstream.rstrip("/") == old_summary["url"].rstrip("/"), "use the same inference endpoint")
    expected_layout = [(i, i % cfg.workers, len(prefix)) for i, prefix in enumerate(prefixes)]
    require(warm_layout(old_warm) == expected_layout, "reference warmup ordering/placement differs")
    require(
        not args.backend_epoch or args.backend_epoch != reference["backend_epoch"],
        "restart epoch reused from reference",
    )
    if Path(args.status).exists():
        initial = read_status(args.status)
        require(
            initial.get("counters", {}).get("dispatches", 0) == 0 and not initial.get("closed"),
            "API has prior requests; fully restart and use new status/journal paths; do not run smoke first",
        )
    if Path(args.journal).exists():
        require(
            not any(
                json.loads(line).get("type") == "dispatch"
                for line in Path(args.journal).read_text().splitlines()
                if line.strip()
            ),
            "journal contains prior requests; use a fresh backend and new journal path",
        )

    manifest = {
        "tool_version": __version__,
        "started_at_unix": time.time(),
        "operator_backend_epoch": args.backend_epoch,
        "reference_backend_epoch": reference["backend_epoch"],
        "workload_path": str(Path(args.workload).resolve()),
        "workload_sha256": digest,
        "seed": args.seed,
        "rate": args.rate,
        "reference_manifest": str(Path(args.reference_manifest).resolve()),
        "reference_conditions": conditions,
        "config_sha256": cfg.fingerprint(),
        "status_path": str(Path(args.status).resolve()),
        "journal_path": str(Path(args.journal).resolve()),
        "scope": "Diagnostic only; no process stop/start or cache reset is performed by this tool",
    }
    for name, data in (
        ("manifest.json", manifest),
        ("reference.summary.json", old_summary),
        ("reference.warmup.json", old_warm),
        ("config.json", cfg.to_dict()),
    ):
        save_progress(output / name, data)
    if old_audit is not None:
        save_progress(output / "reference.audit.json", old_audit)
    result.update(stage="warmup", workload_sha256=digest, reference_backend_epoch=reference["backend_epoch"])
    save_progress(output / "run.json", result)
    print("P1: directed cold warmup; the backend must have received no prior requests", flush=True)
    warmup = {
        "passed": False,
        "families": [],
        "require_cold": True,
        "workload_sha256": digest,
        "prefix_order": "first_occurrence_in_workload",
    }
    try:
        with httpx.Client(base_url=cfg.upstream, timeout=cfg.request_timeout_s, trust_env=False) as client:
            warm(cfg, prefixes, client, warmup, require_cold=True)
    finally:
        save_progress(output / "warmup.json", warmup)
    del rows, payload, prefixes
    warmed_at = time.time()

    def ready():
        status = read_status(args.status)
        ranks = status.get("discovery", {}).get("ranks", [])
        return (
            status
            if (
                status.get("updated_at", 0) >= warmed_at
                and status.get("metrics_fresh")
                and len(ranks) == cfg.workers
                and all(r.get("fresh") for r in ranks)
                and status.get("pending_tracking") == status.get("reservation_count") == 0
            )
            else None
        )

    status = wait_for(ready, 30, "warmup state did not flush; check the actual backend status path")
    require(
        (status.get("mode"), status.get("index_backend"), status.get("policy"))
        == ("active", "exact-reference", "kvcompass"),
        "backend must be exact active kvcompass",
    )
    require(status.get("config_sha256") == cfg.fingerprint(), "actual backend config differs")
    require(
        not status.get("active_disabled_by_file")
        and status.get("last_error") is None
        and status.get("index", {}).get("healthy", True)
        and not any(status.get("counters", {}).get(k, 0) for k in ("observer_errors", "journal_dropped")),
        "active is disabled, unhealthy or has observer loss; do not begin the trial",
    )
    require(
        status["discovery"].get("metadata_expiration") == "verified_stream_inactivity",
        "backend has not loaded the lease fix",
    )
    require(
        status["counters"].get("dispatches") == status["counters"].get("finished") == len(warmup["families"]),
        "backend was not pristine before warmup or other traffic was present",
    )
    identity = None
    try:
        identity = backend_identity(status["pid"])
    except (OSError, ValueError, IndexError, AttributeError, StopIteration):
        require(args.backend_epoch, "cannot read API /proc identity; supply the actual --backend-epoch")
    epoch = args.backend_epoch or identity["epoch"]
    require(
        epoch.split(":", 1)[0] == str(status["pid"]),
        "backend epoch must use the API PID, not nohup wrapper PID",
    )
    require(epoch != reference["backend_epoch"], "backend epoch reused from reference")
    manifest.update(backend_epoch=epoch, observed_api_identity=identity)
    save_progress(output / "manifest.json", manifest)
    save_progress(output / "warmup.status.json", status)
    result.update(stage="benchmark", api_pid=status["pid"], backend_version=status["version"])
    save_progress(output / "run.json", result)
    print(
        "P1: replaying the unchanged trace/seed/rate; no smoke or extra requests during this trial",
        flush=True,
    )
    slo = old_summary["slo"]
    options = SimpleNamespace(
        url=cfg.upstream,
        workload=args.workload,
        rate=args.rate,
        seed=args.seed,
        concurrency=args.concurrency,
        timeout=cfg.request_timeout_s,
        label="A3:P1:" + output.name,
        expect_mode="active",
        expect_policy="kvcompass",
        expect_index="exact-reference",
        status_file=args.status,
        journal=args.journal,
        slo_ttft_ms=slo["ttft_ms"],
        slo_e2e_ms=slo["e2e_ms"],
        output=str(output / "benchmark.jsonl"),
    )
    with (
        (output / "benchmark.stdout.log").open("w", encoding="utf-8") as log,
        contextlib.redirect_stdout(log),
    ):
        asyncio.run(benchmark.run(options))
    require(
        hashlib.sha256(Path(args.workload).read_bytes()).hexdigest() == digest,
        "workload changed during trial",
    )
    current = load_json(output / "benchmark.summary.json")
    records = [
        json.loads(line) for line in (output / "benchmark.jsonl").read_text().splitlines() if line.strip()
    ]
    journal = [
        json.loads(line)
        for line in Path(args.journal).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    diagnosis = diagnose(old_summary, old_warm, current, warmup, records, journal, epoch)
    diagnosis["reference_backend_visibility"] = old_audit.get("backend_visibility") if old_audit else None
    save_progress(output / "diagnosis.json", diagnosis)
    save_progress(output / "router_profile.json", diagnosis["profile"])
    result.update(
        stage="complete",
        passed=diagnosis["passed"],
        checks=diagnosis["checks"],
        historical_A3_changes=diagnosis["historical_A3_changes"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--workload", default="results/hot_8k_seed101.jsonl")
    parser.add_argument("--reference-manifest", default="results/r4_trials.json")
    parser.add_argument(
        "--reference-audit", help="Optional old A3_visibility_audit_v062.json for the same trial"
    )
    parser.add_argument(
        "--backend-epoch", help="Actual API PID:process_start_time; otherwise read Linux /proc"
    )
    parser.add_argument("--status", required=True)
    parser.add_argument("--journal", required=True)
    parser.add_argument(
        "--trial-dir", required=True, help="New directory; existing trials are never overwritten"
    )
    parser.add_argument("--prefix-tokens", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--rate", type=float, default=2)
    parser.add_argument("--concurrency", type=int, default=256)
    args = parser.parse_args()
    if not math.isfinite(args.rate) or args.rate <= 0 or args.prefix_tokens <= 0 or args.concurrency <= 0:
        parser.error("rate, prefix length and concurrency must be positive")
    output = Path(args.trial_dir)
    output.mkdir(parents=True, exist_ok=False)
    result = {"passed": False, "stage": "preflight", "tool_version": __version__}
    try:
        execute(args, output, result)
    except Exception as exc:
        result.update(passed=False, error=type(exc).__name__ + ": " + str(exc))
    save_progress(output / "run.json", result)
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
