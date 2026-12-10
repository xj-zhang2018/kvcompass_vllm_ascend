"""Keep a unique cached prefix idle across metadata_ttl_s, then verify real active reuse."""

import argparse
import json
import time
import uuid

import httpx
from benchmark import correlate
from probe_cache_locality import complete
from smoke_active import wait_for
from smoke_inprocess import read_rows, read_status

from kvcompass_ascend import __version__
from kvcompass_ascend.config import Config
from kvcompass_ascend.native_build import save_progress


def assess(result, args, cfg, rows, final):
    records = result["records"]
    by_case = {
        r["case"]: [
            d
            for d in rows
            if d.get("type") == "dispatch" and r["client_request_id"] in str(d.get("request_id"))
        ]
        for r in records
    }
    active = [by_case.get(name, []) for name in ("before_idle", "after_idle")]
    samples = result["idle_samples"]
    c = result["journal_correlation"]
    checks = {
        "three_http_three_unique_dispatch_finish": len(records) == 3
        and sum(r.get("type") == "dispatch" for r in rows) == 3
        and c["dispatch_coverage"] == c["finish_coverage"] == 1
        and not c["duplicates"]
        and not c["rank_mismatches"],
        "fresh_document_first_cache_zero": records[0]["cached_tokens"] == 0,
        "actual_cache_before_and_after": all(
            not r["failed"]
            and (r.get("cached_tokens") or 0) >= args.minimum_hit
            and (r.get("engine_cached_tokens") or 0) >= args.minimum_hit
            for r in records[1:]
        ),
        "active_retained_holder_before_engine_relearning": all(
            len(ds) == 1
            and ds[0].get("routing_mode") == "active"
            and ds[0]["dispatch_rank"] == args.warm_rank
            and ds[0]["decision"]["matches"][args.warm_rank] >= args.minimum_hit
            for ds in active
        ),
        "idle_longer_than_original_ttl": result["idle_elapsed_s"] > cfg.metadata_ttl_s,
        "continuous_verified_stream": bool(samples) and all(s["all_fresh"] for s in samples),
        "no_periodic_ttl_clear": bool(samples)
        and all(s["metadata_ttl_clear"] == result["baseline_ttl_clears"] for s in samples)
        and final["discovery"]["counters"].get("metadata_ttl_clear", 0) == result["baseline_ttl_clears"],
        "same_api_and_lease_policy": final.get("pid") == result["pid"]
        and final.get("version") == __version__
        and final["discovery"].get("metadata_expiration") == "verified_stream_inactivity",
        "clean_and_drained": final.get("last_error") is None
        and final.get("pending_tracking") == final.get("reservation_count") == 0
        and final.get("native_pending_last_observed") == 0
        and not any(final.get("native_engine_inflight_last_observed", [1]))
        and not any(final.get("counters", {}).get(k, 0) for k in ("observer_errors", "journal_dropped")),
    }
    return checks


def run(args, result):
    cfg = Config.load(args.config)
    if cfg.index_backend != "exact":
        raise ValueError(
            "use exact for the lease acceptance; native false hits would confound missing entries"
        )
    if not 0 <= args.warm_rank < cfg.workers or not 0 < args.minimum_hit < args.tokens:
        raise ValueError("invalid warm rank or minimum hit")
    args.model, args.output_tokens = cfg.served_model, 1
    duration = cfg.metadata_ttl_s + 5
    result.update(records=[], idle_samples=[], configured_metadata_ttl_s=cfg.metadata_ttl_s)
    since = time.time()

    def ready():
        status = read_status(args.status)
        ranks = status.get("discovery", {}).get("ranks", [])
        return (
            status
            if (
                status.get("updated_at", 0) >= since
                and time.time() - status["updated_at"] < 5
                and status.get("mode") == "active"
                and status.get("metrics_fresh")
                and len(ranks) == cfg.workers
                and all(r.get("fresh") for r in ranks)
                and status.get("pending_tracking") == status.get("reservation_count") == 0
            )
            else None
        )

    with httpx.Client(base_url=args.url, timeout=1800, trust_env=False) as client:
        response = client.post(
            "/tokenize",
            json={
                "model": cfg.served_model,
                "prompt": uuid.uuid4().hex
                + "\nPreserve this unique cached document across an idle lease. " * args.tokens,
            },
        )
        response.raise_for_status()
        tokens = response.json()["tokens"][: args.tokens]
        if len(tokens) != args.tokens:
            raise RuntimeError("tokenizer returned too few tokens")
        warm = complete(client, args, tokens, args.warm_rank, "warm", result["records"])
        if warm["failed"] or warm["cached_tokens"] != 0:
            raise RuntimeError("need a successful unique cold warmup")
        initial = wait_for(ready, 30, "no fresh, idle active status after warmup")
        if initial.get("config_sha256") != cfg.fingerprint():
            raise RuntimeError("--config differs from the actual backend config")
        if (
            initial.get("version") != __version__
            or initial["discovery"].get("metadata_expiration") != "verified_stream_inactivity"
        ):
            raise RuntimeError("restart the API into the new lease implementation before this acceptance")
        result["pid"] = initial["pid"]
        before = complete(client, args, tokens, None, "before_idle", result["records"])
        if before["failed"] or (before["cached_tokens"] or 0) < args.minimum_hit:
            raise RuntimeError("baseline active request did not reuse the warm prefix")
        baseline = wait_for(ready, 30, "baseline did not drain")
        result["baseline_ttl_clears"] = baseline["discovery"]["counters"].get("metadata_ttl_clear", 0)
        started = time.monotonic()
        while time.monotonic() - started < duration:
            status = ready()
            if status is None or status.get("pid") != result["pid"]:
                raise RuntimeError(
                    "observation became stale or other traffic/API restart interrupted idle acceptance"
                )
            sample = {
                "elapsed_s": time.monotonic() - started,
                "all_fresh": all(r["fresh"] for r in status["discovery"]["ranks"]),
                "metadata_ttl_clear": status["discovery"]["counters"].get("metadata_ttl_clear", 0),
                "target_prefixes": status["discovery"]["ranks"][args.warm_rank]["prefixes"],
                "lease_age_s": status["discovery"]["ranks"][args.warm_rank]["metadata_lease_age_s"],
            }
            result["idle_samples"].append(sample)
            if sample["metadata_ttl_clear"] != result["baseline_ttl_clears"] or not sample["target_prefixes"]:
                raise RuntimeError("directory lost live claims during a continuously verified idle stream")
            save_progress(args.output, result)
            time.sleep(min(1, max(0, duration - (time.monotonic() - started))))
        result["idle_elapsed_s"] = time.monotonic() - started
        complete(client, args, tokens, None, "after_idle", result["records"])
    ended = time.time()
    final = wait_for(
        lambda: status if (status := ready()) and status["updated_at"] >= ended else None,
        30,
        "no final flush",
    )
    rows = read_rows(args.journal, result["pid"], since)
    result["journal_correlation"] = correlate(result["records"], args.journal, result["pid"])
    result["checks"] = assess(result, args, cfg, rows, final)
    result.update(passed=all(result["checks"].values()), status=final)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8811")
    parser.add_argument("--status", default="logs/inprocess_active.status.json")
    parser.add_argument("--journal", default="logs/inprocess_active.jsonl")
    parser.add_argument("--warm-rank", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=8193)
    parser.add_argument("--minimum-hit", type=int, default=7680)
    parser.add_argument("--output", default="results/metadata_lease_v062.json")
    args = parser.parse_args()
    if not 640 < args.tokens <= 131072:
        parser.error("tokens must be 641..131072")
    result = {"passed": False, "scope": "Idle, no other traffic, no periodic rewarm during the TTL interval"}
    try:
        run(args, result)
    except Exception as exc:
        result.update(passed=False, error=type(exc).__name__ + ": " + str(exc))
    save_progress(args.output, result)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("idle_samples", "status", "records")}, indent=2
        )
    )
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
