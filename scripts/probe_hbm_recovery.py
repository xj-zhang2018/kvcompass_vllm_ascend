"""Functional acceptance on an idle server: clear API metadata, restore, then reuse real HBM state."""

import argparse
import json
import time
import uuid
from pathlib import Path

import httpx
from probe_cache_locality import complete
from smoke_active import correlated, wait_for
from smoke_inprocess import read_rows, read_status

from kvcompass_ascend.config import Config
from kvcompass_ascend.index import token_bytes
from kvcompass_ascend.native_build import save_progress
from kvcompass_ascend.readiness import assess


def run(args):
    cfg = Config.load(args.config)
    if not cfg.engine_state_enabled or cfg.hbm_load_mode == "active":
        raise ValueError("use the authoritative-state V5 control, not an unverified new load policy")
    if not 0 <= args.rank < cfg.workers:
        raise ValueError("rank outside actual DP topology")
    tokens = json.loads(Path(args.prompt_tokens).read_text(encoding="utf-8"))
    token_bytes(tokens)
    if len(tokens) < args.minimum_hit or args.minimum_hit <= 0:
        raise ValueError("prompt must contain enough rendered tokens")
    status = wait_for(
        lambda: (
            (s if assess(s, expected_config=cfg)["passed"] else None)
            if (s := read_status(args.status))
            else None
        ),
        args.wait,
        "strict readiness failed",
    )
    if status["pending_tracking"] or status["phase_reservations"]["count"]:
        raise ValueError("functional probe needs an idle exclusive backend epoch")
    args.model, args.output_tokens, args.output_digest = cfg.served_model, 1, True
    started = time.time()
    result = dict(passed=False, records=[], initial_status=status, checks={})
    save_progress(args.output, result)
    with httpx.Client(base_url=cfg.upstream, timeout=cfg.request_timeout_s, trust_env=False) as client:
        for case in ("warm", "before_recovery"):
            row = complete(client, args, tokens, args.rank, case, result["records"])
            save_progress(args.output, result)
            if row["failed"]:
                raise ValueError("functional request failed; no retry: " + case)
        if (result["records"][-1]["cached_tokens"] or 0) < args.minimum_hit:
            raise ValueError("backend has no reusable joint state; fix cache prerequisite first")
        settled = wait_for(
            lambda: (
                (s if s.get("pending_tracking") == 0 else None) if (s := read_status(args.status)) else None
            ),
            args.wait,
            "requests not settled",
        )
        generations = [r["recovery_generation"] for r in settled["discovery"]["ranks"]]
        counts = settled["counters"]["dispatches"]
        nonce = uuid.uuid4().hex
        control = Path(args.recovery_file)
        if control.exists():
            raise ValueError("use an absent, dedicated recovery nonce file")
        control.parent.mkdir(parents=True, exist_ok=True)
        control.write_text(nonce, encoding="utf-8")
        try:

            def restored():
                s = read_status(args.status)
                ranks = s.get("discovery", {}).get("ranks", [])
                if (
                    s.get("last_recovery_nonce") == nonce
                    and assess(s, expected_config=cfg)["passed"]
                    and len(ranks) == cfg.workers
                    and all(r["recovery_generation"] > old for r, old in zip(ranks, generations))
                ):
                    return s
                return None

            recovered = wait_for(
                restored, args.wait, "API directory did not restore from authoritative state"
            )
        finally:
            control.unlink(missing_ok=True)
        if recovered["counters"]["dispatches"] != counts:
            raise ValueError("inference occurred during recovery; cannot distinguish relearning")
        result["recovered_status"] = recovered
        complete(client, args, tokens, None, "after_recovery", result["records"])
        save_progress(args.output, result)

    def finished():
        s = read_status(args.status)
        return (
            s
            if s.get("pending_tracking") == 0 and s.get("counters", {}).get("dispatches") == counts + 1
            else None
        )

    final = wait_for(finished, args.wait, "final request did not settle")
    rows = read_rows(args.journal, status["pid"], started)
    after = result["records"][-1]
    case = dict(id=after["client_request_id"])
    dispatch, finish = correlated(rows, case), correlated(rows, case, "finish")
    cache_count_field = "actual_local_cached_tokens" if cfg.engine_state_offload else "actual_cached_tokens"
    checks = dict(
        same_api_epoch=final["pid"] == status["pid"] and final["started_at"] == status["started_at"],
        same_engine_epochs=[r["engine_epoch"] for r in status["discovery"]["ranks"]]
        == [r["engine_epoch"] for r in recovered["discovery"]["ranks"]],
        restored_without_inference=recovered["counters"]["dispatches"] == counts,
        complete_verified_views=all(
            r["coverage"] == "complete" and r["layout_verified"] for r in recovered["discovery"]["ranks"]
        ),
        three_unique_dispatch_finish=sum(r["type"] == "dispatch" for r in rows) == 3
        and sum(r["type"] == "finish" for r in rows) == 3,
        active_holder_found_before_engine_relearning=len(dispatch) == 1
        and dispatch[0].get("routing_mode") == "active"
        and dispatch[0]["dispatch_rank"] == args.rank
        and dispatch[0]["decision"]["matches"][args.rank] >= args.minimum_hit,
        real_client_and_engine_cache=len(finish) == 1
        and not after["failed"]
        and (after["cached_tokens"] or 0) >= args.minimum_hit
        and (finish[0].get(cache_count_field) or 0) >= args.minimum_hit,
        deterministic_output=len({r["output_sha256"] for r in result["records"]}) == 1,
        clean=final["last_error"] is None
        and final["reservation_count"] == 0
        and final["counters"].get("journal_dropped", 0) == 0,
    )
    result["engine_cached_token_field"] = cache_count_field
    if len(finish) == 1:
        result["engine_cached_tokens"] = finish[0].get(cache_count_field)
    return {
        **result,
        "passed": all(checks.values()),
        "checks": checks,
        "recovered_status": recovered,
        "final_status": final,
        "scope": "Functional recovery only; generated one-token probes are not AISBench performance evidence",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "status", "journal", "recovery-file", "prompt-tokens", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--minimum-hit", type=int, default=30000)
    parser.add_argument("--wait", type=float, default=60)
    args = parser.parse_args()
    if Path(args.output).exists():
        parser.error("use a new output file")
    try:
        result = run(args)
    except Exception as exc:
        prior = read_status(args.output)
        result = {**prior, "passed": False, "error": type(exc).__name__ + ": " + str(exc)}
    save_progress(args.output, result)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
