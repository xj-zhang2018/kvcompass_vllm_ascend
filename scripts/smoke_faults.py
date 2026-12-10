"""Cut real observation TCP connections, confirm native fallback, then recover."""

import argparse
import json
import time
import uuid
from pathlib import Path

import httpx
from smoke_active import correlated, wait_for
from smoke_inprocess import read_rows, read_status

from kvcompass_ascend.native_build import save_progress


def run(args, result):
    control = Path(args.control)
    owner, since = uuid.uuid4().hex, time.time()
    result.update(since=since, cases=[], stages={})
    if control.exists():
        raise RuntimeError("fault control already exists; do not overwrite another experiment")
    relay = read_status(args.relay_status)
    if relay.get("kind") != "observability_tcp_relay" or time.time() - relay.get("updated_at", 0) > 2:
        raise RuntimeError("start fault_relay.py before restarting the backend with its derived config")
    if Path(relay["control_file"]).resolve() != control.resolve():
        raise RuntimeError("--control differs from relay control_file")
    with control.open("x", encoding="utf-8") as stream:
        json.dump({"owner": owner, "expires_at": 0, "events": False, "metrics": False}, stream)

    def inject(group=None):
        if read_status(control).get("owner") != owner:
            raise RuntimeError("fault control ownership changed")
        save_progress(
            control,
            {
                "owner": owner,
                "expires_at": time.time() + args.wait + 10,
                "events": group == "events",
                "metrics": group == "metrics",
            },
        )
        wait_for(
            lambda: (
                read_status(args.relay_status).get("blocked")
                == {"events": group == "events", "metrics": group == "metrics"}
            ),
            args.wait,
            "relay did not apply control",
        )

    def status_ready():
        status = read_status(args.status)
        ranks = status.get("discovery", {}).get("ranks", [])
        return (
            status
            if (
                status.get("mode") == "active"
                and status.get("updated_at", 0) >= since
                and status.get("metrics_fresh")
                and len(ranks) == args.workers
                and all(r.get("fresh") for r in ranks)
            )
            else None
        )

    try:
        with httpx.Client(base_url=args.url, timeout=1800, trust_env=False) as client:
            response = client.post(
                "/tokenize",
                json={
                    "model": args.model,
                    "prompt": uuid.uuid4().hex + "\nFault recovery with real prefix caching. " * args.tokens,
                },
            )
            response.raise_for_status()
            tokens = response.json()["tokens"][: args.tokens]
            if len(tokens) != args.tokens:
                raise RuntimeError("tokenizer returned too few tokens")

            def complete(name, rank=None):
                case = {"case": name, "id": uuid.uuid4().hex}
                response = client.post(
                    "/v1/completions",
                    headers={} if rank is None else {"X-data-parallel-rank": str(rank)},
                    json={
                        "model": args.model,
                        "prompt": tokens,
                        "max_tokens": 8,
                        "temperature": 0,
                        "request_id": case["id"],
                    },
                )
                response.raise_for_status()
                case["response"] = response.json()
                if not case["response"].get("choices") or case["response"].get("error"):
                    raise RuntimeError("inference failed during observability fault")
                result["cases"].append(case)
                return case

            complete("warm", args.warm_rank)
            baseline = wait_for(status_ready, args.wait, "no fresh active state")
            pid = baseline["pid"]
            routes = relay["routes"]
            endpoints = baseline.get("event_endpoints", {})
            if not (
                baseline.get("metrics_upstream")
                == f"http://127.0.0.1:{next(r['listen'] for r in routes if r['group'] == 'metrics')}"
                and {r["listen"] for r in routes if r["group"] == "events"}
                == set(
                    range(
                        endpoints.get("event_base_port", 0),
                        endpoints.get("event_base_port", 0) + args.workers,
                    )
                )
                | set(
                    range(
                        endpoints.get("replay_base_port", 0),
                        endpoints.get("replay_base_port", 0) + args.workers,
                    )
                )
            ):
                raise RuntimeError("backend is not using this relay's metrics and event ports")
            result["pid"] = pid
            complete("baseline")
            for group in ("events", "metrics"):
                inject(group)

                def unavailable():
                    status = read_status(args.status)
                    ranks = status.get("discovery", {}).get("ranks", [])
                    lost = (
                        (len(ranks) == args.workers and all(not r.get("fresh") for r in ranks))
                        if (group == "events")
                        else status.get("metrics_fresh") is False
                    )
                    return status if lost and status.get("pid") == pid else None

                result["stages"][group + "_down"] = wait_for(
                    unavailable, args.wait, group + " did not go stale"
                )
                complete(group + "_down")
                inject()
                wait_for(status_ready, args.wait, "observation recovery did not become fresh")
                if group == "events":
                    # Reuse publishes real hybrid evidence after invalidation/replay.
                    complete("rewarm", args.warm_rank)
                    time.sleep(1.2)
                complete(group + "_recovered")
                result["stages"][group + "_recovered"] = wait_for(
                    status_ready, args.wait, "not fresh after recovery"
                )

        def assess():
            status = read_status(args.status)
            rows = read_rows(args.journal, pid, since)
            dispatches = {c["case"]: correlated(rows, c) for c in result["cases"]}
            finishes = [r for r in rows if r["type"] == "finish"]
            checks = {
                "seven_unique_dispatch_and_finish": len(result["cases"]) == len(finishes) == 7
                and all(len(v) == 1 for v in dispatches.values())
                and len({r["request_id"] for v in dispatches.values() for r in v}) == 7,
                "actual_engine_matches": bool(finishes)
                and all(r["engine_index"] == r["dispatch_rank"] for r in finishes),
                "observability_recovered": bool(status_ready()) and status.get("pid") == pid,
                "all_counters_drained": status.get("pending_tracking") == status.get("reservation_count") == 0
                and status.get("native_pending_last_observed") == 0
                and not any(status.get("native_engine_inflight_last_observed", [1])),
                "no_observer_errors_or_loss": status.get("last_error") is None
                and not any(
                    status.get("counters", {}).get(k, 0)
                    for k in (
                        "observer_errors",
                        "actual_rank_mismatch",
                        "journal_dropped",
                        "tracking_expired",
                        "tracking_overflow_or_duplicate",
                        "send_failed",
                    )
                ),
            }
            for group in ("events", "metrics"):
                lost = dispatches.get(group + "_down", [])
                recovered = dispatches.get(group + "_recovered", [])
                checks[group + "_native_fallback"] = (
                    len(lost) == 1
                    and lost[0].get("routing_mode") == "native"
                    and (lost[0].get("fallback_reason") == "stale_" + group)
                    and lost[0].get("override_rank") is None
                )
                checks[group + "_active_recovery"] = (
                    len(recovered) == 1 and recovered[0].get("routing_mode") == "active"
                )
            result.update(checks=checks, passed=all(checks.values()), status=status, dispatches=dispatches)
            return result["passed"]

        wait_for(assess, args.wait, "fault acceptance checks failed; inspect checks and dispatch records")
    finally:
        if read_status(control).get("owner") == owner:
            control.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8811")
    parser.add_argument("--model", default="qwen3.8")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--warm-rank", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=8193)
    parser.add_argument("--wait", type=float, default=45)
    parser.add_argument("--control", default="logs/fault_control.json")
    parser.add_argument("--relay-status", default="logs/fault_relay.status.json")
    parser.add_argument("--status", default="logs/inprocess_active.status.json")
    parser.add_argument("--journal", default="logs/inprocess_active.jsonl")
    parser.add_argument("--output", default="results/inprocess_faults_v060.json")
    args = parser.parse_args()
    if not (
        2 <= args.workers <= 16
        and 0 <= args.warm_rank < args.workers
        and 0 < args.wait <= 90
        and 640 < args.tokens <= 32769
    ):
        parser.error("invalid workers/rank/wait/tokens")
    result = {"passed": False, "scope": "Real observation TCP cuts; inference stays directly on 8811"}
    try:
        run(args, result)
    except Exception as exc:
        result.update(passed=False, error=type(exc).__name__ + ": " + str(exc))
    save_progress(args.output, result)
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
