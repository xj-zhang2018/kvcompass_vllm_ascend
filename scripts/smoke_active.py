"""R3 real HTTP acceptance: affinity, busy-holder release, lifecycle and native fallback."""

import argparse
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from smoke_inprocess import read_rows, read_status


def wait_for(probe, timeout, message):
    deadline = time.monotonic() + timeout
    while True:
        value = probe()
        if value:
            return value
        if time.monotonic() >= deadline:
            raise RuntimeError(message)
        time.sleep(0.1)


def correlated(rows, case, kind="dispatch"):
    # Completion serving prefixes the supplied request_id with cmpl- and appends -0.
    return [
        r
        for r in rows
        if r["type"] == kind
        and any(case["id"] in str(r.get(field, "")) for field in ("request_id", "external_request_id"))
    ]


def assess(rows, status, cases, args, since, busy_observed):
    dispatches = [r for r in rows if r["type"] == "dispatch"]
    finished = [r for r in rows if r["type"] == "finish"]
    phases = [r for r in rows if r["type"] == "phase"]
    by_case = {c["case"]: correlated(rows, c) for c in cases}
    finish_by_case = {c["case"]: correlated(rows, c, "finish") for c in cases}
    single = all(len(v) == 1 for v in by_case.values())
    idle = by_case.get("idle", [])
    busy = by_case.get("busy_probe", [])
    disabled = by_case.get("disabled", [])
    resumed = by_case.get("resumed", [])
    cached = finish_by_case.get("idle", [])
    counters = status.get("counters", {})
    ranks = status.get("discovery", {}).get("ranks", [])
    case_map = {c["case"]: c for c in cases}
    release_policy = getattr(args, "expect_reservation_release", "first_token")
    completion = release_policy == "completion"
    checks = {
        "fresh_active_status": status.get("mode") == "active" and status.get("updated_at", 0) >= since,
        "expected_index": status.get("index_backend") == getattr(args, "expect_index", "exact-reference")
        and status.get("index", {}).get("healthy", True),
        "fresh_evidence": len(ranks) == args.workers
        and all(r.get("fresh") for r in ranks)
        and status.get("metrics_fresh") is True,
        "one_dispatch_per_http_case": single
        and len(cases) == args.workers + args.busy_requests + 8
        and len(dispatches) == len(cases),
        "all_finished_once": all(len(v) == 1 for v in finish_by_case.values())
        and len(finished) == len(cases),
        "unique_dispatches": len({r["request_id"] for r in dispatches}) == len(dispatches),
        "actual_engines_match_dispatch": bool(finished)
        and all(r["engine_index"] == r["dispatch_rank"] for r in finished),
        "active_overrides_match": bool(idle)
        and all(
            r["dispatch_rank"] == r["override_rank"] == r["recommended_rank"]
            for r in dispatches
            if r.get("routing_mode") == "active"
        ),
        "request_ranks_restored": bool(dispatches)
        and all(r.get("request_rank_restored") for r in dispatches),
        "idle_uses_real_warm_holder": len(idle) == 1
        and idle[0].get("routing_mode") == "active"
        and idle[0]["dispatch_rank"] == args.warm_rank
        and idle[0]["decision"]["matches"][args.warm_rank] >= args.minimum_hit,
        "engine_cached_feedback": len(cached) == 1
        and (cached[0].get("actual_cached_tokens") or 0) >= args.minimum_hit,
        "client_cached_feedback": case_map.get("idle", {}).get("cached_tokens", 0) >= args.minimum_hit,
        "deterministic_output_preserved": "idle" in case_map
        and "warm" in case_map
        and case_map["idle"].get("text") == case_map["warm"].get("text"),
        "busy_holder_yields_with_cache_evidence": busy_observed
        and len(busy) == 1
        and busy[0].get("routing_mode") == "active"
        and busy[0]["dispatch_rank"] != args.warm_rank
        and busy[0]["decision"]["matches"][args.warm_rank] >= args.minimum_hit,
        "prefill_transitions_retain_work" if completion else "prefill_transitions_release_work": bool(phases)
        and (
            any(r.get("retained_prefill_ms", 0) > 0 for r in phases)
            and all(
                r.get("release_policy") == "completion"
                and r["before_ms"] == r["after_ms"]
                and r["after_ms"] == r.get("retained_prefill_ms", 0) + r["decode_ms"]
                for r in phases
            )
            if completion
            else any(r["before_ms"] > r["after_ms"] > 0 for r in phases)
        )
        and all(r["phase"] == "decode" and r["prefill_ms"] == 0 for r in phases),
        "expected_reservation_release": status.get("prefill_reservation_release", "first_token")
        == release_policy,
        "explicit_ranks_preserved": single
        and all(
            by_case.get(f"explicit_{rank}", [{}])[0].get("dispatch_rank") == rank
            and by_case[f"explicit_{rank}"][0].get("bypass") == "explicit_rank"
            for rank in range(args.workers)
        ),
        "salt_bypassed": len(by_case.get("salt", [])) == 1
        and by_case["salt"][0].get("bypass") == "cache_salt",
        "abort_observed_and_finished": any(r.get("abort_requested") for r in finish_by_case.get("abort", [])),
        "manual_disable_uses_native": len(disabled) == 1
        and disabled[0].get("routing_mode") == "native"
        and disabled[0].get("override_rank") is None
        and disabled[0].get("fallback_reason") == "manual_disable",
        "manual_reenable_uses_active": len(resumed) == 1
        and resumed[0].get("routing_mode") == "active"
        and status.get("active_disabled_by_file") is False,
        "tracking_and_reservations_drained": status.get("pending_tracking") == 0
        and status.get("reservation_count") == 0
        and status.get("phase_reservations", {}).get("count") == 0
        and not any(status.get("phase_reservations", {}).get("retained_prefill_ms", []))
        and counters.get("reservation_created", 0) == counters.get("reservation_released", -1),
        "native_inflight_drained": status.get("native_pending_last_observed") == 0
        and not any(status.get("native_engine_inflight_last_observed", [1]))
        and not any(status.get("native_inflight_floor_ms", [1])),
        "no_errors_or_loss": status.get("last_error") is None
        and not any(
            counters.get(k, 0)
            for k in (
                "observer_errors",
                "actual_rank_mismatch",
                "tracking_expired",
                "tracking_overflow_or_duplicate",
                "journal_dropped",
                "send_failed",
            )
        )
        and not any(r.get("engine_error") for r in finished),
    }
    timing = sorted(r["shadow_us"] for r in dispatches)
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "dispatches": len(dispatches),
        "finished": len(finished),
        "busy_probe_dispatch": busy,
        "idle_dispatch": idle,
        "selection_us": {
            name: timing[int((len(timing) - 1) * q)] if timing else None
            for name, q in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99), ("max", 1))
        },
    }


def run(args, result):
    marker = Path(args.disable_file).resolve()
    if marker.exists():
        raise RuntimeError("disable marker already exists; operator controls active, do not overwrite it")
    since = time.time()
    result.update(since=since, http_cases=[], busy_observed=False)
    cases = result["http_cases"]

    def complete(case, tokens, *, rank=None, **extra):
        item = {"case": case, "id": uuid.uuid4().hex, "rank": rank}
        body = {
            "model": args.model,
            "prompt": tokens,
            "max_tokens": 8,
            "temperature": 0,
            "request_id": item["id"],
            **extra,
        }
        headers = {} if rank is None else {"X-data-parallel-rank": str(rank)}
        with httpx.Client(base_url=args.url, timeout=1800, trust_env=False) as client:
            response = client.post("/v1/completions", json=body, headers=headers)
            response.raise_for_status()
            value = response.json()
        if value.get("error") or not value.get("choices"):
            raise RuntimeError(str(value))
        usage = value.get("usage") or {}
        item.update(
            usage=usage,
            text=value["choices"][0].get("text"),
            cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
        )
        return item

    with httpx.Client(base_url=args.url, timeout=1800, trust_env=False) as client:

        def tokenize(length):
            response = client.post(
                "/tokenize",
                json={
                    "model": args.model,
                    "prompt": uuid.uuid4().hex + "\nCompare cache reuse and queue costs. " * length,
                },
            )
            response.raise_for_status()
            tokens = response.json()["tokens"][:length]
            if len(tokens) != length:
                raise RuntimeError("tokenizer returned too few tokens")
            return tokens

        tokens = tokenize(args.tokens)
        cold = [tokenize(args.busy_tokens) for _ in range(args.busy_requests)]
        cases.append(complete("warm", tokens, rank=args.warm_rank))
        # The plugin constructs its API-local runtime lazily on the first selector call.
        initial = wait_for(
            lambda: (
                status
                if (status := read_status(args.status)).get("mode") == "active"
                and status.get("updated_at", 0) >= since
                else None
            ),
            args.wait,
            "no fresh R3 active status after the explicit warm request",
        )
        configured = initial.get("active_options", {}).get("disable_file")
        if not configured or Path(configured).resolve() != marker:
            raise RuntimeError("--disable-file must match the backend active_options.disable_file")
        pid = initial["pid"]

        def ready():
            status = read_status(args.status)
            ranks = status.get("discovery", {}).get("ranks", [])
            return (
                status.get("pid") == pid
                and status.get("updated_at", 0) >= since
                and (
                    status.get("metrics_fresh")
                    and len(ranks) == args.workers
                    and all(r.get("fresh") for r in ranks)
                    and ranks[args.warm_rank].get("prefixes", 0) > 0
                )
            )

        wait_for(ready, args.wait, "active discovery/metrics not ready")
        cases.append(complete("idle", tokens))
        # Actual HTTP prefill work on the holder; do not inject synthetic reservations or holders.
        with ThreadPoolExecutor(max_workers=args.busy_requests) as pool:
            jobs = [
                pool.submit(complete, f"busy_{i}", t, rank=args.warm_rank, max_tokens=64, ignore_eos=True)
                for i, t in enumerate(cold)
            ]

            def busy_ready():
                status = read_status(args.status)
                phase = status.get("phase_reservations", {})
                costs = phase.get("cost_ms", [])
                counts = phase.get("prefill_counts", [])
                if (
                    len(costs) == args.workers
                    and counts[args.warm_rank] > 0
                    and costs[args.warm_rank] > (args.tokens * args.beta_hint * 1.5)
                ):
                    result["busy_status"] = status
                    return True
                if all(job.done() for job in jobs):
                    raise RuntimeError(
                        "busy prefill window missed; preserve report, increase --busy-tokens/requests"
                    )
                return False

            result["busy_observed"] = bool(
                wait_for(busy_ready, args.wait, "no live busy-holder prefill observed")
            )
            cases.append(complete("busy_probe", tokens))
            cases.extend(job.result() for job in jobs)
        for rank in range(args.workers):
            cases.append(complete(f"explicit_{rank}", tokens, rank=rank))
        cases.append(complete("salt", tokens, cache_salt=uuid.uuid4().hex))
        for abort in (False, True):
            item = {"case": "abort" if abort else "stream", "id": uuid.uuid4().hex}
            generated = False
            body = {
                "model": args.model,
                "prompt": tokens,
                "request_id": item["id"],
                "temperature": 0,
                "max_tokens": 2048 if abort else 8,
                "stream": True,
                "ignore_eos": abort,
                "stream_options": {"include_usage": True},
            }
            with client.stream("POST", "/v1/completions", json=body) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                        continue
                    value = json.loads(line[5:])
                    if value.get("error"):
                        raise RuntimeError(str(value["error"]))
                    if any(c.get("text") for c in value.get("choices", [])):
                        generated = True
                        if abort:
                            break
            if not generated:
                raise RuntimeError("no generated text; stream/abort not exercised")
            cases.append({**item, "generated_text": True})
        owner = uuid.uuid4().hex
        # Exclusive creation and ownership check avoid removing an operator's marker.
        with marker.open("x", encoding="utf-8") as stream:
            stream.write(owner)
        try:
            wait_for(
                lambda: read_status(args.status).get("active_disabled_by_file") is True,
                args.wait,
                "manual active disable was not observed",
            )
            cases.append(complete("disabled", tokens))
        finally:
            if marker.is_file() and marker.read_text(encoding="utf-8") == owner:
                marker.unlink()
        wait_for(
            lambda: read_status(args.status).get("active_disabled_by_file") is False,
            args.wait,
            "manual active reenable was not observed",
        )
        cases.append(complete("resumed", tokens))
    deadline = time.monotonic() + args.wait
    while True:
        status = read_status(args.status)
        rows = read_rows(args.journal, pid, since)
        result.update(assess(rows, status, cases, args, since, result["busy_observed"]))
        result["status"] = status
        if result["passed"] or time.monotonic() >= deadline:
            return
        time.sleep(0.2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8811")
    parser.add_argument("--model", default="qwen3.8")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--warm-rank", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=8193)
    parser.add_argument("--minimum-hit", type=int, default=640)
    parser.add_argument("--busy-tokens", type=int, default=32769)
    parser.add_argument("--busy-requests", type=int, default=4)
    parser.add_argument(
        "--beta-hint",
        type=float,
        default=0.07,
        help="Only detects a busy test window, never enters router scoring",
    )
    parser.add_argument("--wait", type=float, default=60)
    parser.add_argument(
        "--expect-index",
        choices=("exact-reference", "native-ludo", "native-ludo+membership"),
        default="exact-reference",
    )
    parser.add_argument(
        "--expect-reservation-release", choices=("first_token", "completion"), default="first_token"
    )
    parser.add_argument("--journal", default="logs/inprocess_active.jsonl")
    parser.add_argument("--status", default="logs/inprocess_active.status.json")
    parser.add_argument("--disable-file", default="logs/active.disable")
    parser.add_argument("--output", default="results/inprocess_active_smoke_v050.json")
    args = parser.parse_args()
    if not (
        2 <= args.workers <= 16
        and 0 <= args.warm_rank < args.workers
        and 0 < args.minimum_hit < args.tokens <= 131073
        and args.tokens < args.busy_tokens <= 131073
        and 1 <= args.busy_requests <= 8
        and args.wait > 0
        and 0 < args.beta_hint < 10
    ):
        parser.error("invalid workers/rank/token bounds/busy-requests/beta-hint/wait")
    result = {
        "passed": False,
        "scope": "R3 exact active real HTTP functional acceptance, not a performance benchmark",
    }
    try:
        run(args, result)
    except Exception as exc:
        result.update(
            passed=False, error=type(exc).__name__ + ": " + str(exc), status=read_status(args.status)
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
