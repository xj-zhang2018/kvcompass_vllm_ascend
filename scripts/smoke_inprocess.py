"""Exercise R2 on 8811 and correlate shadow recommendations with native outputs."""

import argparse
import json
import time
import uuid
from pathlib import Path

import httpx


def read_status(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}


def read_rows(path, pid, since):
    rows = []
    if Path(path).is_file():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("pid") == pid and row.get("time", 0) >= since:
                rows.append(row)
    return rows


def assess(rows, status, workers, minimum_hit, since):
    dispatches = [r for r in rows if r["type"] == "dispatch"]
    finished = [r for r in rows if r["type"] == "finish"]
    by_id = {r["request_id"]: r for r in finished}
    explicit = [r for r in dispatches if r.get("explicit_rank") is not None]
    recommendations = [r for r in dispatches if r.get("decision")]
    counters = status.get("counters", {})
    timings = sorted(r["shadow_us"] for r in dispatches)
    checks = {
        "fresh_shadow_status": status.get("mode") == "shadow" and status.get("updated_at", 0) >= since,
        "exact_index": status.get("index_backend") == "exact-reference",
        "all_ranks_observed": len(status.get("discovery", {}).get("ranks", [])) == workers,
        "all_ranks_fresh": all(r.get("fresh") for r in status.get("discovery", {}).get("ranks", [])),
        "metrics_fresh": status.get("metrics_fresh") is True,
        "one_dispatch_per_http_case": len(dispatches) == workers + 12,
        "all_dispatched_finished": bool(dispatches) and all(r["request_id"] in by_id for r in dispatches),
        "unique_dispatches": len({r["request_id"] for r in dispatches}) == len(dispatches),
        "explicit_ranks_preserved": {r["explicit_rank"] for r in explicit} == set(range(workers))
        and all(
            r["dispatch_rank"] == r["explicit_rank"] and r.get("bypass") == "explicit_rank" for r in explicit
        ),
        "actual_engines_match_native_dispatch": bool(finished)
        and all(r["engine_index"] == r["dispatch_rank"] for r in finished),
        "verified_prefix_recommendation": any(
            max(r["decision"]["matches"]) >= minimum_hit and r["decision"]["reason"] == "kvcompass"
            for r in recommendations
        ),
        "actual_cached_feedback": any(
            type(r.get("actual_cached_tokens")) is int and r["actual_cached_tokens"] >= minimum_hit
            for r in finished
        ),
        "salt_bypassed": any(r.get("bypass") == "cache_salt" for r in dispatches),
        "abort_observed_and_finished": any(r.get("abort_requested") for r in finished),
        "tracking_drained": status.get("pending_tracking") == 0,
        "native_inflight_drained": status.get("native_pending_last_observed") == 0
        and not any(status.get("native_engine_inflight_last_observed", [1])),
        "no_shadow_reservations": status.get("shadow_reservations") == 0,
        "no_observer_faults_or_data_loss": status.get("last_error") is None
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
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "dispatches": len(dispatches),
        "finished": len(finished),
        "recommendations": len(recommendations),
        "recommendation_differs_from_dispatch": sum(
            r["recommended_rank"] != r["dispatch_rank"] for r in recommendations
        ),
        "shadow_us": {
            name: timings[min(len(timings) - 1, int((len(timings) - 1) * q))] if timings else None
            for name, q in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99), ("max", 1.0))
        },
        "note": (
            "Recommendations may differ from native dispatch in shadow. "
            "Timing includes eligibility/lookup/scoring; excludes journal enqueue and API rendering."
        ),
    }


def run(args, result):
    since = time.time()
    result["since"] = since
    with httpx.Client(base_url=args.url, timeout=1800, trust_env=False) as client:
        response = client.post(
            "/tokenize",
            json={
                "model": args.model,
                "prompt": uuid.uuid4().hex + "\n" + "Compare cache reuse and queue costs. " * args.tokens,
            },
        )
        response.raise_for_status()
        tokens = response.json()["tokens"][: args.tokens]
        if len(tokens) != args.tokens:
            raise RuntimeError("tokenizer returned too few tokens")
        body = {"model": args.model, "prompt": tokens, "max_tokens": 8, "temperature": 0}
        requests = []

        def complete(name, *, rank=None, **extra):
            headers = {} if rank is None else {"X-data-parallel-rank": str(rank)}
            reply = client.post("/v1/completions", json={**body, **extra}, headers=headers)
            reply.raise_for_status()
            usage = reply.json().get("usage")
            requests.append({"case": name, "rank": rank, "usage": usage})

        complete("warm", rank=args.warm_rank)
        deadline = time.monotonic() + args.wait
        while True:
            status = read_status(args.status)
            ranks = status.get("discovery", {}).get("ranks", [])
            if (
                status.get("updated_at", 0) >= since
                and status.get("metrics_fresh")
                and len(ranks) == args.workers
                and ranks[args.warm_rank].get("prefixes", 0) > 0
                and all(r.get("fresh") for r in ranks)
            ):
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    "shadow state is not ready; check plugin allowlist, source audit, config and events"
                )
            time.sleep(0.2)
        for i in range(8):
            complete(f"native_{i}")
        for rank in range(args.workers):
            complete(f"explicit_{rank}", rank=rank)
        complete("salt_bypass", cache_salt=uuid.uuid4().hex)

        # Fully consume one streaming request; close another after generated text.
        for abort in (False, True):
            generated = False
            stream_body = {**body, "stream": True, "stream_options": {"include_usage": True}}
            if abort:
                stream_body.update(max_tokens=2048, ignore_eos=True)
            with client.stream("POST", "/v1/completions", json=stream_body) as reply:
                reply.raise_for_status()
                for line in reply.iter_lines():
                    if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                        continue
                    obj = json.loads(line[5:])
                    if obj.get("error"):
                        raise RuntimeError(str(obj["error"]))
                    if any(c.get("text") for c in obj.get("choices", [])):
                        generated = True
                        if abort:
                            break
            if not generated:
                raise RuntimeError("stream produced no generated text; cancellation was not exercised")
            requests.append({"case": "stream_abort" if abort else "stream_complete", "generated_text": True})
        result["http_cases"] = requests
    deadline = time.monotonic() + args.wait
    while True:
        status = read_status(args.status)
        rows = read_rows(args.journal, status.get("pid"), since)
        result.update(assess(rows, status, args.workers, args.minimum_hit, since))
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
    parser.add_argument("--wait", type=float, default=45)
    parser.add_argument("--journal", default="logs/inprocess_shadow.jsonl")
    parser.add_argument("--status", default="logs/inprocess_shadow.status.json")
    parser.add_argument("--output", default="results/inprocess_shadow_smoke_v040.json")
    args = parser.parse_args()
    if not (
        2 <= args.workers <= 16
        and 0 <= args.warm_rank < args.workers
        and 0 < args.minimum_hit < args.tokens
        and args.wait > 0
    ):
        parser.error("invalid workers/rank/tokens/minimum-hit/wait")
    result = {"passed": False, "scope": "R2 exact shadow on the existing native 8811 API"}
    try:
        run(args, result)
    except Exception as exc:
        result.update(passed=False, error=type(exc).__name__ + ": " + str(exc))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
