"""Summarize one store service epoch using the API journal, excluding rank-pinned probes."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from analyze_router_log import distribution

from kvcompass_ascend.phase_trace import Timeline


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def selected(values, rank):
    return values[rank] if isinstance(values, (list, tuple)) and rank < len(values) else None


def is_count(value):
    return type(value) is int and value >= 0


def summarize(values):
    result = distribution(values)
    if values:
        result["mean"] = math.fsum(values) / len(values)
    return result


def join_requests(rows, output_tokens, issues):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row.get("type") not in ("dispatch", "first_token", "finish"):
            continue
        if not row.get("request_id"):
            issues["missing_request_id"] += 1
            continue
        grouped[row["request_id"]][row["type"]].append(row)
    for events in grouped.values():
        if len(events["dispatch"]) != 1:
            issues["missing_or_duplicate_dispatch"] += 1
            continue
        dispatch = events["dispatch"][0]
        if dispatch.get("explicit_rank") is not None:
            continue
        if output_tokens is not None and dispatch.get("requested_output_tokens") != output_tokens:
            continue
        if len(events["first_token"]) != 1 or len(events["finish"]) != 1:
            issues["missing_or_duplicate_first_or_finish"] += 1
            continue
        first, finish = events["first_token"][0], events["finish"][0]
        rank = dispatch.get("dispatch_rank")
        if not is_count(rank) or first.get("engine_index") != rank or finish.get("engine_index") != rank:
            issues["rank_mismatch"] += 1
            continue
        failed = finish.get("abort_requested") or finish.get("engine_error")
        if failed or finish.get("first_token_seen") is False:
            issues["unsuccessful_request"] += 1
            continue
        clocks = [event.get("monotonic_ns") for event in (dispatch, first, finish)]
        if not all(map(is_count, clocks)) or clocks != sorted(clocks):
            issues["invalid_clocks"] += 1
            continue
        yield dispatch, first, finish


def prediction_summary(pairs):
    errors = [predicted - actual for predicted, actual in pairs]
    hits = sum(actual > 0 for _, actual in pairs)
    missed = sum(predicted == 0 and actual > 0 for predicted, actual in pairs)
    return {
        "samples": len(pairs),
        "predicted_tokens": sum(predicted for predicted, _ in pairs),
        "actual_tokens": sum(actual for _, actual in pairs),
        "mean_predicted_minus_actual_tokens": ratio(sum(errors), len(errors)),
        "mean_absolute_error_tokens": ratio(sum(map(abs, errors)), len(errors)),
        "actual_hit_requests": hits,
        "false_negative_requests": missed,
        "false_negative_rate": ratio(missed, hits),
    }


def store_summary(requests):
    coverage = dict.fromkeys(
        (
            "tier_predictions",
            "cross_rank_opportunities",
            "cross_rank_selected",
            "cross_rank_selected_with_external_hit",
            "progress_any",
            "progress_selected",
            "progress_matched",
            "decode_pressure_any",
            "decode_pressure_selected",
            "comparable_reload_prices",
            "adjusted_reload_prices",
            "adjusted_with_external_hit",
        ),
        0,
    )
    local_pairs, external_pairs = [], []
    estimates, actuals = [], []
    for dispatch, _, finish in requests:
        rank = dispatch["dispatch_rank"]
        decision = dispatch.get("decision") or {}
        store = decision.get("store") or {}
        local = finish.get("actual_local_cached_tokens")
        external = finish.get("actual_external_cached_tokens")
        if is_count(local) and is_count(external) and is_count(dispatch.get("prompt_tokens")):
            actuals.append((local, external, dispatch["prompt_tokens"]))
        tiers = selected(decision.get("tier_tokens"), rank)
        if isinstance(tiers, (tuple, list)) and len(tiers) == 3 and all(map(is_count, tiers)):
            coverage["tier_predictions"] += 1
            if is_count(local):
                local_pairs.append((tiers[0], local))
            if is_count(external):
                external_pairs.append((tiers[1] + tiers[2], external))

        sources = store.get("external_sources") or []
        shared = {r for r, source in enumerate(sources) if is_count(source) and source != r}
        coverage["cross_rank_opportunities"] += bool(shared)
        coverage["cross_rank_selected"] += rank in shared
        external_hit = is_count(external) and external > 0
        coverage["cross_rank_selected_with_external_hit"] += rank in shared and external_hit
        progress = store.get("progress_ranks") or []
        coverage["progress_any"] += any(progress)
        coverage["progress_selected"] += selected(progress, rank) is True
        coverage["progress_matched"] += any(store.get("matched_progress", []))
        decode = store.get("decode_ms") or []
        coverage["decode_pressure_any"] += any(value > 0 for value in decode)
        coverage["decode_pressure_selected"] += (selected(decode, rank) or 0) > 0
        static = selected(store.get("static_reload_ms"), rank)
        priced = selected(decision.get("reload_ms"), rank)
        if static is not None and static > 0 and priced is not None:
            estimates.append(priced / static)
            coverage["comparable_reload_prices"] += 1
            if not math.isclose(static, priced):
                coverage["adjusted_reload_prices"] += 1
                coverage["adjusted_with_external_hit"] += external_hit
    prompt_tokens = sum(prompt for _, _, prompt in actuals)
    return {
        "coverage": coverage,
        "selected_reload_estimate_over_static": summarize(estimates),
        "prediction": {
            "local": prediction_summary(local_pairs),
            "external": prediction_summary(external_pairs),
        },
        "actual": {
            "requests": len(actuals),
            "prompt_tokens": prompt_tokens,
            "local_hit_fraction": ratio(sum(local for local, _, _ in actuals), prompt_tokens),
            "external_hit_fraction": ratio(sum(external for _, external, _ in actuals), prompt_tokens),
        },
    }


def assess(rows, status=None, output_tokens=None, expected_requests=None):
    starts = [row for row in rows if row.get("type") == "start"]
    if len(starts) != 1 or len({row.get("pid") for row in rows}) != 1:
        raise ValueError("select a single API epoch with one start event")
    start = starts[0]
    status = status or {}
    if any(status.get(key, start.get(key)) != start.get(key) for key in ("pid", "config_sha256")):
        raise ValueError("status and journal belong to different API epochs or configurations")
    issues = Counter()
    dropped = status.get("counters", {}).get("journal_dropped", 0)
    if dropped:
        issues["journal_dropped"] = dropped
    requests = list(join_requests(rows, output_tokens, issues))
    if expected_requests is not None and len(requests) != expected_requests:
        issues["unexpected_request_count"] += 1
    intervals = defaultdict(list)
    modes, fallbacks, invalidations = Counter(), Counter(), Counter()
    compared = changed = 0
    for row in rows:
        if row.get("type") == "discovery_invalidation":
            invalidations[row["reason"]] += 1
    for dispatch, first, finish in requests:
        rank = dispatch["dispatch_rank"]
        begin, split, end = (r["monotonic_ns"] for r in (dispatch, first, finish))
        intervals[rank].extend(((begin, split, 0), (split, end, 1)))
        modes[dispatch.get("routing_mode", "unknown")] += 1
        if dispatch.get("fallback_reason"):
            fallbacks[dispatch["fallback_reason"]] += 1
        snapshot = dispatch.get("load_snapshot") or {}
        for r in range(len(snapshot.get("native_inflight", []))):
            intervals.setdefault(r, [])
        native = (snapshot.get("native_lb") or {}).get("rank")
        if is_count(native) and not dispatch.get("bypass"):
            compared += 1
            changed += dispatch.get("routing_mode") == "active" and rank != native

    per_rank = {}
    if requests:
        start_ns = min(d["monotonic_ns"] for d, _, _ in requests)
        end_ns = max(f["monotonic_ns"] for _, _, f in requests)
        for rank, spans in sorted(intervals.items()):
            per_rank[str(rank)] = {
                "requests": len(spans) // 2,
                **Timeline(spans, start_ns, end_ns).summary(),
            }
    return {
        "pid": start.get("pid"),
        "config_sha256": start.get("config_sha256"),
        "store_routing": start.get("store_routing", "legacy"),
        "requested_output_tokens_filter": output_tokens,
        "expected_requests": expected_requests,
        "completed_requests": len(requests),
        "integrity": {"passed": bool(requests) and not issues, "issues": dict(issues)},
        "routing": {
            "modes": dict(modes),
            "fallback_reasons": dict(fallbacks),
            "native_preview_comparisons": compared,
            "active_changed_native_rank": changed,
            "changed_fraction_of_comparable": ratio(changed, compared),
        },
        "epoch_invalidations": dict(invalidations),
        "store_load": status.get("store_load"),
        "selection_us": summarize([d["shadow_us"] for d, _, _ in requests if d.get("shadow_us") is not None]),
        "dispatch_to_first_token_ms": summarize(
            [(first["monotonic_ns"] - d["monotonic_ns"]) / 1e6 for d, first, _ in requests]
        ),
        "per_rank": per_rank,
        **store_summary(requests),
        "scope": (
            "Unpinned successful requests with complete API-side timing. Rank loads use API phase intervals. "
            "Native comparisons use the same dispatch's preview. External hits combine DRAM and SSD. "
            "Reload prices are estimates. Invalidations and journal drops cover the full API epoch."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output-tokens", type=int, help="filter by the requested max_tokens")
    parser.add_argument("--expected-requests", type=int, help="required completed count after filtering")
    args = parser.parse_args()
    with (args.run / "journal.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    path = args.run / "status.json"
    status = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    report = assess(rows, status, args.output_tokens, args.expected_requests)
    print(json.dumps(report, indent=2, allow_nan=False))
    if not report["integrity"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
