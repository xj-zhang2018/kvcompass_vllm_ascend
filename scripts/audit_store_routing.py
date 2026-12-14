"""Summarize one store service epoch, excluding pinned requests and verified service checks."""

import argparse
import json
import math
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from analyze_router_log import distribution

from kvcompass_ascend.phase_trace import Timeline
from kvcompass_ascend.store_media import BUSINESS, LOCAL, SHM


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


def verified_probe_ids(rows, start, probes):
    """Only exact journal matches to successful checks in this API epoch can be excluded."""
    if not probes:
        return set()
    dispatches = {row.get("request_id"): row for row in rows if row.get("type") == "dispatch"}
    ids = set()
    for probe in probes:
        rid = probe.get("request_id")
        dispatch = dispatches.get(rid)
        client_id = probe.get("client_request_id")
        if (
            not dispatch
            or not rid
            or rid in ids
            or not client_id
            or not any(client_id in str(dispatch.get(k, "")) for k in ("request_id", "external_request_id"))
            or dispatch.get("explicit_rank") is not None
            or probe.get("pid") != start["pid"]
            or probe.get("config_sha256") != start["config_sha256"]
            or probe.get("dispatch_ns") != dispatch["monotonic_ns"]
        ):
            raise ValueError("duplicate or unmatched service probe in this API epoch")
        ids.add(rid)
    return ids


def join_requests(rows, output_tokens, issues, probe_ids):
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
        probe = dispatch["request_id"] in probe_ids
        if (
            not probe
            and output_tokens is not None
            and dispatch.get("requested_output_tokens") != output_tokens
        ):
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
        # A missing, duplicated, or failed check must still fail integrity.
        if not probe:
            yield dispatch, first, finish


def aisbench_evidence(text, zone_name="UTC"):
    """Require one complete AISBench run with timestamped warmup and business phases."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    zone = timezone.utc if zone_name == "UTC" else ZoneInfo(zone_name)

    def one(pattern):
        matches = list(re.finditer(pattern, text, re.MULTILINE))
        if len(matches) != 1:
            raise ValueError("expected one AISBench run with warmup, inference and request counts")
        return matches[0]

    def event(message):
        match = one(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3})\] \[ais_bench\] \[INFO\] " + message)
        stamp = datetime.strptime(match[1], "%Y-%m-%d %H:%M:%S,%f").replace(tzinfo=zone)
        return stamp.timestamp(), tuple(map(int, match.groups()[1:]))

    def count(name):
        return int(one(rf"^[│|]\s*{name} Requests\s*[│|]\s*total\s*[│|]\s*(\d+)\s*[│|]")[1])

    begin, _ = event("Start warmup")
    end, (total, success, failed) = event(
        r"Warmup finished Total Count: (\d+) Success Count: (\d+) Failed Count: (\d+)"
    )
    start, _ = event("Traffic request rate:")
    finish, _ = event(r"Inference tasks completed\.")
    measured = count("Total")
    if not (begin < end < start < finish and total == success > 0 and failed == 0):
        raise ValueError("AISBench warmup failed or phase boundaries are ambiguous")
    if measured <= 0 or measured != count("Success") or count("Failed"):
        raise ValueError("AISBench reported failed or missing business requests")
    return {
        "timezone": zone_name,
        "warmup_start": begin,
        "warmup_end": end,
        "warmup_count": total,
        "business_start": start,
        "business_end": finish,
        "business_count": measured,
    }


def exclude_aisbench_warmup(requests, evidence, issues):
    """Fail closed on unmatched windows, clock disagreement, or extra traffic."""
    warmup, measured = [], []
    for request in requests:
        times = [row.get("time") for row in request]
        if not all(type(t) in (float, int) and math.isfinite(t) for t in times) or times != sorted(times):
            issues["aisbench_invalid_wall_clock"] += 1
            continue
        # AISBench prints wall clocks truncated to milliseconds.
        if evidence["warmup_start"] <= times[0] and times[-1] < evidence["warmup_end"] + 0.001:
            warmup.append(request[0]["request_id"])
        elif evidence["business_start"] <= times[0] and times[-1] < evidence["business_end"] + 0.001:
            measured.append(request)
        else:
            issues["aisbench_outside_phase"] += 1
    if len(warmup) != evidence["warmup_count"] or len(measured) != evidence["business_count"]:
        issues["aisbench_count_mismatch"] += 1
    if issues:
        return requests, []
    return measured, warmup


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


def engine_state_summary(rows, requests):
    by_rank = defaultdict(list)
    errors = []
    for row in rows:
        if row.get("type") != "discovery_invalidation" or row.get("reason") not in (
            "engine_state_error",
            "engine_state_suspended",
        ):
            continue
        by_rank[str(row.get("rank"))].append(row)
        if is_count(row.get("monotonic_ns")):
            errors.append(row["monotonic_ns"])
    errors.sort()
    delays = []
    without_prior = 0
    for dispatch, _, _ in requests:
        if dispatch.get("fallback_reason") != "stale_events":
            continue
        when = dispatch["monotonic_ns"]
        pos = bisect_right(errors, when)
        if pos:
            delays.append((when - errors[pos - 1]) / 1e6)
        else:
            without_prior += 1
    return {
        "errors_by_rank": {
            rank: {
                "count": len(group),
                "kinds": dict(Counter(row.get("error_kind") or "unknown" for row in group)),
                "forgotten_prefixes": sum(row.get("forgotten_prefixes", 0) for row in group),
                "last_sync_age_s": distribution(row.get("last_sync_age_s") for row in group),
            }
            for rank, group in sorted(by_rank.items())
        },
        "stale_events_without_prior_error": without_prior,
        "stale_events_ms_since_last_error_any_rank": summarize(delays),
    }


def assess(rows, status=None, output_tokens=None, expected_requests=None, probes=(), aisbench=None):
    starts = [row for row in rows if row.get("type") == "start"]
    if len(starts) != 1 or len({row.get("pid") for row in rows}) != 1:
        raise ValueError("select a single API epoch with one start event")
    start = starts[0]
    status = status or {}
    if any(status.get(key, start.get(key)) != start.get(key) for key in ("pid", "config_sha256")):
        raise ValueError("status and journal belong to different API epochs or configurations")
    issues = Counter()
    media = start.get("store_media_mode")
    if media == LOCAL:
        # Include warmup and health probes. With no connector even one
        # external hit contradicts the declared scope of the whole run.
        for row in rows:
            if row.get("type") == "finish":
                external = row.get("actual_external_cached_tokens")
                if not is_count(external) or external:
                    issues["unverified_local_only_completion"] += 1
    dropped = status.get("counters", {}).get("journal_dropped", 0)
    if dropped:
        issues["journal_dropped"] = dropped
    probe_ids = verified_probe_ids(rows, start, probes)
    requests = list(join_requests(rows, output_tokens, issues, probe_ids))
    warmup_ids = []
    if aisbench is not None:
        requests, warmup_ids = exclude_aisbench_warmup(requests, aisbench, issues)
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
        **({"store_media_mode": media} if media in BUSINESS else {}),
        "store_routing": start.get("store_routing", "legacy"),
        "requested_output_tokens_filter": output_tokens,
        "expected_requests": expected_requests,
        "excluded_service_probe_ids": sorted(probe_ids),
        "aisbench": aisbench,
        "excluded_aisbench_warmup_ids": warmup_ids,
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
        "engine_state": {
            **engine_state_summary(rows, requests),
            "tier_refresh_by_rank": {
                str(rank): row["registry"]["tier_refresh"]
                for rank, row in enumerate(status.get("engine_progress", []))
                if row and (row.get("registry") or {}).get("tier_refresh") is not None
            },
            "failed_attempts_by_rank": {
                str(s["rank"]): s["state_failures"]
                for s in status.get("discovery", {}).get("ranks", [])
                if "state_failures" in s
            },
        },
        "store_load": status.get("store_load"),
        "selection_us": summarize([d["shadow_us"] for d, _, _ in requests if d.get("shadow_us") is not None]),
        "dispatch_to_first_token_ms": summarize(
            [(first["monotonic_ns"] - d["monotonic_ns"]) / 1e6 for d, first, _ in requests]
        ),
        "per_rank": per_rank,
        **store_summary(requests),
        "scope": (
            "Unpinned requests excluding recorded checks and verified warmups. Rank loads use API intervals. "
            "Native comparisons use the same dispatch's preview. "
            + {
                LOCAL: "Local HBM only, no connector or external hits. ",
                SHM: "External hits are shared-memory DRAM only. ",
            }.get(media, "External hits combine DRAM and SSD. ")
            + "Reload prices are estimates. Invalidations and journal drops cover the full API epoch. "
            "Stale-event delays measure temporal proximity only. Selection timings are per dispatch."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output-tokens", type=int, help="filter by the requested max_tokens")
    parser.add_argument("--expected-requests", type=int, help="required completed count after filtering")
    parser.add_argument("--aisbench-log", type=Path, help="verify and exclude this run's AISBench warmup")
    parser.add_argument("--aisbench-timezone", default="UTC", help="AISBench log time zone (default UTC)")
    args = parser.parse_args()
    with (args.run / "journal.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    path = args.run / "status.json"
    status = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    checks = args.run / "service-probes.jsonl"
    probes = []
    if checks.exists():
        with checks.open(encoding="utf-8") as stream:
            probes = [json.loads(line) for line in stream if line.strip()]
    aisbench = None
    if args.aisbench_log:
        try:
            aisbench = aisbench_evidence(
                args.aisbench_log.read_text(encoding="utf-8"), args.aisbench_timezone
            )
        except (ValueError, ZoneInfoNotFoundError) as exc:
            parser.error(str(exc))
    report = assess(rows, status, args.output_tokens, args.expected_requests, probes, aisbench)
    print(json.dumps(report, indent=2, allow_nan=False))
    if not report["integrity"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
