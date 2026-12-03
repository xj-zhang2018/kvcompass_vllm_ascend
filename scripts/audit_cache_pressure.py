"""Audit existing AISBench metrics/layout/journal artifacts; no inference or benchmark execution."""

import argparse
import json
from pathlib import Path

from analyze_router_log import analyze, distribution

from kvcompass_ascend.cache_pressure import metrics_pair
from kvcompass_ascend.layout import parse_layouts
from kvcompass_ascend.trace_correlation import correlate_engine_records


def capacity_assessment(layouts, context_tokens, concurrency):
    result = {}
    for rank, layout in layouts.items():
        capacity = layout.get("capacity", {})
        points = sorted(capacity.get("contexts", []), key=lambda p: p["context_tokens"])
        lower = [p for p in points if p["context_tokens"] <= context_tokens]
        upper = [p for p in points if p["context_tokens"] >= context_tokens]
        result[str(rank)] = {
            "available": capacity.get("available", False) and bool(upper),
            "requested_context_tokens": context_tokens,
            "equal_split_client_inflight": concurrency / len(layouts),
            "lower_context_point": lower[-1] if lower else None,
            "upper_context_point": upper[0] if upper else None,
        }
    upper_points = [v["upper_context_point"] for v in result.values() if v["available"]]
    slots = (
        sum(int(p["nominal_concurrency"]) for p in upper_points)
        if len(upper_points) == len(layouts)
        else None
    )
    return {
        "per_rank": result,
        "nominal_independent_full_request_slots_at_upper_context": slots,
        "client_window_to_nominal_slots": concurrency / slots if slots else None,
        "scope": "Context points bracket a scenario, not measured residency. Client inflight includes "
        "queued requests; sharing and partial prefill change physical demand. "
        "Full-trial input sum is not a working set. Window/slots is not an instability test "
        "and reducing engine max_num_seqs does not guarantee shorter end-to-end waiting.",
    }


def trace_records(text, marker):
    records = []
    for line in text.splitlines():
        if marker in line:
            row, _ = json.JSONDecoder().raw_decode(line.split(marker, 1)[1])
            records.append(row)
    return records


def lookup_assessment(text, rows, group_kinds=None, layouts=None):
    raw = trace_records(text, "KVCOMPASS_CACHE_LOOKUP ")
    pairs, accepted, exclusions = correlate_engine_records(raw, rows, layouts)
    lookups = [event for events in pairs.values() for event in events]
    samples = []
    for identity, events in pairs.items():
        dispatch, finish = accepted[identity]["dispatch"], accepted[identity]["finish"]
        first, last = events[0], events[-1]
        matches = (dispatch.get("decision") or {}).get("matches", [])
        rank = dispatch["dispatch_rank"]
        samples.append(
            dict(
                request_id=identity,
                rank=rank,
                claimed_tokens=matches[rank] if len(matches) > rank else None,
                engine_pid=first["pid"],
                api_to_first_lookup_start_ms=(first["start_monotonic_ns"] - dispatch["monotonic_ns"]) / 1e6,
                api_to_first_lookup_ms=(first["monotonic_ns"] - dispatch["monotonic_ns"]) / 1e6,
                first_lookup_us=(first["monotonic_ns"] - first["start_monotonic_ns"]) / 1000,
                first_cached_tokens=first["cached_tokens"],
                last_cached_tokens=last["cached_tokens"],
                final_actual_local_cached_tokens=finish.get("actual_local_cached_tokens"),
                maximum_shared_prefix_boundary=max(
                    (event["shared_prefix_boundary"] for event in events
                     if type(event.get("shared_prefix_boundary")) is int),
                    default=None,
                ),
            )
        )
    boundary_samples = [row for row in lookups if type(row.get("shared_prefix_boundary")) is int]
    divergences = [row for row in boundary_samples if row["shared_prefix_boundary"] > row["cached_tokens"]]
    group_calls = {}
    blocked_by_checkpoint = set()
    for event in lookups:
        frames = event.get("group_lookups") or []
        full_positive, checkpoint_zero = False, False
        for frame in frames:
            if "error" in frame:
                continue
            ids = frame["group_ids"]
            key = f"rank{event['rank']}:groups" + ",".join(map(str, ids))
            entry = group_calls.setdefault(
                key, {"hit_tokens": [], "max_length": [], "manager_class": frame["manager_class"]}
            )
            entry["hit_tokens"].append(frame["hit_tokens"])
            entry["max_length"].append(frame["max_length"])
            kinds = {group_kinds.get(i) for i in ids} if group_kinds else set()
            full_positive |= kinds == {"full_attention"} and frame["hit_tokens"] > 0
            checkpoint_zero |= kinds == {"mamba"} and frame["max_length"] > 0 and frame["hit_tokens"] == 0
        if full_positive and checkpoint_zero and event["cached_tokens"] == 0:
            blocked_by_checkpoint.add(event["request_id"])
    for entry in group_calls.values():
        entry["finder_calls_in_emitted_records"] = len(entry["hit_tokens"])
        entry["hit_tokens"] = distribution(entry["hit_tokens"])
        entry["max_length"] = distribution(entry["max_length"])
    return {
        "available": bool(raw),
        "association_revision": 2,
        "raw_observations": len(raw),
        "observations": len(lookups),
        "excluded_observations": exclusions,
        "paired_requests": len(samples),
        "journal_dispatches": sum(r.get("type") == "dispatch" for r in rows),
        "raw_records_all_associated": bool(raw) and not exclusions,
        "rank_mismatches": exclusions.get("rank_mismatch", 0),
        "invalid_clock_or_order": exclusions.get("invalid_clock_or_order", 0),
        "api_to_first_lookup_ms": distribution([r["api_to_first_lookup_ms"] for r in samples]),
        "api_to_first_lookup_start_ms": distribution([r["api_to_first_lookup_start_ms"] for r in samples]),
        "first_lookup_us": distribution([r["first_lookup_us"] for r in samples]),
        "claim_first_lookup": {
            "all_paired_requests": len(samples),
            "positive_claim_requests": sum((r["claimed_tokens"] or 0) > 0 for r in samples),
            "zero": sum((r["claimed_tokens"] or 0) > 0 and r["first_cached_tokens"] == 0 for r in samples),
            "partial": sum(0 < r["first_cached_tokens"] < (r["claimed_tokens"] or 0) for r in samples),
            "met": sum(
                (r["claimed_tokens"] or 0) > 0 and r["first_cached_tokens"] >= r["claimed_tokens"]
                for r in samples
            ),
            "scope": "First lookup only; final EngineCore feedback is a separate measurement",
        },
        "claimed_but_first_lookup_zero": sum(
            (r["claimed_tokens"] or 0) > 0 and r["first_cached_tokens"] == 0 for r in samples
        ),
        "positive_first_lookup_became_zero": sum(
            r["first_cached_tokens"] > 0 and r["last_cached_tokens"] == 0 for r in samples
        ),
        "shared_boundary_observations": len(boundary_samples),
        "group_divergence_observations": len(divergences),
        "group_divergence_requests": len({row["request_id"] for row in divergences}),
        "group_finder_calls": group_calls,
        "group_frames_missing_or_not_invoked": sum(not r.get("group_lookups") for r in lookups),
        "full_positive_checkpoint_zero_requests": len(blocked_by_checkpoint)
        if group_kinds and group_calls
        else None,
        "samples": samples,
        "scope": "Only unique dispatch/finish pairs, matched API PID, layout engine PID/epoch, rank, "
        "prompt length "
        "and dispatch <= lookup start <= lookup end <= finish enter every distribution and group count. "
        "Older logs without engine_epoch use their layout PID and request window. "
        "Unchanged retries are suppressed, so observations are not total attempts. Shared boundary is "
        "a longest single-group hint, not a jointly usable prefix. A grouped finder may require multiple "
        "group IDs together; no additional independent lookup is issued.",
    }


def checkpoint_assessment(text, rows, layouts, probe, target_case="C"):
    raw = trace_records(text, "KVCOMPASS_CHECKPOINT_TRACE ")
    request_records = [r for r in raw if r.get("request_id")]
    pairs, accepted, exclusions = correlate_engine_records(request_records, rows, layouts)
    lookup_pairs, lookup_accepted, _ = correlate_engine_records(
        trace_records(text, "KVCOMPASS_CACHE_LOOKUP "), rows, layouts
    )
    accepted = {**lookup_accepted, **accepted}
    valid_global = [
        r
        for r in raw
        if (layouts or {}).get(r.get("rank"), {}).get("pid") == r.get("pid")
        and (layouts or {}).get(r.get("rank"), {}).get("engine_epoch") == r.get("engine_epoch")
    ]
    samples = []
    for family in probe.get("families", []):
        junction = family["junction_tokens"]
        if target_case not in family["steps"]:
            raise ValueError(f"checkpoint target {target_case} absent from probe family")
        c_client = family["steps"][target_case]["client_request_id"]
        c_ids = [
            identity
            for identity, record in accepted.items()
            if c_client in str(record["dispatch"].get("external_request_id"))
        ]
        c_lookup = lookup_pairs.get(c_ids[0], []) if len(c_ids) == 1 else []
        c_time = c_lookup[0]["start_monotonic_ns"] if c_lookup else None
        for case, row in family["steps"].items():
            ids = [
                identity
                for identity, record in accepted.items()
                if row["client_request_id"] in str(record["dispatch"].get("external_request_id"))
            ]
            if len(ids) != 1:
                samples.append(dict(family=family["family"], case=case, available=False))
                continue
            events = pairs.get(ids[0], [])
            first_lookup = lookup_pairs.get(ids[0], [])
            allocations = [event for event in events if event["kind"] == "allocation" and event["allocated"]]
            groups = {}
            for event in events:
                if event["kind"] != "publication":
                    continue
                group = groups.setdefault(
                    str(event["group"]), {"slots_at_junction": [], "published_endpoints": []}
                )
                for slot in event["slots"]:
                    if slot["end_tokens"] == junction:
                        group["slots_at_junction"].append(slot)
                    if not slot["is_null"] and slot["allowed"] and slot["hash_signature"] is not None:
                        removed = (
                            None
                            if c_time is None
                            else any(
                                r["kind"] == "hash_removed_or_replaced"
                                and r["pid"] == event["pid"]
                                and r["hash_signature"] == slot["hash_signature"]
                                and event["monotonic_ns"] <= r["monotonic_ns"] < c_time
                                for r in valid_global
                            )
                        )
                        group["published_endpoints"].append(
                            dict(
                                end_tokens=slot["end_tokens"],
                                hash_signature=slot["hash_signature"],
                                hash_unpublication_observed_before_target_lookup=removed,
                                **(
                                    {"hash_unpublication_observed_before_C_lookup": removed}
                                    if target_case == "C"
                                    else {}
                                ),
                            )
                        )
            samples.append(
                dict(
                    family=family["family"],
                    case=case,
                    available=True,
                    request_id=ids[0],
                    junction_tokens=junction,
                    groups=groups,
                    chunk_ends=[r["scheduled_end"] for r in events if r["kind"] == "chunk"],
                    lookup_to_first_successful_allocation_ms=(
                        allocations[0]["monotonic_ns"] - first_lookup[0]["monotonic_ns"]
                    )
                    / 1e6
                    if allocations and first_lookup
                    else None,
                    **({"C_first_lookup_observed": c_time is not None} if target_case == "C" else {}),
                    target_case=target_case,
                    target_first_lookup_observed=c_time is not None,
                )
            )
    return dict(
        available=bool(raw),
        excluded_observations=exclusions,
        samples=samples,
        trace_errors_or_limits=[r for r in valid_global if r["kind"] in ("trace_error", "trace_limit")],
        latest_replacement_by_rank={
            str(rank): next(
                (
                    r["cache_replacement"]
                    for r in reversed(valid_global)
                    if r["rank"] == rank and r.get("cache_replacement")
                ),
                None,
            )
            for rank in (layouts or {})
        },
        scope="CPU publication metadata, not proof of correct device state. Removal is hash unpublication, "
        "not necessarily physical eviction. A/B/C is an isolated functional oracle, "
        "not a business benchmark. No removal observation does not prove current residency.",
    )


def run(args):
    if bool(args.metrics_before) != bool(args.metrics_after):
        raise ValueError("provide both saved metrics endpoints or neither")
    result = {"input_valid": True, "inference_executed": False}
    backend_text = ""
    rows = []
    group_kinds = None
    layouts = None
    if args.layout_log:
        backend_text = Path(args.layout_log).read_text(encoding="utf-8")
        if "KVCOMPASS_LAYOUT " in backend_text:
            layouts = parse_layouts(backend_text, args.workers)
            result["layouts"] = layouts
            result["checkpoint_retention"] = {
                str(rank): layout.get("checkpoint_retention", {"available": False, "reason": "older layout"})
                for rank, layout in layouts.items()
            }
            result["cache_replacement"] = {
                str(rank): layout.get("cache_replacement") for rank, layout in layouts.items()
            }
            group_kinds = {g["group_idx"]: g["kind"] for g in layouts[0]["groups"]}
            result["capacity"] = capacity_assessment(
                layouts, args.prompt_tokens + args.output_tokens, args.concurrency
            )
        else:
            result["capacity"] = {
                "available": False,
                "reason": "no KVCOMPASS_LAYOUT; native A0 may be uninstrumented",
            }
    if args.metrics_before:
        result["metrics_interval"] = metrics_pair(
            Path(args.metrics_before).read_text(encoding="utf-8"),
            Path(args.metrics_after).read_text(encoding="utf-8"),
            args.workers,
        )
    if args.status:
        status = json.loads(Path(args.status).read_text(encoding="utf-8"))
        result["runtime_pressure"] = status.get(
            "cache_pressure", {"available": False, "reason": "older status"}
        )
        result["runtime_discovery"] = status.get("discovery")
    if args.journal:
        rows = [
            json.loads(line)
            for line in Path(args.journal).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len({r.get("pid") for r in rows}) != 1:
            raise ValueError("select a journal with exactly one API process")
        if args.status and next(iter({r.get("pid") for r in rows})) != status.get("pid"):
            raise ValueError("journal/status API epochs differ")
        profile = analyze(rows)
        result["journal"] = {
            key: profile.get(key)
            for key in (
                "dispatches",
                "native_choice",
                "candidate_cache_locality",
                "candidate_backend_visibility",
                "selected_reuse_claims_with_feedback",
                "selected_reuse_shortfalls",
                "phase_pressure",
                "admission",
                "cache_claim_fulfillment",
            )
        }
    if backend_text:
        result["engine_lookup"] = lookup_assessment(backend_text, rows, group_kinds, layouts)
        if getattr(args, "checkpoint_probe", None):
            result["checkpoint_probe"] = checkpoint_assessment(
                backend_text,
                rows,
                layouts,
                json.loads(Path(args.checkpoint_probe).read_text(encoding="utf-8")),
                getattr(args, "checkpoint_target", "C"),
            )
    result["interpretation"] = (
        "Low actual reuse alone does not distinguish capacity eviction, checkpoint geometry, discovery loss "
        "or a workload without surviving asymmetric prefixes. No automatic root-cause or performance verdict."
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("layout-log", "metrics-before", "metrics-after", "journal", "status", "checkpoint-probe"):
        parser.add_argument("--" + flag)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--checkpoint-target", choices=("C", "idle_replay_C", "after_fill_C"), default="C")
    parser.add_argument("--prompt-tokens", type=int, default=32768)
    parser.add_argument("--output-tokens", type=int, default=512)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not (
        1 <= args.workers <= 16 and args.prompt_tokens > 0 and args.output_tokens > 0 and args.concurrency > 0
    ):
        parser.error("invalid workers/length/concurrency")
    if not any((args.layout_log, args.metrics_before, args.journal, args.status)):
        parser.error("provide existing artifacts to audit")
    result = run(args)
    target = Path(args.output)
    if target.exists():
        raise ValueError("output already exists; use a new path")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
