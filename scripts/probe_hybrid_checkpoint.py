"""Pinned functional A/replay/B/C oracle; does not replace the user's AISBench business workload."""

import argparse
import hashlib
import json
import math
import time
import uuid
from pathlib import Path

import httpx
from benchmark import correlate, local_status
from probe_cache_locality import complete

from kvcompass_ascend.layout import parse_layouts
from kvcompass_ascend.native_build import save_progress


def build_family(tokenize, alignment, budget, junction_tokens, suffix_blocks, marker, tail_tokens=1):
    step = budget // alignment * alignment
    if step <= alignment:
        raise ValueError("probe needs at least two aligned blocks per chunk to distinguish unknown junctions")
    junction = junction_tokens // alignment * alignment
    if junction % step == 0:
        junction += alignment  # Avoid an incidental ordinary chunk boundary.
    prefix = tokenize(marker + "\n" + "Long document facts and supporting evidence. " * (junction // 4 + 100))
    if len(prefix) < junction:
        raise ValueError("tokenizer returned too short a document")
    prefix = prefix[:junction]
    if type(tail_tokens) is not int or not 1 <= tail_tokens <= alignment:
        raise ValueError("tail_tokens must be in 1..alignment")
    tail_length = suffix_blocks * alignment + tail_tokens
    tail = tokenize("Document continuation and a question about its details. " * (tail_length // 4 + 100))
    if len(tail) < tail_length:
        raise ValueError("tokenizer returned too short a tail")
    variants = []
    for text in (" Alpha", " Beta", " Gamma"):
        candidates = tokenize(text)
        choice = next((token for token in candidates if token not in variants), None)
        if choice is None:
            raise ValueError("could not produce three distinct first suffix token IDs")
        variants.append(choice)
    prompts = {name: prefix + [token] + tail[1:tail_length] for name, token in zip(("A", "B", "C"), variants)}
    return prompts, junction


def assess(records, families, output_tokens):
    transport = all(
        not r["failed"] and r.get("usage", {}).get("completion_tokens") == output_tokens for r in records
    )
    for family in families:
        steps = family["steps"]

        def text_matches(first, second):
            a, b = steps.get(first, {}), steps.get(second, {})
            if (
                not a.get("failed", True)
                and not b.get("failed", True)
                and a.get("output_sha256")
                and b.get("output_sha256")
            ):
                return a["output_sha256"] == b["output_sha256"]
            return None

        family["output_text_checks"] = {
            "A_replay_matches": text_matches("A", "replay"),
            "C_idle_matches": text_matches("C", "idle_replay_C"),
            "C_after_fill_matches": text_matches("C", "after_fill_C"),
            "B_cold_reference_matches": text_matches("B", "cold_B"),
            "scope": "Text equality signal under deterministic sampling; "
            "not a labeled task-accuracy benchmark",
        }
        family["mechanism"] = {
            "A_was_cold": steps["A"]["cached_tokens"] == 0,
            "identical_replay_hit": (steps["replay"]["cached_tokens"] or 0) >= family["junction_tokens"],
            "B_discovered_new_junction": steps["B"]["cached_tokens"] == 0,
            "C_reused_junction": (steps["C"]["cached_tokens"] or 0) >= family["junction_tokens"],
            "idle_replay_retained": (steps["idle_replay_C"]["cached_tokens"] or 0)
            >= family.get("replay_endpoint", family["junction_tokens"])
            if "idle_replay_C" in steps
            else None,
            "after_fill_junction_retained": (steps["after_fill_C"]["cached_tokens"] or 0)
            >= family["junction_tokens"]
            if "after_fill_C" in steps
            else None,
        }
    return {
        "protocol_valid": transport,
        "families": len(families),
        "identical_replay_hit_families": sum(f["mechanism"]["identical_replay_hit"] for f in families),
        "junction_reused_by_C_families": sum(f["mechanism"]["C_reused_junction"] for f in families),
        "scope": "Functional observations, not throughput/accuracy evidence. "
        "B=0 is an observation, not proof of a kernel fault.",
    }


def first_fork_gate(families, protocol_valid):
    checks = []
    for family in families:
        steps, minimum = family["steps"], family["expected_first_fork_min_tokens"]
        b, cold = steps["B"], steps.get("cold_B", {})
        checks.append(
            dict(
                cold_leader=steps["A"]["cached_tokens"] == 0,
                replay_hit=(steps["replay"]["cached_tokens"] or 0) >= family["replay_endpoint"],
                first_fork_real_hit=minimum > 0
                and (b.get("cached_tokens") or 0) >= minimum
                and b.get("cached_tokens") == b.get("engine_cached_tokens"),
                subsequent_fork_real_hit=(steps["C"]["cached_tokens"] or 0) >= minimum,
                cold_reference=cold.get("cached_tokens") == cold.get("engine_cached_tokens") == 0,
                output_equal=bool(b.get("output_sha256"))
                and b.get("output_sha256") == cold.get("output_sha256"),
            )
        )
    return dict(
        passed=bool(checks) and protocol_valid and all(all(c.values()) for c in checks),
        checks=checks,
        scope="Real first-fork reuse and deterministic text equality, "
        "not task accuracy, a residency guarantee or an AISBench performance claim.",
    )


def run(args, result):
    layouts = parse_layouts(Path(args.layout_log).read_text(encoding="utf-8"), args.workers)
    layout = layouts[args.rank]
    if layout.get("enable_prefix_caching") is not True or layout.get("mamba_cache_mode") != "align":
        raise ValueError("probe requires real prefix caching with Mamba align mode")
    if not layout.get("checkpoint_trace") or not layout.get("cache_group_trace"):
        raise ValueError("this functional epoch needs checkpoint and grouped lookup traces")
    geometry = layout["cache_geometry"]
    alignment, budget = geometry["hit_alignment_tokens"], geometry["max_num_batched_tokens"]
    periodic = getattr(args, "require_periodic_first_fork", False)
    cold_rank = getattr(args, "cold_reference_rank", None)
    if periodic:
        interval = layout.get("checkpoint_retention", {}).get("effective_after")
        if type(interval) is not int or interval <= 0 or interval % alignment:
            raise ValueError("periodic gate requires a positive effective aligned retention interval")
        if cold_rank is None or cold_rank == args.rank or cold_rank not in layouts:
            raise ValueError("periodic gate needs a distinct cold reference rank")
        if layouts[cold_rank].get("checkpoint_retention", {}).get("effective_after") != interval:
            raise ValueError("retention differs across reference ranks")
    if geometry["hash_block_size"] != alignment or any(
        g["block_size"] != alignment for g in layout["groups"]
    ):
        raise ValueError(
            "Probe requires coarse common-block geometry; report the actual geometry before adapting"
        )
    before = local_status(args.status_file) if Path(args.status_file).exists() else None
    if before and before.get("pending_tracking"):
        raise ValueError("requires an idle, exclusive functional epoch")
    result.update(
        arguments=vars(args),
        geometry=geometry,
        records=[],
        families=[],
        engine_epoch=layout.get("engine_epoch"),
        scope="Serial explicit-rank diagnostic; original business files are untouched",
    )
    args.ignore_eos = True
    args.output_digest = True
    with httpx.Client(base_url=args.url, timeout=args.timeout, trust_env=False) as client:

        def tokenize(text):
            response = client.post("/tokenize", json={"model": args.model, "prompt": text})
            response.raise_for_status()
            tokens = response.json()["tokens"]
            if not tokens or any(type(t) is not int or not 0 <= t < 2**32 for t in tokens):
                raise ValueError("expected real tokenizer uint32 IDs")
            return tokens

        for index in range(args.families):
            prompts, junction = build_family(
                tokenize,
                alignment,
                budget,
                args.junction_tokens,
                args.suffix_blocks,
                uuid.uuid4().hex,
                getattr(args, "tail_tokens", 1),
            )
            family = dict(
                family=index,
                junction_tokens=junction,
                prompt_tokens=len(prompts["A"]),
                replay_endpoint=(len(prompts["A"]) - 1) // alignment * alignment,
                steps={},
                prefix_signature=hashlib.sha256(json.dumps(prompts["A"][:junction]).encode()).hexdigest(),
            )
            result["families"].append(family)
            if periodic:
                family["expected_first_fork_min_tokens"] = junction // interval * interval
                if family["expected_first_fork_min_tokens"] <= 0:
                    raise ValueError("junction must exceed the effective retention interval")
            for name, tokens in (
                ("A", prompts["A"]),
                ("replay", prompts["A"]),
                ("B", prompts["B"]),
                ("C", prompts["C"]),
            ):
                family["steps"][name] = complete(
                    client, args, tokens, args.rank, f"{index}:{name}", result["records"]
                )
                save_progress(args.output, result)
            if periodic:
                family["steps"]["cold_B"] = complete(
                    client, args, prompts["B"], cold_rank, f"{index}:cold_B", result["records"]
                )
            if args.idle_seconds:
                # Isolated counterfactual: no inference is submitted during this interval.
                deadline = time.monotonic() + args.idle_seconds
                while time.monotonic() < deadline:
                    time.sleep(min(1, max(0, deadline - time.monotonic())))
                family["steps"]["idle_replay_C"] = complete(
                    client, args, prompts["C"], args.rank, f"{index}:idle", result["records"]
                )
            for filler in range(args.filler_requests):
                fresh, _ = build_family(
                    tokenize, alignment, budget, args.junction_tokens, args.suffix_blocks, uuid.uuid4().hex
                )
                complete(client, args, fresh["A"], args.rank, f"{index}:filler:{filler}", result["records"])
            if args.filler_requests:
                family["steps"]["after_fill_C"] = complete(
                    client, args, prompts["C"], args.rank, f"{index}:after_fill", result["records"]
                )
    result["assessment"] = assess(result["records"], result["families"], args.output_tokens)
    ended, deadline = time.time(), time.monotonic() + 10
    while True:
        after = local_status(args.status_file)
        if after["updated_at"] >= ended and after.get("pending_tracking") == 0:
            break
        if time.monotonic() > deadline:
            raise ValueError("journal/status did not settle")
        time.sleep(0.1)
    if before and before["pid"] != after["pid"]:
        raise ValueError("API process changed during probe")
    correlation = correlate(result["records"], args.journal, after["pid"])
    result["journal_correlation"] = correlation
    result["counter_delta"] = {
        name: after.get("counters", {}).get(name, 0) - (before or {}).get("counters", {}).get(name, 0)
        for name in ("dispatches", "finished")
    }
    result["protocol_valid"] = result["assessment"]["protocol_valid"] and (
        correlation["dispatch_coverage"] == correlation["finish_coverage"] == 1
        and correlation["duplicates"] == correlation["rank_mismatches"] == 0
        and all(
            r.get("engine_index") == r["requested_rank"]
            and r.get("engine_cached_tokens") == r["cached_tokens"]
            for r in result["records"]
        )
        and all(value == len(result["records"]) for value in result["counter_delta"].values())
        and after.get("reservation_count") == 0
        and after.get("last_error") is None
        and all(after.get("counters", {}).get(k, 0) == 0 for k in ("observer_errors", "journal_dropped"))
    )
    if periodic:
        result["first_fork_gate"] = first_fork_gate(result["families"], result["protocol_valid"])
    result["mechanism_recovered"] = result["protocol_valid"] and all(
        f["mechanism"]["A_was_cold"]
        and f["mechanism"]["identical_replay_hit"]
        and f["mechanism"]["C_reused_junction"]
        for f in result["families"]
    )
    result["immediate_mechanism_recovered"] = result["mechanism_recovered"]
    result["residency_checks_performed"] = bool(args.idle_seconds or args.filler_requests)
    result["residency_preserved"] = (
        result["mechanism_recovered"]
        and all(
            f["mechanism"][key]
            for f in result["families"]
            for key in ("idle_replay_retained", "after_fill_junction_retained")
            if f["mechanism"][key] is not None
        )
        if result["residency_checks_performed"]
        else None
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8811")
    parser.add_argument("--model", default="qwen3.8")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--families", type=int, default=2)
    parser.add_argument("--junction-tokens", type=int, default=32768)
    parser.add_argument("--suffix-blocks", type=int, default=8)
    parser.add_argument(
        "--tail-tokens",
        type=int,
        default=1,
        help="1..actual alignment; probe fractional tails as well as L mod block=1",
    )
    parser.add_argument("--require-periodic-first-fork", action="store_true")
    parser.add_argument("--cold-reference-rank", type=int)
    parser.add_argument("--output-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--idle-seconds", type=float, default=0)
    parser.add_argument("--filler-requests", type=int, default=0)
    for name in ("layout-log", "journal", "status-file", "output"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    if not (
        1 <= args.workers <= 16
        and 0 <= args.rank < args.workers
        and 1 <= args.families <= 10
        and 8192 <= args.junction_tokens <= 65536
        and 0 <= args.suffix_blocks <= 32
        and args.tail_tokens >= 1
        and 1 <= args.output_tokens <= 512
        and 0 <= args.filler_requests <= 32
        and math.isfinite(args.timeout)
        and args.timeout > 0
        and math.isfinite(args.idle_seconds)
        and 0 <= args.idle_seconds <= 600
    ):
        parser.error("invalid probe parameters")
    if Path(args.output).exists():
        parser.error("use a new output path; do not overwrite a prior diagnostic")
    result = {"protocol_valid": False, "mechanism_recovered": False}
    try:
        run(args, result)
    except Exception as exc:
        result["error"] = type(exc).__name__ + ": " + str(exc)
    save_progress(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("records", "families")}, indent=2))
    if not result["protocol_valid"]:
        raise SystemExit(1)
    if args.require_periodic_first_fork and not result.get("first_fork_gate", {}).get("passed"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
