"""Read-only concordance of dispatch-time Decode pressure with subsequent request residence."""

import argparse
import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path

from audit_store_routing import assess, is_count
from summarize_store_trial import client

from kvcompass_ascend.store_admission import instantaneous_decode_ms


def read_run(run):
    """Require one audited fixed-output run. Do not mix business and pinned/probe traffic."""
    saved = json.loads((run / "routing-audit.json").read_text())
    status = json.loads((run / "status.json").read_text())
    with (run / "journal.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    expected, budget = saved["expected_requests"], saved["requested_output_tokens_filter"]
    if not all(is_count(n) and n > 0 for n in (expected, budget)):
        raise ValueError("expected a fixed-output audit")
    issues = []
    window, concurrency = client(run, expected, budget, [], issues)
    audit = assess(rows, status, budget, expected, aisbench=window)
    keys = (
        "config_sha256",
        "pid",
        "store_routing",
        "integrity",
        "aisbench",
        "excluded_aisbench_warmup_ids",
        "completed_requests",
        "routing",
        "coverage",
        "actual",
        "epoch_invalidations",
    )
    if (
        issues
        or not audit["integrity"]["passed"]
        or audit["store_routing"] != "adaptive"
        or any(audit[k] != saved[k] for k in keys)
        or not status.get("shared_store_verified")
    ):
        raise ValueError("incomplete or mismatched adaptive audit")
    ranks = status["discovery"]["ranks"]
    if not ranks or any(
        r["rank"] != i or not r["engine_epoch"] or not r["layout_verified"] or r["coverage"] != "complete"
        for i, r in enumerate(ranks)
    ):
        raise ValueError("missing verified engine generation")
    start = next(i for i, r in enumerate(rows) if r["type"] == "dispatch")
    resets = [(i, r) for i, r in enumerate(rows) if r["type"] == "discovery_invalidation"]
    if sorted(r["rank"] for _, r in resets) != list(range(len(ranks))) or any(
        i >= start or r["reason"] != "engine_state_bootstrap" for i, r in resets
    ):
        raise ValueError("need one uninterrupted generation per rank")
    if any(a["monotonic_ns"] > b["monotonic_ns"] for a, b in zip(rows, rows[1:])):
        raise ValueError("journal events out of order")
    dispatches = [r for r in rows if r["type"] == "dispatch"]
    if (
        len(dispatches) != expected + window["warmup_count"]
        or any(
            r.get("explicit_rank") is not None
            or r["requested_output_tokens"] != budget
            or not is_count(r["prompt_tokens"])
            or not 0 <= r["dispatch_rank"] < len(ranks)
            for r in dispatches
        )
        or any(r["generated_tokens"] != budget for r in rows if r["type"] == "finish")
    ):
        raise ValueError("extra requests or non-fixed output")
    preemptions = [r for r in rows if r["type"] == "engine_preemption"]
    counts = Counter(r["engine_index"] for r in preemptions)
    samples = [r["counts"] for r in rows if r["type"] == "preemption_sample"]
    assigned = {r["request_id"]: r["dispatch_rank"] for r in dispatches}
    if (
        any(
            assigned.get(r["request_id"]) != r["engine_index"]
            or r["engine_epoch"] != ranks[r["engine_index"]]["engine_epoch"]
            for r in preemptions
        )
        or not samples
        or samples[-1] != [counts[i] for i in range(len(ranks))]
    ):
        raise ValueError("cannot reconcile preemptions with this generation")
    return rows, set(audit["excluded_aisbench_warmup_ids"]), concurrency, len(ranks)


def snapshots(rows, warmup_ids, concurrency, workers, skipped):
    """Advance the live API state in journal order. No finish lookup or output hindsight."""
    live = [{} for _ in range(workers)]
    decoding = [set() for _ in range(workers)]
    ordinal = 0
    for r in rows:
        rid = r.get("request_id")
        if not rid or rid in warmup_ids:
            continue
        if r["type"] == "first_token":
            decoding[r["engine_index"]].add(rid)
        elif r["type"] == "finish":
            rank = r["engine_index"]
            decoding[rank].remove(rid)
            del live[rank][rid]
        elif r["type"] == "dispatch":
            ordinal += 1
            store = (r.get("decision") or {}).get("store")
            if ordinal > concurrency:
                if not store or not (r.get("load_snapshot") or {}).get("metrics_fresh"):
                    skipped["missing_dispatch"] += 1
                else:
                    counts, contexts = store["decode_counts"], store["decode_context_tokens"]
                    rate = store["decode_ms_per_sequence"]
                    if (
                        len(counts) != workers
                        or len(contexts) != workers
                        or not all(map(is_count, counts + contexts))
                        or not math.isfinite(rate)
                        or rate <= 0
                    ):
                        skipped["invalid_dispatch"] += 1
                        live[r["dispatch_rank"]][rid] = r
                        continue
                    steps = instantaneous_decode_ms(counts, contexts, rate)
                    features = []
                    for rank, ids in enumerate(decoding):
                        if not ids:
                            continue
                        if (
                            store["progress_ranks"][rank] is not True
                            or store["matched_progress"][rank] != len(live[rank])
                            or counts[rank] != len(ids)
                        ):
                            skipped["incomplete_rank"] += 1
                            continue
                        # The last sampled token needs no further forward. Only
                        # use the requested cap, never the final output length.
                        limit = sum(live[rank][i]["requested_output_tokens"] - 1 for i in ids)
                        done = contexts[rank] - sum(live[rank][i]["prompt_tokens"] for i in ids)
                        if not 0 <= done <= limit:
                            skipped["invalid_progress_rank"] += 1
                            continue
                        features.append((frozenset(ids), steps[rank], limit - done))
                    yield r["monotonic_ns"], features
            live[r["dispatch_rank"]][rid] = r


def compare(rows, warmup_ids, concurrency, workers):
    """Use future observations solely as labels and censor interrupted Decode cohorts."""
    end = {r["request_id"]: r["monotonic_ns"] for r in rows if r["type"] == "finish"}
    interrupted = {r["request_id"] for r in rows if r["type"] == "engine_preemption"}
    skipped = Counter()
    groups = {"all": Counter(), "same_count": Counter(), "count_difference_at_most_one": Counter()}
    for now, features in snapshots(rows, warmup_ids, concurrency, workers, skipped):
        labels = []
        for ids, step, remaining in features:
            if not ids.isdisjoint(interrupted):
                skipped["preempted_rank"] += 1
                continue
            # Only existing Decode requests. No cost of the new request or arrivals after it.
            labels.append((len(ids), step, remaining, sum(end[i] - now for i in ids)))
        seen = set()
        for a, b in combinations(labels, 2):
            target = a[3] - b[3]
            if not target:
                skipped["equal_label_pair"] += 1
                continue
            gap = abs(a[0] - b[0])
            for key in (
                "all",
                "same_count" if not gap else None,
                "count_difference_at_most_one" if gap <= 1 else None,
            ):
                if key is None:
                    continue
                seen.add(key)
                group = groups[key]
                group["pairs"] += 1
                for i, metric in enumerate(("count", "step", "remaining")):
                    group[metric] += 0.5 if a[i] == b[i] else int((a[i] - b[i]) * target > 0)
        for key in seen:
            groups[key]["dispatches"] += 1
    result = {}
    for key, counts in groups.items():
        n = counts["pairs"]
        result[key] = dict(
            pairs=n,
            dispatches=counts["dispatches"],
            concordance={
                name: round(counts[name] / n, 5) if n else None for name in ("count", "step", "remaining")
            },
        )
    if not result["all"]["pairs"]:
        raise ValueError("no complete comparable Decode snapshots")
    return dict(
        concurrency=concurrency,
        business_requests=len(end) - len(warmup_ids),
        skipped=dict(skipped),
        groups=result,
        scope=(
            "After the first concurrency window, compare ranks with fully matched fresh progress "
            "and no interrupted Decode requests. The label sums subsequent residence of existing "
            "Decode requests. Prediction ties get half credit. Pairs share requests and are dependent. "
            "This fixed-output proxy does not predict throughput or the effect of rerouting."
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = compare(*read_run(args.run))
    except ValueError as exc:
        parser.error(str(exc))
    except (OSError, KeyError, TypeError, IndexError, AttributeError, OverflowError, StopIteration) as exc:
        parser.error(f"cannot audit incomplete evidence ({type(exc).__name__})")
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
