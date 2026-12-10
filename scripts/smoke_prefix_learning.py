"""Five real requests: leader, balanced background, learned sibling, joint reuse and cold output reference."""

import argparse
import copy
import json
import math
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from benchmark import correlate, local_status
from probe_cache_locality import complete
from probe_hybrid_checkpoint import build_family

from kvcompass_ascend.config import Config
from kvcompass_ascend.layout import parse_layouts
from kvcompass_ascend.native_build import save_progress


def assess(records, status, linkage, rank, junction):
    by_case = {r["case"]: r for r in records}
    a, b, c = (by_case.get(k, {}) for k in ("leader_A", "learn_B", "reuse_C"))
    cold = by_case.get("cold_C", {})
    hint = b.get("prefix_learning") or {}
    checks = dict(
        five_successful_streams=len(records) == 5 and all(not r["failed"] for r in records),
        exclusive_counts=status.get("counters", {}).get("dispatches")
        == 5
        == status.get("counters", {}).get("finished"),
        output_counts=all(
            r.get("usage", {}).get("completion_tokens")
            == (512 if r["case"] in ("leader_A", "background_D") else 1)
            for r in records
        ),
        unique_real_dispatches=linkage.get("dispatch_coverage") == linkage.get("finish_coverage") == 1
        and linkage.get("duplicates") == linkage.get("rank_mismatches") == 0,
        cold_leader=a.get("cached_tokens") == 0,
        learning_used=(
            hint.get("reason") == "eligible"
            and hint.get("source_request_id") == a.get("engine_request_id")
            and hint.get("cache_claim_tokens") == 0
            and b.get("routing_mode") == "active"
            and b.get("cache_matches_per_rank") == [0, 0]
            and b.get("engine_index") == rank
        ),
        real_joint_reuse=(
            c.get("cached_tokens", -1) is not None
            and c.get("cached_tokens", -1) >= junction
            and c.get("engine_cached_tokens", -1) is not None
            and c.get("engine_cached_tokens", -1) >= junction
            and c.get("engine_index") == rank
        ),
        cold_output_reference=(
            cold.get("cached_tokens") == cold.get("engine_cached_tokens") == 0
            and cold.get("engine_index") == 1 - rank
            and c.get("output_sha256") is not None
            and c.get("output_sha256") == cold.get("output_sha256")
        ),
        drained=status.get("pending_tracking") == status.get("reservation_count") == 0
        and not any(status.get("native_engine_inflight_last_observed", [1])),
        hints_drained=status.get("active_options", {}).get("prefix_learning_entries") == 0,
        observer_healthy=status.get("last_error") is None
        and all(status.get("counters", {}).get(k, 0) == 0 for k in ("observer_errors", "journal_dropped")),
    )
    return dict(
        passed=all(checks.values()),
        checks=checks,
        scope="Functional selection/junction oracle, not AISBench throughput or task accuracy. "
        "A hint is not a hit; C must have real client and engine cache usage.",
    )


def run(args, result):
    cfg = Config.load(args.config)
    if cfg.workers != 2 or args.rank not in (0, 1):
        raise ValueError("this balanced functional probe requires DP2")
    layouts = parse_layouts(Path(args.layout_log).read_text(encoding="utf-8"), 2)
    geometry = layouts[args.rank]["cache_geometry"]
    alignment = geometry["hit_alignment_tokens"]
    if not alignment or any(g["block_size"] != alignment for g in layouts[args.rank]["groups"]):
        raise ValueError("probe requires the verified common coarse block geometry")
    if Path(args.status_file).exists() and local_status(args.status_file).get("counters", {}).get(
        "dispatches", 0
    ):
        raise ValueError("use an exclusive fresh functional epoch")
    records = result.setdefault("records", [])
    with httpx.Client(base_url=args.url, timeout=args.timeout, trust_env=False) as client:

        def tokenize(text):
            response = client.post("/tokenize", json={"model": args.model, "prompt": text})
            response.raise_for_status()
            return response.json()["tokens"]

        family, junction = build_family(
            tokenize, alignment, geometry["max_num_batched_tokens"], args.junction_tokens, 8, uuid.uuid4().hex
        )
        background, _ = build_family(
            tokenize, alignment, geometry["max_num_batched_tokens"], args.junction_tokens, 8, uuid.uuid4().hex
        )
    result["junction_tokens"] = junction
    args.ignore_eos, args.output_digest, args.output_tokens = True, True, 512

    def send(tokens, rank, case, outputs):
        options = copy.copy(args)
        options.output_tokens = outputs
        with httpx.Client(base_url=args.url, timeout=args.timeout, trust_env=False) as client:
            return complete(client, options, tokens, rank, case, records)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(send, family["A"], args.rank, "leader_A", 512),
            pool.submit(send, background["A"], 1 - args.rank, "background_D", 512),
        ]
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            if any(f.done() for f in futures):
                raise RuntimeError("background ended before first-token window; retain the pressure guards")
            try:
                status = local_status(args.status_file)
            except RuntimeError:
                time.sleep(0.05)
                continue
            if status["counters"].get("first_tokens", 0) == 2:
                if (
                    status["active_options"].get("prefix_learning_mode") != "active"
                    or status["config_sha256"] != cfg.fingerprint()
                ):
                    raise ValueError("wrong runtime mode/config")
                break
            time.sleep(0.05)
        else:
            raise RuntimeError("no balanced first-token window")
        send(family["B"], None, "learn_B", 1)
        send(family["C"], None, "reuse_C", 1)
        for future in futures:
            future.result()
    send(family["C"], 1 - args.rank, "cold_C", 1)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        status = local_status(args.status_file)
        if status["counters"].get("finished") == 5 and status.get("journal_queued") == 0:
            break
        time.sleep(0.05)
    result["association"] = correlate(records, args.journal, status["pid"])
    result.update(assess(records, status, result["association"], args.rank, junction))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8811")
    parser.add_argument("--model", default="qwen3.8")
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--junction-tokens", type=int, default=32768)
    parser.add_argument("--timeout", type=float, default=1800)
    for flag in ("config", "layout-log", "journal", "status-file", "output"):
        parser.add_argument("--" + flag, required=True)
    args = parser.parse_args()
    if not (
        args.rank in (0, 1)
        and 8192 <= args.junction_tokens <= 65536
        and math.isfinite(args.timeout)
        and args.timeout > 0
    ):
        parser.error("invalid rank/junction/timeout")
    if Path(args.output).exists():
        parser.error("use a new output path")
    result = {"passed": False}
    try:
        run(args, result)
    except Exception as exc:
        result["error"] = type(exc).__name__ + ": " + str(exc)
    save_progress(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != "records"}, indent=2))
    if not result["passed"]:
        raise SystemExit(1)
