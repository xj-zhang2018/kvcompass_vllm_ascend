"""Paired idle hot/cold TTFT oracle: one fresh document per pair, never reuse cold samples."""

import argparse
import hashlib
import json
import math
import random
import time
import uuid
from pathlib import Path

import httpx
from benchmark import TimedObserver, correlate, local_status, percentile

from kvcompass_ascend.native_build import save_progress


class DigestObserver(TimedObserver):
    """Compare concatenated completion text without retaining generated content."""

    def __init__(self):
        super().__init__()
        self.output_digest = hashlib.sha256()

    def object(self, obj):
        super().object(obj)
        if isinstance(obj, dict):
            for choice in obj.get("choices") or []:
                if choice.get("index", 0) == 0 and isinstance(choice.get("text"), str):
                    self.output_digest.update(choice["text"].encode("utf-8"))


class TokenIdObserver(TimedObserver):
    """Read generated completion IDs, including tokens that produce empty text."""

    def __init__(self):
        super().__init__()
        self.token_ids = []

    def object(self, obj):
        super().object(obj)
        for choice in obj.get("choices") or []:
            ids = choice.get("token_ids")
            if choice.get("index") == 0 and isinstance(ids, list) and ids:
                if self.first_token_at is None:
                    self.first_token_at = time.perf_counter()
                self.token_ids.extend(ids)


def complete(client, args, tokens, rank, name, records):
    row = {
        "case": name,
        "client_request_id": uuid.uuid4().hex,
        "requested_rank": rank,
        "failed": True,
        "cached_tokens": None,
        "ttft_ms": None,
    }
    records.append(row)  # Retain failed attempts; never silently retry a cold sample.
    if getattr(args, "return_token_ids", False):
        observer = TokenIdObserver()
    else:
        observer = DigestObserver() if getattr(args, "output_digest", False) else TimedObserver()
    started = time.perf_counter()
    try:
        with client.stream(
            "POST",
            "/v1/completions",
            headers={} if rank is None else {"X-data-parallel-rank": str(rank)},
            json={
                "model": args.model,
                "prompt": tokens,
                "max_tokens": args.output_tokens,
                "temperature": 0,
                **({"ignore_eos": True} if getattr(args, "ignore_eos", False) else {}),
                **({"return_token_ids": True} if isinstance(observer, TokenIdObserver) else {}),
                "stream": True,
                "stream_options": {"include_usage": True},
                "request_id": row["client_request_id"],
            },
        ) as response:
            row["status_code"] = response.status_code
            response.raise_for_status()
            for chunk in response.iter_bytes():
                observer.feed(chunk)
        usage = observer.usage or {}
        if isinstance(observer, TokenIdObserver):
            row["output_token_ids"] = observer.token_ids
        row.update(
            failed=observer.error or observer.first_token_at is None or not observer.saw_done,
            ttft_ms=(observer.first_token_at - started) * 1000 if observer.first_token_at else None,
            e2e_ms=(time.perf_counter() - started) * 1000,
            cached_tokens=observer.cached,
            usage=observer.usage,
            complete_stream=observer.saw_done,
            output_sha256=observer.output_digest.hexdigest()
            if isinstance(observer, DigestObserver)
            else None,
        )
        if (
            type(observer.cached) is not int
            or usage.get("prompt_tokens") != len(tokens)
            or not 0 <= observer.cached <= len(tokens)
        ):
            row.update(failed=True, error="missing/inconsistent actual cache usage or prompt token count")
    except (httpx.HTTPError, ValueError) as exc:
        row["error"] = type(exc).__name__ + ": " + str(exc)
    return row


def assess(pairs, args):
    def valid(pair):
        warm, hot, cold = (pair[k] for k in ("warm", "hot", "cold"))
        return (
            not any(r["failed"] for r in (warm, hot, cold))
            and warm["cached_tokens"] == 0
            and hot["cached_tokens"] >= args.prefix_tokens * args.min_hot_fraction
            and cold["cached_tokens"] <= args.max_cold_cached
            and hot["cached_tokens"] > cold["cached_tokens"]
        )

    for pair in pairs:
        pair["valid_hot_cold_pair"] = valid(pair)
        pair["ttft_saved_ms"] = (
            pair["cold"]["ttft_ms"] - pair["hot"]["ttft_ms"] if pair["valid_hot_cold_pair"] else None
        )
    accepted = [p for p in pairs if p["valid_hot_cold_pair"]]

    def stats(subset):
        return {
            "pairs": len(subset),
            "hot_faster_pairs": sum(p["ttft_saved_ms"] > 0 for p in subset),
            "hot_ttft_p50_ms": percentile([p["hot"]["ttft_ms"] for p in subset], 0.5),
            "cold_ttft_p50_ms": percentile([p["cold"]["ttft_ms"] for p in subset], 0.5),
            "paired_ttft_saved_p50_ms": percentile([p["ttft_saved_ms"] for p in subset], 0.5),
            "paired_ttft_saved_p10_ms": percentile([p["ttft_saved_ms"] for p in subset], 0.1),
            "hot_cached_p50": percentile([p["hot"]["cached_tokens"] for p in subset], 0.5),
            "cold_cached_p50": percentile([p["cold"]["cached_tokens"] for p in subset], 0.5),
        }

    return {
        "all_pairs_valid": len(accepted) == len(pairs) == args.pairs,
        "invalid_pair_ids": [p["pair"] for p in pairs if not p["valid_hot_cold_pair"]],
        "overall": stats(accepted),
        "by_order": {
            order: stats([p for p in accepted if p["order"][0] == order]) for order in ("hot", "cold")
        },
        "interpretation": (
            "Positive paired saving means the hot rank was faster while idle. All pairs, including invalid "
            "or failed attempts, are retained. Passing validates the protocol, not a KVCompass net gain. "
            "Repeated documents on the cold rank are never treated as new cold observations."
        ),
    }


def run(args, result):
    if bool(args.journal) != bool(args.status_file):
        raise ValueError("provide both --journal and --status-file, or neither for pure native A0")
    rng = random.Random(args.seed)
    orders = [["hot", "cold"] if i % 2 == 0 else ["cold", "hot"] for i in range(args.pairs)]
    rng.shuffle(orders)
    before = local_status(args.status_file) if args.status_file else None
    if before and before.get("pending_tracking"):
        raise RuntimeError("probe requires an idle backend and no other traffic")
    result.update(
        run_id=uuid.uuid4().hex,
        arguments=vars(args),
        records=[],
        pairs=[],
        scope="Idle explicitly pinned cache oracle; client connects directly to 8811; no cache_salt",
        actual_rank_evidence="journal"
        if args.journal
        else "header pinning previously accepted; actual engine not observed here",
    )
    document = (
        Path(args.document).read_text(encoding="utf-8")
        if args.document
        else ("This long document describes a cache locality experiment. " * args.prefix_tokens)
    )
    with httpx.Client(base_url=args.url, timeout=args.timeout, trust_env=False) as client:

        def tokenize(text):
            response = client.post("/tokenize", json={"model": args.model, "prompt": text})
            response.raise_for_status()
            tokens = response.json()["tokens"]
            if not tokens or any(type(t) is not int or not 0 <= t < 2**32 for t in tokens):
                raise ValueError("expected tokenizer uint32 IDs")
            return tokens

        # Tokenization is outside every inference timer. Each document differs in its first block.
        documents = []
        for i in range(args.pairs):
            tokens = tokenize(f"{uuid.uuid4().hex} pair {i}\n" + document)
            if len(tokens) < args.prefix_tokens:
                raise ValueError("document is shorter than --prefix-tokens")
            prefix = tokens[: args.prefix_tokens]
            question = tokenize(f"\nQuestion {i}: summarize one fact from this document.")
            documents.append((prefix, prefix + question))
        # Exercise the same long-prefill shape on every rank before any measured
        # document, so a first cold prefill is not also the first kernel warmup.
        sentinel = tokenize(f"{uuid.uuid4().hex}\nKernel warmup sentinel.\n" + document)[: args.prefix_tokens]
        for rank in range(args.workers):
            row = complete(client, args, sentinel, rank, f"sentinel:{rank}", result["records"])
            if row["failed"]:
                raise RuntimeError("kernel sentinel failed; inspect retained record")
        for i, ((prefix, query), order) in enumerate(zip(documents, orders)):
            pair = {
                "pair": i,
                "order": order,
                "prefix_sha256": hashlib.sha256(json.dumps(prefix).encode()).hexdigest(),
                "prompt_sha256": hashlib.sha256(json.dumps(query).encode()).hexdigest(),
            }
            pair["warm"] = complete(client, args, prefix, args.hot_rank, f"{i}:warm", result["records"])
            for name in order:
                rank = args.hot_rank if name == "hot" else args.cold_rank
                pair[name] = complete(client, args, query, rank, f"{i}:{name}", result["records"])
            result["pairs"].append(pair)
            save_progress(args.output, result)
    result["assessment"] = assess(result["pairs"], args)
    result["passed"] = result["assessment"]["all_pairs_valid"]
    if args.journal:
        ended, deadline = time.time(), time.monotonic() + 5
        while True:
            after = local_status(args.status_file)
            if after.get("pid") != before.get("pid"):
                raise RuntimeError("API process changed during probe")
            if after["updated_at"] >= ended:
                break
            if time.monotonic() > deadline:
                raise RuntimeError("API journal/status did not flush")
            time.sleep(0.1)
        result["journal_correlation"] = c = correlate(result["records"], args.journal, before["pid"])
        result["actual_rank_matches"] = all(
            r.get("engine_index") == r["requested_rank"] for r in result["records"]
        )
        result["passed"] &= (
            c["dispatch_coverage"] == c["finish_coverage"] == 1
            and not c["duplicates"]
            and not c["rank_mismatches"]
            and result["actual_rank_matches"]
            and after.get("pending_tracking") == after.get("reservation_count") == 0
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8811")
    parser.add_argument("--model", default="qwen3.8")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--hot-rank", type=int, default=2)
    parser.add_argument("--cold-rank", type=int, default=0)
    parser.add_argument("--prefix-tokens", type=int, default=32768)
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--output-tokens", type=int, default=16)
    parser.add_argument("--min-hot-fraction", type=float, default=0.5)
    parser.add_argument("--max-cold-cached", type=int, default=0)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--document", help="Optional UTF-8 document; a fresh marker is prepended per pair")
    parser.add_argument("--journal")
    parser.add_argument("--status-file")
    parser.add_argument("--output", default="results/cache_locality_v061.json")
    args = parser.parse_args()
    if not (
        2 <= args.workers <= 16
        and 0 <= args.hot_rank < args.workers
        and 0 <= args.cold_rank < args.workers
        and args.hot_rank != args.cold_rank
        and 2 <= args.pairs <= 1000
        and 640 < args.prefix_tokens <= 131072
        and 0 < args.output_tokens <= 128
        and 0 < args.min_hot_fraction <= 1
        and args.max_cold_cached >= 0
        and math.isfinite(args.timeout)
        and args.timeout > 0
    ):
        parser.error("invalid rank, pair count, length, cache threshold or timeout")
    result = {"passed": False}
    try:
        run(args, result)
    except Exception as exc:
        result.update(passed=False, error=type(exc).__name__ + ": " + str(exc))
    save_progress(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("records", "pairs")}, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
