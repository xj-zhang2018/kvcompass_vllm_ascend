"""Pin cold/repeat requests to every DP rank and measure reported APC reuse."""

import argparse
import json
import uuid
from pathlib import Path

import httpx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8811")
    parser.add_argument("--model", default="qwen3.8")
    parser.add_argument("--tokens", type=int, default=8193)
    parser.add_argument("--minimum-hit", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", default="results/backend_smoke.json")
    args = parser.parse_args()
    if not 2 <= args.workers <= 16 or args.minimum_hit <= 0 or args.tokens <= args.minimum_hit:
        parser.error("need 2..16 workers and 0 < minimum-hit < tokens")
    prefix = "KVCompass unique run " + uuid.uuid4().hex + "\n"
    prompt = prefix + ("Explain the relation between prefix caching and load balancing. " * args.tokens)
    records = []
    with httpx.Client(base_url=args.url, timeout=1800, trust_env=False) as client:
        tokenized = client.post("/tokenize", json={"model": args.model, "prompt": prompt})
        tokenized.raise_for_status()
        tokens = tokenized.json()["tokens"][: args.tokens]
        if len(tokens) < args.tokens:
            raise RuntimeError("insufficient generated prompt tokens")
        cases = [
            (f"rank{rank}_{phase}", rank) for rank in range(args.workers) for phase in ("cold", "repeat")
        ]
        for name, rank in cases:
            response = client.post(
                "/v1/completions",
                headers={"X-data-parallel-rank": str(rank)},
                json={"model": args.model, "prompt": tokens, "max_tokens": 8, "temperature": 0},
            )
            response.raise_for_status()
            obj = response.json()
            usage = obj.get("usage") or {}
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            record = {
                "case": name,
                "requested_rank": rank,
                "usage": usage,
                "cached_tokens": cached,
                "choices": obj.get("choices"),
            }
            records.append(record)
            print(json.dumps({k: v for k, v in record.items() if k != "choices"}))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    hits = [records[2 * rank + 1]["cached_tokens"] for rank in range(args.workers)]
    if not all(type(value) is int and value >= args.minimum_hit for value in hits):
        raise SystemExit(
            "APC validation failed or usage missing: inspect mamba_cache_mode/group events first"
        )
    if not all(type(records[2 * rank]["cached_tokens"]) is int for rank in range(args.workers)):
        raise SystemExit("Missing per-request cached-token feedback")
    for rank in range(args.workers):
        if records[2 * rank]["cached_tokens"] >= records[2 * rank + 1]["cached_tokens"]:
            raise SystemExit(f"Rank {rank}: repeat did not improve APC reuse over its cold request")
        if rank and records[2 * rank]["cached_tokens"] >= records[1]["cached_tokens"]:
            raise SystemExit(
                f"DP pinning not proven for rank {rank}: cold rank reused as much as warmed rank 0"
            )
    print("PASS: repeat APC hits and rank-local cache isolation observed; verify per-rank events as well")


if __name__ == "__main__":
    main()
