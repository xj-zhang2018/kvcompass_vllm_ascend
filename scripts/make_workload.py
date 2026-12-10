"""Generate a deterministic, synthetic hot-prefix trace from the backend tokenizer."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import httpx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenize-url", default="http://127.0.0.1:8811")
    parser.add_argument("--model", default="qwen3.8")
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--families", type=int, default=32)
    parser.add_argument("--prefix-tokens", type=int, default=4096)
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261119)
    parser.add_argument(
        "--cohort", help="Fresh tag placed at the start of every family; preserve seed and lengths"
    )
    parser.add_argument("--output", default="results/hot_prefix.jsonl")
    args = parser.parse_args()
    if min(args.requests, args.families, args.prefix_tokens, args.output_tokens) <= 0:
        parser.error("request, family and token counts must be positive")
    rng = random.Random(args.seed)
    families = []
    with httpx.Client(base_url=args.tokenize_url, timeout=120, trust_env=False) as client:
        for i in range(args.families):
            marker = f"Cohort {args.cohort}; " if args.cohort else ""
            prompt = (
                marker
                + f"Trace seed {args.seed}, prefix family {i}.\n"
                + ("This is a shared document for a synthetic KVCompass experiment. " * args.prefix_tokens)
            )
            response = client.post("/tokenize", json={"model": args.model, "prompt": prompt})
            response.raise_for_status()
            tokens = response.json()["tokens"][: args.prefix_tokens]
            if len(tokens) != args.prefix_tokens:
                raise RuntimeError("tokenizer returned fewer tokens than the requested prefix length")
            families.append(tokens)
        response = client.post("/tokenize", json={"model": args.model, "prompt": "\nSummarize the document."})
        response.raise_for_status()
        suffix = response.json()["tokens"]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for _ in range(args.requests):
            family = rng.choices(
                range(args.families), weights=[1 / (i + 1) ** 1.2 for i in range(args.families)]
            )[0]
            stream.write(
                json.dumps(
                    {
                        "model": args.model,
                        "prompt": families[family] + suffix,
                        "temperature": 0,
                        "max_tokens": args.output_tokens,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    }
                )
                + "\n"
            )
    output.with_suffix(".meta.json").write_text(
        json.dumps(
            {
                "cohort": args.cohort,
                "seed": args.seed,
                "families": args.families,
                "prefix_tokens": args.prefix_tokens,
                "output_tokens": args.output_tokens,
                "workload_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                "prompt_representation": "token_ids",
                "isolation": "fresh cohort prevents logical prefix reuse; physical HBM occupancy is retained",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(str(output))


if __name__ == "__main__":
    main()
