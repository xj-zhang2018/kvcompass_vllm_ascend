"""Idle check of engine admission -> discovery -> routed request -> actual APC."""

import argparse
import json
import time
import uuid
from pathlib import Path

import httpx


def cached_tokens(response):
    return ((response.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")


def check(client, path, **kwargs):
    response = client.post(path, **kwargs)
    response.raise_for_status()
    return response


def run(args, result, client_factory=httpx.Client):
    if args.rank < 0 or args.minimum_hit <= 0 or args.tokens <= args.minimum_hit or args.wait <= 0:
        raise ValueError("need rank >= 0, wait > 0 and 0 < minimum-hit < tokens")
    with (
        client_factory(base_url=args.backend, timeout=1800, trust_env=False) as backend,
        client_factory(base_url=args.router, timeout=1800, trust_env=False) as router,
    ):
        text = (
            uuid.uuid4().hex
            + "\n"
            + "Validate discovery and prefix routing on an idle replica. " * args.tokens
        )
        tokens = check(backend, "/tokenize", json={"model": args.model, "prompt": text}).json()["tokens"][
            : args.tokens
        ]
        if len(tokens) != args.tokens:
            raise RuntimeError("tokenized prompt is shorter than requested")
        body = {"model": args.model, "prompt": tokens, "max_tokens": 8, "temperature": 0}
        warm = check(
            backend, "/v1/completions", json=body, headers={"X-data-parallel-rank": str(args.rank)}
        ).json()
        result["warm_cached_tokens"] = cached_tokens(warm)
        if result["warm_cached_tokens"] != 0:
            raise RuntimeError("unique warm request was not cold; inspect tokenizer/nonce and DP pinning")
        deadline = time.monotonic() + args.wait
        while True:
            evidence = check(router, "/debug/lookup", json={"prompt": tokens}).json()
            result["lookup"] = evidence
            matches = evidence["matched_tokens"]
            if args.rank >= len(matches):
                raise ValueError("warm rank outside router worker count")
            if (
                evidence["affinity_enabled"]
                and evidence["metrics_fresh"]
                and matches[args.rank] >= args.minimum_hit
                and not any(evidence["queue_ms"])
            ):
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    "no verified warm prefix on an idle pool; inspect /status evidence diagnostics"
                )
            time.sleep(0.2)
        response = check(router, "/v1/completions", json=body)
        result["routed_rank"] = int(response.headers["X-KVCompass-DP-Rank"])
        result["request_id"] = response.headers.get("X-Request-Id")
        result["actual_cached_tokens"] = cached_tokens(response.json())
        if result["routed_rank"] != args.rank:
            raise RuntimeError("idle pool did not route to the sole warmed holder; inspect score log")
        if (
            type(result["actual_cached_tokens"]) is not int
            or result["actual_cached_tokens"] < args.minimum_hit
        ):
            raise RuntimeError("routed request did not report a real APC hit")
        result["passed"] = True
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="http://127.0.0.1:8811")
    parser.add_argument("--router", default="http://127.0.0.1:2410")
    parser.add_argument("--model", default="qwen3.8")
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=8193)
    parser.add_argument("--minimum-hit", type=int, default=640)
    parser.add_argument("--wait", type=float, default=30)
    parser.add_argument("--output", default="results/router_smoke.json")
    args = parser.parse_args()
    result = {"passed": False, "warm_rank": args.rank, "tokens": args.tokens}
    try:
        run(args, result)
    except (httpx.HTTPError, RuntimeError, ValueError, KeyError) as exc:
        result["error"] = str(exc)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
