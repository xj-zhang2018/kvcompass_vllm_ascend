"""Estimate beta from idle, cold, streamed TTFT. Does not calibrate a batched queue model."""

import argparse
import json
import statistics
import time
import uuid
from importlib import metadata
from pathlib import Path

import httpx

from kvcompass_ascend.config import Config
from kvcompass_ascend.index import token_bytes
from kvcompass_ascend.service import ResponseObserver


def calibration_prompt(client, model, length):
    """Render a short, unique seed; repeat valid token IDs up to the exact request length."""
    if length <= 0:
        raise ValueError("calibration length must be positive")
    response = client.post(
        "/tokenize",
        json={
            "model": model,
            "prompt": uuid.uuid4().hex + "\nCalibrate KV cache reuse.",
            "add_special_tokens": False,
        },
    )
    response.raise_for_status()
    seed = response.json()["tokens"]
    if not isinstance(seed, list) or not seed:
        raise ValueError("tokenizer returned no calibration token IDs")
    token_bytes(seed)
    repeats, tail = divmod(length, len(seed))
    return seed * repeats + seed[:tail]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dp4_tp2_affinity.json")
    parser.add_argument("--lengths", default="512,1024,2048,4096,8192")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", default="configs/dp4_tp2_calibrated.json")
    parser.add_argument("--measurements", default="results/prefill_calibration.json")
    args = parser.parse_args()
    lengths = list(map(int, args.lengths.split(",")))
    if args.repeats < 1 or len(set(lengths)) < 2 or min(lengths) <= 0:
        parser.error("need positive repeats and at least two distinct positive prompt lengths")
    cfg = Config.load(args.config)
    try:
        vllm_version = metadata.version("vllm").split("+", 1)[0]
    except metadata.PackageNotFoundError:
        vllm_version = None
    measurements = []
    with httpx.Client(base_url=cfg.upstream, timeout=cfg.request_timeout_s, trust_env=False) as client:
        for rank in range(cfg.workers):
            points = []
            for length in lengths:
                samples = []
                for _ in range(args.repeats):
                    tokens = calibration_prompt(client, cfg.served_model, length)
                    observer = ResponseObserver()
                    start = time.perf_counter()
                    with client.stream(
                        "POST",
                        "/v1/completions",
                        headers={"X-data-parallel-rank": str(rank)},
                        json={
                            "model": cfg.served_model,
                            "prompt": tokens,
                            "max_tokens": 1,
                            "temperature": 0,
                            "stream": True,
                            "stream_options": {"include_usage": True},
                        },
                    ) as response:
                        response.raise_for_status()
                        for chunk in response.iter_bytes():
                            observer.feed(chunk)
                    # v0.23 omits the details object when the count is zero.
                    implicit_zero = (
                        vllm_version == "0.23.0"
                        and observer.cached is None
                        and observer.usage is not None
                        and observer.usage.get("prompt_tokens_details") is None
                        and observer.usage.get("prompt_tokens") == length
                        and observer.usage.get("completion_tokens") == 1
                    )
                    if (
                        observer.first_token_at is None
                        or observer.error
                        or not (observer.cached == 0 or implicit_zero)
                    ):
                        raise RuntimeError("need generated token and confirmed cold cache (cached_tokens=0)")
                    elapsed = (observer.first_token_at - start) * 1000
                    samples.append(elapsed)
                    measurements.append({"rank": rank, "tokens": len(tokens), "ttft_ms": elapsed})
                points.append((length, statistics.median(samples)))
            x_mean = statistics.mean(p[0] for p in points)
            y_mean = statistics.mean(p[1] for p in points)
            numerator = sum((x - x_mean) * (y - y_mean) for x, y in points)
            denominator = sum((x - x_mean) ** 2 for x, _ in points)
            slope = numerator / denominator if denominator else 0
            if slope <= 0:
                raise RuntimeError("nonpositive prefill slope: stabilize idle environment and sample again")
            cfg.beta_ms_per_token[rank] = slope
    cfg.validate()
    Path(args.output).write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    output = Path(args.measurements)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(measurements, indent=2), encoding="utf-8")
    print(json.dumps({"config": args.output, "beta_ms_per_token": cfg.beta_ms_per_token}))


if __name__ == "__main__":
    main()
