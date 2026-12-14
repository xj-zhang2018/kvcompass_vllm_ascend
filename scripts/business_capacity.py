"""Native KV capacity proof for 0.30 without an AscendStore worker."""

from pathlib import Path

import httpx
from prometheus_client.parser import text_string_to_metric_families

CAPACITY = "cache-capacity.prom"


def capacity(text, workers):
    values = {}
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if sample.name != "vllm:cache_config_info":
                continue
            labels = sample.labels
            rank = int(labels["engine"])
            count = int(labels["num_gpu_blocks"])
            if (
                rank in values
                or count <= 0
                or sample.value != 1
                or (
                    labels.get("enable_prefix_caching") != "True"
                    or labels.get("mamba_cache_mode") != "align"
                    or labels.get("num_gpu_blocks_override", "None") != "None"
                )
            ):
                raise ValueError("invalid or duplicate local cache metric")
            values[rank] = (count, int(labels["block_size"]), labels["cache_dtype"])
    if set(values) != set(range(workers)) or len(set(values.values())) != 1:
        raise ValueError("missing or unequal per-engine local cache capacity")
    return values


def capture(run, workers):
    """Read configuration gauges only. Never infer request counts from them."""
    path = Path(run) / CAPACITY
    if not path.exists():
        response = httpx.get("http://127.0.0.1:8811/metrics", trust_env=False, timeout=15)
        response.raise_for_status()
        text = "".join(
            line + "\n" for line in response.text.splitlines() if line.startswith("vllm:cache_config_info{")
        )
        capacity(text, workers)
        with path.open("x") as stream:
            stream.write(text)


def verify_capacity(run, workers):
    reference = capacity((run.parent / "bootstrap" / CAPACITY).read_text(), workers)
    for name in [CAPACITY, "metrics.before.prom", "metrics.after.prom"]:
        path = run / name
        if name == CAPACITY or path.exists():
            if capacity(path.read_text(), workers) != reference:
                raise ValueError("native per-engine capacity differs from the local HBM calibration")
