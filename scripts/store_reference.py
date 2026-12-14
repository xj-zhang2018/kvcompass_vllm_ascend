"""Reproduce the performance-critical settings of a known good 0.30 offload service.

No command, model, plugin, file path or unrestricted configuration from a log is executed.
Only bounded literal tuning values for this single-host MTP stack are imported.
"""

import argparse
import ast
import json
import math
import os
import re
from pathlib import Path

from check_store_execution import _ANSI, _STARTUP_BYTES, _fields, read_execution

from kvcompass_ascend.config import Config
from kvcompass_ascend.layout import parse_layouts

RECEIPT = "execution-reference.json"
LIMITS = ("max_model_len", "max_num_batched_tokens", "max_num_seqs")
TOPOLOGY = ("tensor_parallel_size", "data_parallel_size", "data_parallel_size_local")
KEYS = {
    *LIMITS,
    *TOPOLOGY,
    "model",
    "device_ids",
    "served_model_name",
    "gpu_memory_utilization",
    "hf_overrides",
    "mm_processor_cache_gb",
    "additional_config",
    "speculative_config",
    "compilation_config",
    "quantization",
    "async_scheduling",
    "mamba_cache_mode",
    "enable_prefix_caching",
    "prefix_caching_hash_algo",
}
BLOCKS = re.compile(r"pool_worker\.py:\d+\]\s+num_blocks:\s*(\d+)\b")


def literal(value):
    if len(value) > 16384:
        raise ValueError("reference field too large")
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError, TypeError, RecursionError):
        raise ValueError("unrecognized reference field") from None


def positive(value):
    return type(value) is int and 0 < value <= 2**31 - 1


def rope_settings(overrides):
    if not overrides:
        return {}
    if set(overrides) != {"text_config"} or set(overrides["text_config"]) != {"rope_parameters"}:
        raise ValueError("only text_config.rope_parameters overrides are supported")
    rope = overrides["text_config"]["rope_parameters"]
    if not isinstance(rope, dict) or not set(rope) <= {
        "rope_type",
        "mrope_interleaved",
        "mrope_section",
        "rope_theta",
        "factor",
        "original_max_position_embeddings",
        "partial_rotary_factor",
    }:
        raise ValueError("unsupported RoPE settings")
    for name, value in rope.items():
        if name == "rope_type":
            ok = value in ("yarn", "default", "linear")
        elif name == "mrope_section":
            ok = isinstance(value, list) and all(positive(v) for v in value)
        elif name == "mrope_interleaved":
            ok = type(value) is bool
        else:
            ok = type(value) in (int, float) and math.isfinite(value) and value > 0
        if not ok:
            raise ValueError("invalid RoPE settings")
    return overrides


def business_profile():
    """The tested single-host launch. Only bootstrap may start without a prior log."""
    return dict(
        device_ids=list(range(8)),
        model="/softwarePlatform/models_directory/Qwen3.8-9B-Distill",
        served_model="qwen3.8",
        workers=4,
        tensor_parallel_size=2,
        runtime_limits=dict(max_model_len=262144, max_num_batched_tokens=4096, max_num_seqs=128),
        gpu_memory_utilization=0.9,
        mode="graph",
        speculative_config=dict(method="mtp", num_speculative_tokens=3, enforce_eager=True),
        compilation_config=dict(
            cudagraph_mode="FULL_DECODE_ONLY",
            cudagraph_capture_sizes=[
                1,
                4,
                8,
                12,
                16,
                24,
                32,
                48,
                56,
                64,
                72,
                84,
                96,
                108,
                112,
                128,
                160,
                172,
                196,
                200,
                212,
                232,
                272,
                288,
                312,
                328,
                344,
                360,
                384,
                400,
                416,
                432,
                448,
                480,
                512,
            ],
        ),
        mm_processor_cache_gb=0,
        additional_config={"enable_cpu_binding": True},
        hf_overrides={
            "text_config": {
                "rope_parameters": {
                    "mrope_interleaved": True,
                    "mrope_section": [11, 11, 10],
                    "rope_type": "yarn",
                    "rope_theta": 10000000,
                    "partial_rotary_factor": 0.25,
                    "factor": 4.0,
                    "original_max_position_embeddings": 262144,
                }
            }
        },
    )


def calibration_profile(profile, media):
    if media not in ("local-hbm", "host-shm", "host-shm-ssd") or os.getenv("KVCOMPASS_BUSINESS_ARGS") != "1":
        return profile
    return business_profile()


def local_run(path):
    manifest = Path(path).parent / "store-media.json"
    return manifest.exists() and json.loads(manifest.read_text()).get("mode") == "local-hbm"


def local_blocks(log, workers):
    """Inspect reports scheduler blocks. Native cache_config_info can use different units.

    Compare the raw per-rank gauge with a no-connector bootstrap before
    associating its observed layout with a native run. Never divide by DP.
    """
    from business_capacity import verify_capacity

    if log.name == "deploy.log":
        verify_capacity(log.parent, workers)
        log = log.parent.parent / "bootstrap/vllm.log"
    with log.open(encoding="utf-8", errors="replace") as stream:
        layouts = parse_layouts(stream.read(_STARTUP_BYTES), workers)
    if any(
        row.get("engine_state_offload") is not False or row.get("native_hbm") is not True
        for row in layouts.values()
    ):
        raise ValueError("need native HBM layouts from all ranks")
    return {row["capacity"]["num_blocks"] for row in layouts.values()}


def read_profile(path, *, local=False):
    path = Path(path)
    local = local or local_run(path)
    execution = read_execution(path)
    blocks, args = set(), None
    with Path(path).open("rb") as stream:
        while stream.tell() < _STARTUP_BYTES and (line := stream.readline(1 << 20)):
            if local and (
                b"AscendStoreConnector" in line
                or b"pool_worker.py:" in line
                or b"ock.mmc.local_service." in line
            ):
                raise ValueError("unexpected Store activity for local HBM")
            if b"non-default args:" in line:
                if local and _fields(
                    _ANSI.sub("", line.decode(errors="replace")).split("non-default args:", 1)[1],
                    {"kv_transfer_config"},
                ):
                    raise ValueError("unexpected transfer config in local HBM launch")
                fields = _fields(
                    _ANSI.sub("", line.decode(errors="replace")).split("non-default args:", 1)[1], KEYS
                )
                if args is not None and fields != args:
                    raise ValueError("multiple launches in reference log")
                args = fields
            if b"num_blocks:" in line and (
                match := BLOCKS.search(_ANSI.sub("", line.decode(errors="replace")))
            ):
                blocks.add(int(match[1]))
    if local and args:
        blocks = local_blocks(path, literal(args["data_parallel_size"]))
    if not args or len(blocks) != 1 or not positive(next(iter(blocks))):
        raise ValueError("need a complete single-launch AscendStore log with consistent worker block counts")
    compilation = _fields(args.pop("compilation_config", "{}"), {"cudagraph_capture_sizes"})
    settings = {k: literal(v) for k, v in args.items()}
    if not all(positive(settings.get(k)) for k in (*LIMITS, *TOPOLOGY)) or (
        settings["data_parallel_size_local"] != settings["data_parallel_size"]
        or settings.get("async_scheduling") is not True
        or settings.get("enable_prefix_caching") is not True
        or settings.get("mamba_cache_mode") != "align"
        or settings.get("quantization") is not None
        or settings.get("prefix_caching_hash_algo", "sha256") != "sha256"
    ):
        raise ValueError(
            "need single-host DP, async scheduling, prefix caching, align and matching model flags"
        )
    aliases = settings.get("served_model_name")
    if not isinstance(aliases, list) or len(aliases) != 1 or not re.fullmatch(r"[\w./-]+", aliases[0]):
        raise ValueError("need one served model name")
    gpu = settings.get("gpu_memory_utilization")
    if type(gpu) not in (int, float) or not 0 < gpu <= 1:
        raise ValueError("missing GPU memory utilization")
    spec = settings.get("speculative_config")
    if (
        not isinstance(spec, dict)
        or set(spec) != {"method", "num_speculative_tokens", "enforce_eager"}
        or spec.get("method") not in ("mtp", "qwen3_5_mtp")
        or not positive(spec.get("num_speculative_tokens"))
        or type(spec.get("enforce_eager")) is not bool
    ):
        raise ValueError("expected an explicit MTP method, token count and draft eager flag")
    graph = {}
    if not execution["enforce_eager"]:
        sizes = literal(compilation.get("cudagraph_capture_sizes", "None"))
        if (
            not isinstance(sizes, list)
            or not sizes
            or not all(positive(v) for v in sizes)
            or (sorted(set(sizes)) != sizes or not execution["cudagraph_mode"])
        ):
            raise ValueError("need an explicit graph mode and ordered capture sizes")
        graph = dict(cudagraph_mode=execution["cudagraph_mode"], cudagraph_capture_sizes=sizes)
    extra = settings.get("additional_config", {})
    if extra and (set(extra) != {"enable_cpu_binding"} or type(extra["enable_cpu_binding"]) is not bool):
        raise ValueError("unsupported additional_config in reference")
    mm = settings.get("mm_processor_cache_gb")
    if mm is not None and (type(mm) not in (int, float) or not math.isfinite(mm) or mm < 0):
        raise ValueError("invalid multimodal cache size")
    devices = settings.get("device_ids")
    if devices is not None and (
        not isinstance(devices, list)
        or any(type(v) is not int or v < 0 for v in devices)
        or len(set(devices)) != len(devices)
        or len(devices) != settings["data_parallel_size"] * settings["tensor_parallel_size"]
    ):
        raise ValueError("inconsistent device IDs in reference")
    return dict(
        device_ids=devices,
        model=settings["model"],
        served_model=aliases[0],
        workers=settings["data_parallel_size"],
        tensor_parallel_size=settings["tensor_parallel_size"],
        pool_blocks=next(iter(blocks)),
        runtime_limits={k: settings[k] for k in LIMITS},
        gpu_memory_utilization=gpu,
        mode=execution["mode"],
        speculative_config=spec,
        compilation_config=graph,
        additional_config=extra,
        mm_processor_cache_gb=mm,
        hf_overrides=rope_settings(settings.get("hf_overrides", {})),
    )


def compare(expected, actual):
    diff = [key for key, value in expected.items() if actual.get(key) != value]
    if diff:
        raise ValueError("store reference mismatch: " + ", ".join(diff))


def configure(profile, env):
    """Fill missing settings only. Reject conflicting inherited settings before spawning vLLM."""
    if os.path.abspath(env["MODEL_PATH"]) != os.path.abspath(profile["model"]):
        raise ValueError("MODEL_PATH differs from the reference model")
    for name in ("NUM_GPU_BLOCKS_OVERRIDE", "PREFIX_CACHE_RETENTION_INTERVAL", "QUANTIZATION"):
        if env.get(name):
            raise ValueError(f"remove conflicting {name} for the reference launch")
    required = dict(
        EXECUTION_MODE=profile["mode"],
        DP_SIZE=str(profile["workers"]),
        TP_SIZE=str(profile["tensor_parallel_size"]),
        SERVED_MODEL_NAME=profile["served_model"],
        GPU_MEMORY_UTILIZATION=str(profile["gpu_memory_utilization"]),
        PREFIX_CACHING_HASH_ALGO="sha256",
        SPECULATIVE_CONFIG=json.dumps(profile["speculative_config"]),
        COMPILATION_CONFIG=json.dumps(profile["compilation_config"]),
        **{k.upper(): str(v) for k, v in profile["runtime_limits"].items()},
    )
    if profile["device_ids"] is not None:
        required["DEVICE_IDS"] = ",".join(map(str, profile["device_ids"]))
    for name, value in required.items():
        current = env.get(name)
        if not current or current == value:
            continue
        if name in ("SPECULATIVE_CONFIG", "COMPILATION_CONFIG") and json.loads(current) == json.loads(value):
            continue
        raise ValueError(f"{name} differs from the reference launch")
    for name, value in required.items():
        if not env.get(name):
            env[name] = value
    flags = []
    for key in ("hf_overrides", "additional_config", "mm_processor_cache_gb"):
        if profile[key] is not None and profile[key] != {}:
            flags.extend(["--" + key.replace("_", "-"), json.dumps(profile[key])])
    return flags


def check_calibration(profile, path):
    cfg = Config.load(path)
    contract = cfg.engine_contract or {}
    expected = {k: profile[k] for k in ("workers", "tensor_parallel_size", "pool_blocks", "runtime_limits")}
    compare(expected, contract)
    # Capacity equality alone cannot establish execution parity.
    compare(profile, read_profile(Path(path).parent / "bootstrap" / "vllm.log"))


def verify_run(run, profile):
    log = Path(run) / "vllm.log"
    compare(profile, read_profile(log))
    execution = {
        "enforce_eager": profile["mode"] == "eager",
        "speculative_enforce_eager": profile["speculative_config"]["enforce_eager"],
        "num_speculative_tokens": profile["speculative_config"]["num_speculative_tokens"],
        "cudagraph_mode": profile["compilation_config"].get("cudagraph_mode", "NONE"),
    }
    with log.open(encoding="utf-8", errors="replace") as stream:
        layouts = parse_layouts(stream.read(_STARTUP_BYTES), profile["workers"])
    for rank, row in layouts.items():
        if row["capacity"]["num_blocks"] != profile["pool_blocks"]:
            raise ValueError(f"rank {rank} KV pool capacity differs from reference")
        compare(execution, row.get("execution") or {})
    result = dict(passed=True, ranks=sorted(layouts), pool_blocks=profile["pool_blocks"], **execution)
    (Path(run) / "execution-verified.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--compare", nargs="+", type=Path, default=[])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--check-env", action="store_true", help="reject inherited launch conflicts")
    args = parser.parse_args()
    profile = read_profile(args.reference)
    if args.check_env:
        configure(profile, dict(os.environ))
    if args.config:
        check_calibration(profile, args.config)
    for path in args.compare:
        compare(profile, read_profile(path))
    print(json.dumps({k: v for k, v in profile.items() if k != "model"}, indent=2))


if __name__ == "__main__":
    main()
