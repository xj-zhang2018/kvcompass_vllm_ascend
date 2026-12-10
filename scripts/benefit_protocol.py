"""Read-only launch evidence and a fixed implementation for A0/A3 comparisons."""

import hashlib
import importlib.metadata
import json
import time
from pathlib import Path

from p1_diagnostics import backend_identity, require

ROOT = Path(__file__).resolve().parents[1]
VALUE_FLAGS = (
    "--served-model-name",
    "--port",
    "--api-server-count",
    "--distributed-executor-backend",
    "--data-parallel-size",
    "--data-parallel-size-local",
    "--tensor-parallel-size",
    "--device-ids",
    "--max-model-len",
    "--max-num-batched-tokens",
    "--max-num-seqs",
    "--gpu-memory-utilization",
    "--mamba-cache-mode",
    "--generation-config",
    "--scheduler-cls",
)
BOOL_FLAGS = (
    "--enable-prefix-caching",
    "--enable-prompt-tokens-details",
    "--async-scheduling",
    "--enforce-eager",
)


def core_freeze(*, verify_current=True, path="evidence/benefit_core_freeze_v063.json"):
    frozen = json.loads((ROOT / path).read_text())
    if verify_current:
        for name, expected in frozen["files"].items():
            require(
                hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected,
                "core differs from the selected frozen implementation; start a new experiment",
            )
    return hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()


def argument(args, flag):
    values = []
    for i, item in enumerate(args):
        if item == flag:
            require(i + 1 < len(args), "missing value for a serving option")
            values.append(args[i + 1])
        elif item.startswith(flag + "="):
            values.append(item[len(flag) + 1 :])
    require(len(values) <= 1, "duplicate serving option cannot be audited")
    return values[0] if values else None


def safe_options(args):
    # Never return raw argv/environ: other serving options can contain credentials.
    options = {key: argument(args, key) for key in VALUE_FLAGS}
    options.update({key: key in args for key in BOOL_FLAGS})
    options["model_path"] = args[args.index("serve") + 1]
    graph = argument(args, "--compilation-config")
    parsed = json.loads(graph) if graph else {}
    options["graph"] = {key: parsed.get(key) for key in ("cudagraph_mode", "cudagraph_capture_sizes")}
    events = argument(args, "--kv-events-config")
    parsed = json.loads(events) if events else None
    options["kv_events"] = (
        {key: parsed.get(key) for key in ("enable_kv_cache_events", "publisher", "topic")}
        if parsed is not None
        else None
    )
    return options


def validate_options(options, env, conditions, arm):
    expected = {
        "--served-model-name": conditions["served_model"],
        "--port": str(conditions.get("api_port", 2411)),
        "--api-server-count": str(conditions["api_servers"]),
        "--distributed-executor-backend": "mp",
        "--data-parallel-size": str(conditions["dp"]),
        "--data-parallel-size-local": str(conditions["dp"]),
        "--tensor-parallel-size": str(conditions["tp"]),
        "--device-ids": "0,1,2,3,4,5,6,7",
        "--max-model-len": str(conditions["max_model_len"]),
        "--max-num-batched-tokens": str(conditions["max_num_batched_tokens"]),
        "--max-num-seqs": str(conditions["max_num_seqs"]),
        "--mamba-cache-mode": conditions["mamba_cache_mode"],
        "--generation-config": "vllm",
        "--enable-prefix-caching": conditions["prefix_caching"],
        "--enable-prompt-tokens-details": True,
        "--async-scheduling": conditions["async_scheduling"],
    }
    require(
        all(options.get(k) == v for k, v in expected.items()),
        "actual serving options differ from common conditions",
    )
    require(options["model_path"].rstrip("/") == conditions["model_path"].rstrip("/"), "model path differs")
    require(
        float(options["--gpu-memory-utilization"]) == conditions["gpu_memory_utilization"],
        "memory utilization differs",
    )
    require(
        not options["--enforce-eager"]
        and options["graph"]
        == {
            "cudagraph_mode": conditions["graph_mode"],
            "cudagraph_capture_sizes": conditions["graph_capture_sizes"],
        },
        "graph execution differs",
    )
    if arm == "A0":
        require(
            env.get("KVCOMPASS_INPROCESS_MODE", "off") == "off"
            and env.get("KVCOMPASS_OBSERVE_EVENTS") == "0",
            "A0 requires mode=off and OBSERVE_EVENTS=0",
        )
        require(
            options["--scheduler-cls"] is None and options["kv_events"] is None,
            "A0 still has custom scheduler or event instrumentation",
        )
    else:
        require(
            arm == "A3"
            and env.get("KVCOMPASS_INPROCESS_MODE") == "active"
            and env.get("KVCOMPASS_OBSERVE_EVENTS") == "1",
            "A3 requires active observation",
        )
        require(
            options["--scheduler-cls"] == "kvcompass_ascend.diagnostics.InspectAsyncScheduler"
            and options["kv_events"]
            == {"enable_kv_cache_events": True, "publisher": "zmq", "topic": "kvcompass"},
            "A3 observation options differ",
        )


def capture(pid, arm, conditions, proc_root="/proc", *, freeze_path="evidence/benefit_core_freeze_v063.json"):
    original_pid, launch_pid = pid, None
    root = Path(proc_root)
    for _ in range(12):
        raw = (root / str(pid) / "cmdline").read_bytes()
        args = [v.decode() for v in raw.split(b"\0") if v]
        if "serve" in args and argument(args, "--data-parallel-size") is not None:
            launch_pid = pid
            break
        fields = (root / str(pid) / "stat").read_text().rpartition(")")[2].split()
        parent = int(fields[1])
        require(parent > 0 and parent != pid, "cannot find the serving ancestor in this PID namespace")
        pid = parent
    require(launch_pid is not None, "serving ancestor not found")
    # Select only two nonsensitive environment values; never persist the full block.
    env = {}
    for field in (root / str(original_pid) / "environ").read_bytes().split(b"\0"):
        key, _, value = field.partition(b"=")
        if key in (b"KVCOMPASS_INPROCESS_MODE", b"KVCOMPASS_OBSERVE_EVENTS"):
            env[key.decode()] = value.decode()
    options = safe_options(args)
    validate_options(options, env, conditions, arm)
    versions = {}
    for name in ("vllm", "vllm-ascend", "torch", "torch-npu"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    require(all(versions.values()), "run capture in the same installed backend environment")
    return {
        "passed": True,
        "arm": arm,
        "captured_at_unix": time.time(),
        "identity": backend_identity(original_pid, root),
        "launch_pid": launch_pid,
        "options": options,
        "environment": env,
        "installed_versions": versions,
        "core_freeze_sha256": core_freeze(path=freeze_path),
        "scope": (
            "Same-container /proc evidence; weights revision, CANN and full EngineCore restart "
            "remain operator conditions"
        ),
    }


def common_options(evidence):
    return {k: v for k, v in evidence["options"].items() if k not in ("--scheduler-cls", "kv_events")}
