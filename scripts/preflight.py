"""Read-only evidence collection. Run inside the actual vLLM Linux environment."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import subprocess
from pathlib import Path

from kvcompass_ascend.cache_replacement import replacement_source_audit
from kvcompass_ascend.hybrid_retention import retention_source_audit


def package_record(name):
    try:
        dist = importlib.metadata.distribution(name)
        return {"version": dist.version, "location": str(dist.locate_file(""))}
    except importlib.metadata.PackageNotFoundError:
        return {"installed": False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/softwarePlatform/models_directory/qwen3.5-9b/")
    parser.add_argument("--output", default="results/preflight.json")
    parser.add_argument("--npu", action="store_true", help="also import torch_npu and query npu-smi")
    args = parser.parse_args()
    result = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "packages": {
            name: package_record(name)
            for name in ("vllm", "vllm-ascend", "torch", "torch-npu", "transformers", "triton-ascend")
        },
    }
    result["ascend_paths"] = {k: os.environ.get(k) for k in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME")}
    result["cann_version_files"] = {}
    toolkit = Path(
        os.environ.get("ASCEND_HOME_PATH")
        or os.environ.get("ASCEND_TOOLKIT_HOME")
        or "/usr/local/Ascend/ascend-toolkit/latest"
    )
    result["toolkit_root"] = str(toolkit.resolve())
    version_patterns = (
        "version.cfg",
        "ascend_toolkit_install.info",
        "*/ascend_toolkit_install.info",
        "*/version.info",
    )
    for pattern in version_patterns:
        for path in toolkit.glob(pattern):
            if path.is_file():
                result["cann_version_files"][str(path)] = path.read_text(errors="replace")[:16000]
    spec = importlib.util.find_spec("vllm")
    if spec and spec.origin:
        root = Path(spec.origin).parent
        result["retention_source_contract"] = retention_source_audit(root)
        result["replacement_source_contract"] = replacement_source_audit(root)
        source_checks = {
            "entrypoints/generate/base/serving.py": ["X-data-parallel-rank"],
            "entrypoints/openai/engine/serving.py": ["X-data-parallel-rank"],
            "distributed/kv_events.py": ["group_idx", "offset_endpoint_port", "END_SEQ"],
            "config/kv_events.py": ["replay_endpoint"],
            "v1/core/block_pool.py": ["BlockStored", "BlockRemoved", "group_idx"],
            "v1/kv_cache_interface.py": ["get_kv_cache_spec_kind", "MambaSpec", "UniformTypeKVCacheSpecs"],
        }
        result["source_checks"] = {}
        for relative, markers in source_checks.items():
            path = root / relative
            if path.exists():
                data = path.read_bytes()
                result["source_checks"][relative] = {
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "markers": {m: m in data.decode(errors="replace") for m in markers},
                }
            else:
                result["source_checks"][relative] = {"exists": False}
    model_config = Path(args.model) / "config.json"
    if model_config.exists():
        raw = json.loads(model_config.read_text())
        text = raw.get("text_config", raw)
        fields = (
            "model_type",
            "architectures",
            "layer_types",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "hidden_size",
            "torch_dtype",
            "dtype",
            "max_position_embeddings",
            "full_attention_interval",
            "linear_num_value_heads",
            "linear_num_key_heads",
            "linear_key_head_dim",
            "linear_value_head_dim",
            "linear_conv_kernel_dim",
            "mamba_ssm_dtype",
            "mtp_num_hidden_layers",
        )
        result["model"] = {k: text[k] for k in fields if k in text}
        result["model_container"] = {
            k: raw[k] for k in ("architectures", "model_type", "language_model_only") if k in raw
        }
        result["model_config_path"] = str(model_config.resolve())
        result["quantization_config"] = raw.get("quantization_config", text.get("quantization_config"))
        result["model_config_sha256"] = hashlib.sha256(model_config.read_bytes()).hexdigest()
    else:
        result["model"] = {"exists": False}
    if args.npu:
        try:
            import torch
            import torch_npu  # noqa: F401 -- registers the NPU backend

            result["npu"] = {"available": torch.npu.is_available(), "count": torch.npu.device_count()}
        except Exception as exc:
            result["npu"] = {"error": repr(exc)}
        try:
            query = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=20)
            result["npu_smi"] = {
                "exit_code": query.returncode,
                "stdout": query.stdout,
                "stderr": query.stderr,
            }
        except (OSError, subprocess.TimeoutExpired) as exc:
            result["npu_smi"] = {"error": repr(exc)}
    result["notes"] = [
        "devkit source version is not proof of installed CANN runtime version",
        "the vLLM Ascend 0.23.0 Dockerfile targets CANN toolkit 9.1.0 and torch-npu 2.10.0.post4",
        "source directory names and component version.cmake do not prove the complete installed CANN version",
        "cache group IDs/modes and block sizes must come from runtime KVCacheConfig/startup logs",
        "torch +cpu is expected with torch_npu; it does not imply CPU inference",
    ]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(str(output.resolve()))


if __name__ == "__main__":
    main()
