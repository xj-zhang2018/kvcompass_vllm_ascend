"""Native main startup contracts, without loading Torch or a device runtime."""

import importlib
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_inspection_scheduler_starts_without_external_compression_modules(monkeypatch):
    class NoCompressionImports:
        def find_spec(self, fullname, path=None, target=None):
            if "oscar" in fullname.lower():
                raise AssertionError("native startup requested an excluded module: " + fullname)

    monkeypatch.setattr(sys, "meta_path", [NoCompressionImports(), *sys.meta_path])
    for flag in (
        "KVCOMPASS_TRACE_CACHE_LOOKUPS",
        "KVCOMPASS_TRACE_CACHE_GROUPS",
        "KVCOMPASS_TRACE_CHECKPOINTS",
    ):
        monkeypatch.setenv(flag, "0")
    monkeypatch.setenv("KVCOMPASS_GLOBAL_DP_SIZE", "2")
    monkeypatch.setenv("KVCOMPASS_HYBRID_RETENTION", "observe")
    monkeypatch.setenv("KVCOMPASS_CACHE_REPLACEMENT", "native")
    monkeypatch.setenv("KVCOMPASS_ENGINE_STATE_ENABLED", "0")
    emitted = []

    class Pool:
        hash_block_size = 896
        num_gpu_blocks = 846
        free_block_queue = []

        def cache_full_blocks(self, *args, **kwargs):
            pass

        def emit_cached_block_events(self, *args, **kwargs):
            pass

    class NativeScheduler:
        def __init__(self):
            pool = Pool()
            spec = NS(
                block_size=896,
                page_size_bytes=917504,
                dtype="bfloat16",
                max_memory_usage_bytes=lambda config: 2 * 917504,
            )
            self.kv_cache_config = NS(
                kv_cache_groups=[NS(kv_cache_spec=spec, layer_names=["layer.attn"])],
                num_blocks=846,
            )
            self.parallel_config = NS(
                data_parallel_index=1, data_parallel_rank=0, data_parallel_size=1, tensor_parallel_size=4
            )
            self.cache_config = NS(mamba_cache_mode="align", enable_prefix_caching=True)
            self.scheduler_config = NS(max_num_batched_tokens=4096)
            self.kv_cache_manager = NS(
                block_pool=pool,
                coordinator=NS(
                    scheduler_block_size=896,
                    block_size=896,
                    single_type_managers=[],
                    kv_cache_config=self.kv_cache_config,
                ),
            )
            self.vllm_config = NS(model_config=NS(max_model_len=65536))

    modules = {
        "vllm.logger": dict(
            init_logger=lambda name: NS(info=lambda fmt, value: emitted.append((fmt, value)))
        ),
        "vllm.v1.core.sched.async_scheduler": dict(AsyncScheduler=NativeScheduler),
        "vllm.v1.kv_cache_interface": dict(get_kv_cache_spec_kind=lambda spec: "full_attention"),
        "vllm.v1.core.block_pool": {},
    }
    for name in modules:
        parts = name.split(".")
        for index in range(1, len(parts)):
            parent = ".".join(parts[:index])
            module = types.ModuleType(parent)
            module.__path__ = []
            monkeypatch.setitem(sys.modules, parent, module)
    for name, values in modules.items():
        module = types.ModuleType(name)
        module.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(sys.modules, "kvcompass_ascend.diagnostics", None)
    monkeypatch.delitem(sys.modules, "kvcompass_ascend.diagnostics")
    module = importlib.import_module("kvcompass_ascend.diagnostics")
    scheduler = module.InspectAsyncScheduler()
    assert scheduler.kv_cache_manager.block_pool._kvcompass_event_adapter_installed
    fmt, payload = emitted[-1]
    layout = json.loads(payload)
    assert fmt == "KVCOMPASS_LAYOUT %s" and layout["rank"] == 1
    assert layout["cache_geometry"]["hit_alignment_tokens"] == 896
    assert layout["capacity"]["available"] and layout["cache_replacement"]["policy"] == "native"
    assert "oscar" not in layout
    assert layout["dp_size"] == 1 and layout["dp_size_scope"] == "engine_process"
    assert layout["global_dp_size"] == 2 and layout["global_dp_size_source"] == "launcher_environment"


@pytest.fixture
def native_launcher(tmp_path):
    bash = shutil.which("bash")
    if os.name == "nt":
        candidate = Path(r"C:\Program Files\Git\bin\bash.exe")
        bash = str(candidate) if candidate.is_file() else bash
    if not bash:
        pytest.skip("Bash required for the actual launch-script contract")
    binary = tmp_path / "bin"
    binary.mkdir()
    fake = tmp_path / "capture_args.py"
    fake.write_text(
        "import json, os, sys\nprint(json.dumps(dict(args=sys.argv[1:], "
        "plugins=os.environ.get('VLLM_PLUGINS'), global_dp=os.environ.get('KVCOMPASS_GLOBAL_DP_SIZE'), "
        "visible=os.environ.get('ASCEND_RT_VISIBLE_DEVICES'), "
        "retired=os.environ.get('KVCOMPASS_OSCAR_ENABLED'))))\n",
        encoding="utf-8",
    )
    (binary / "python").write_text('#!/usr/bin/env bash\nexec "$TEST_PYTHON" "$@"\n', encoding="utf-8")
    (binary / "vllm").write_text(
        '#!/usr/bin/env bash\nif [[ "$*" == "serve --help=all" ]]; then\n'
        'printf "%s\\n" --kv-events-config --enable-prompt-tokens-details --mamba-cache-mode '
        "--scheduler-cls --profiler-config --quantization\n"
        'if [[ "${TEST_V023:-0}" == 0 ]]; then printf "%s\\n" --device-ids; fi\nexit 0\nfi\n'
        'exec "$TEST_PYTHON" "$TEST_CAPTURE" "$@"\n',
        encoding="utf-8",
    )
    for name in ("python", "vllm"):
        (binary / name).chmod(0o755)
    config = tmp_path / "routing.json"
    config.write_text("{}")
    bin_path = binary.as_posix()
    if os.name == "nt":
        bin_path = "/" + bin_path[0].lower() + bin_path[2:]  # Git Bash PATH uses /c/... rather than C:/...
    env = {key: value for key, value in os.environ.items() if not key.startswith("KVCOMPASS_")}
    env.update(
        TEST_PYTHON=Path(sys.executable).as_posix(),
        TEST_CAPTURE=fake.as_posix(),
        KVCOMPASS_TEST_BIN=bin_path,
        MSYS_NO_PATHCONV="1",
        MODEL_PATH="/probe/native-model",
        DP_SIZE="2",
        TP_SIZE="4",
        VLLM_PLUGINS="ascend,ascend_model",
        KVCOMPASS_INPROCESS_CONFIG=config.as_posix(),
        QUANTIZATION="",
        NUM_GPU_BLOCKS_OVERRIDE="",
        PREFIX_CACHE_RETENTION_INTERVAL="",
        EXECUTION_MODE="graph",
        COMPILATION_CONFIG="",
        MAX_MODEL_LEN="262144",
        MAX_NUM_BATCHED_TOKENS="4096",
        MAX_NUM_SEQS="128",
        GPU_MEMORY_UTILIZATION="0.9",
    )

    def launch(mode, **updates):
        script = "serve_backend.sh" if mode == "off" else f"serve_{mode}.sh"
        return subprocess.run(
            [bash, "-c", 'export PATH="$KVCOMPASS_TEST_BIN:$PATH"; exec bash scripts/' + script],
            cwd=ROOT,
            env=dict(env, **updates),
            capture_output=True,
            text=True,
        )

    return launch


@pytest.mark.parametrize("mode", ["off", "shadow", "active"])
def test_native_launch_keeps_original_model_and_plugins_with_profiling_off(native_launcher, mode):
    result = native_launcher(mode, QUANTIZATION="ascend")
    assert result.returncode == 0, result.stderr
    launch = json.loads(result.stdout)
    args, plugins = launch["args"], launch["plugins"].split(",")
    assert args[args.index("--tensor-parallel-size") + 1] == "4"
    assert args[args.index("--data-parallel-size") + 1] == "2"
    assert launch["global_dp"] == "2"
    assert args[args.index("--quantization") + 1] == "ascend"
    assert args[args.index("--scheduler-cls") + 1] == "kvcompass_ascend.diagnostics.InspectAsyncScheduler"
    assert "--profiler-config" not in args and "--mamba-ssm-cache-dtype" not in args
    assert set(plugins) == (
        {"ascend", "ascend_model", "kvcompass_inprocess"} if mode != "off" else {"ascend", "ascend_model"}
    )


def test_launcher_removes_retired_settings_preserves_native_plugins_and_exports_real_global_size(
    native_launcher,
):
    result = native_launcher(
        "active",
        VLLM_PLUGINS="ascend,kvcompass_oscar,ascend_model",
        KVCOMPASS_OSCAR_ENABLED="1",
        KVCOMPASS_GLOBAL_DP_SIZE="4",
    )
    assert result.returncode == 0, result.stderr
    launch = json.loads(result.stdout)
    assert set(launch["plugins"].split(",")) == {"ascend", "ascend_model", "kvcompass_inprocess"}
    assert launch["global_dp"] == "2" and launch["retired"] is None


@pytest.mark.parametrize("mode", ["off", "active"])
def test_v023_launch_maps_full_device_list_through_ascend_environment(native_launcher, mode):
    result = native_launcher(mode, TEST_V023="1", DEVICE_IDS="7,6,5,4,3,2,1,0")
    assert result.returncode == 0, result.stderr
    launch = json.loads(result.stdout)
    assert "--device-ids" not in launch["args"]
    assert launch["visible"] == "7,6,5,4,3,2,1,0"
    assert launch["global_dp"] == "2"


def test_optional_native_profiler_adds_only_its_plugin_and_preserves_space_in_path(native_launcher):
    result = native_launcher(
        "active", KVCOMPASS_BATCH_PROFILE="1", KVCOMPASS_NPU_PROFILE_DIR="profile with spaces"
    )
    assert result.returncode == 0, result.stderr
    launch = json.loads(result.stdout)
    profiler = json.loads(launch["args"][launch["args"].index("--profiler-config") + 1])
    assert profiler["torch_profiler_dir"] == "profile with spaces"
    assert set(launch["plugins"].split(",")) == {
        "ascend",
        "ascend_model",
        "kvcompass_inprocess",
        "kvcompass_batch_profile",
    }
    rejected = native_launcher("active", KVCOMPASS_BATCH_PROFILE="1", KVCOMPASS_NPU_PROFILE_DIR="")
    assert rejected.returncode != 0 and "requires KVCOMPASS_NPU_PROFILE_DIR" in rejected.stderr
