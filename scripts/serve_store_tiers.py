"""Launch vLLM-Ascend 0.30 with AscendStore on HTTP 8811, from first calibration to active routing."""

import argparse
import json
import os
import tempfile
from pathlib import Path

from kvcompass_ascend.config import Config
from kvcompass_ascend.store_load import STORE_MODES
from kvcompass_ascend.store_media import (
    BUSINESS,
    DIGEST_ENV,
    FULL,
    LEGACY,
    LOCAL,
    MODE_ENV,
    REDUCED,
    SHM,
    SHM_FULL,
)


def _isolate_compile_cache(env, run, media, arm):
    """Give one vllm serve process tree a fresh cache, including retries of the same arm."""
    # vLLM derives torch_compile_cache (including AOT) from VLLM_CACHE_ROOT.
    # AscendCompiler.load follows saved artifact paths, so never seed from a
    # previous run. An explicit cache_dir would bypass this isolation.
    compilation = json.loads(env.get("COMPILATION_CONFIG") or "{}")
    if compilation.get("cache_dir") or compilation.get("local_cache_dir"):
        raise ValueError("business launches require default compilation cache paths")
    parent = env.pop("KVCOMPASS_TRIAL_COMPILE_DIR", None)
    if parent is not None and not parent.strip():
        raise ValueError("empty KVCOMPASS_TRIAL_COMPILE_DIR")
    # The matrix owns the temporary parent until all children exit. When
    # launched directly, keep artifacts with this run instead of deleting
    # anything while EngineCore workers might still be using them.
    base = Path(parent).resolve(strict=True) if parent is not None else run
    root = tempfile.mkdtemp(prefix="vllm-cache.", dir=base)
    env.pop("VLLM_COMPILE_CACHE_DIR", None)
    env["VLLM_CACHE_ROOT"] = root
    # Both control and adaptive logs are archived. Record the launch setting,
    # not a claim that a particular graph was compiled or a cache hit occurred.
    record = dict(mode=media, arm=arm, VLLM_CACHE_ROOT=root, temporary_parent=parent is not None)
    print("VLLM_CACHE_ISOLATION " + json.dumps(record), flush=True)


def launch(phase, path, run, *, media=None, offonly=False):
    env = dict(os.environ)
    # An inherited experiment must never change a regular three-tier launch.
    env.pop(MODE_ENV, None)
    env.pop(DIGEST_ENV, None)
    local = media == LOCAL
    if (media or offonly) and (
        media not in (*REDUCED, FULL)
        or (phase != "active" and (offonly or media not in BUSINESS or (local and phase != "bootstrap")))
    ):
        raise ValueError("select a verified physical mode for active trials only")
    cfg = Config.load(path) if path else Config()
    if phase != "bootstrap":
        for name in BUSINESS:
            if (media == name) != cfg.namespace.startswith(f"{cfg.served_model}:{name}:"):
                raise ValueError("business configuration and selected media differ")
        if not path or not cfg.affinity_enabled or cfg.engine_state_offload == local:
            raise ValueError("supply the configuration from the current model's offload calibration")
        if (
            cfg.ssd_enabled != (phase == "active" and not local)
            or cfg.upstream.rstrip("/") != "http://127.0.0.1:8811"
        ):
            raise ValueError("phase, storage tier flags and inference URL must match the configuration")
        if cfg.engine_contract is None:
            raise ValueError("use the configuration bound to the observed EngineCore layouts")
    dp = int(env.get("DP_SIZE", cfg.workers))
    contract_tp = (cfg.engine_contract or {}).get("tensor_parallel_size")
    tp = int(env.get("TP_SIZE", contract_tp or 2))
    if path and (dp != cfg.workers or (contract_tp and tp != contract_tp)):
        raise ValueError("parallel topology differs from the bound configuration")
    # AscendStore uses the requested directory basename as part of its key namespace.
    model = Path(os.path.abspath(env["MODEL_PATH"]))
    if not model.is_dir():
        raise ValueError(f"model directory not found: {model}")
    if local:
        for key in ("MMC_LOCAL_CONFIG_PATH", "MMC_META_CONFIG_PATH", "KV_TRANSFER_CONFIG"):
            env.pop(key, None)
    else:
        for name in ("MMC_LOCAL_CONFIG_PATH", "MMC_META_CONFIG_PATH"):
            env[name] = str(Path(env[name]).resolve(strict=True))
        transfer = json.loads(env.get("KV_TRANSFER_CONFIG") or "{}")
        transfer.update(kv_connector="AscendStoreConnector", kv_role="kv_both")
        extra = transfer.setdefault("kv_connector_extra_config", {})
        extra.update(backend="memcache", load_async=True, use_layerwise=False)
        extra.setdefault("lookup_rpc_port", "0")
    mode = "off" if phase == "bootstrap" else "active"
    routing = env.get("KVCOMPASS_STORE_ROUTING", "adaptive") if phase == "active" else "baseline"
    if routing not in STORE_MODES:
        raise ValueError(f"KVCOMPASS_STORE_ROUTING must be one of {STORE_MODES}")
    alias = env.get("SERVED_MODEL_NAME", cfg.served_model)
    if path and alias != cfg.served_model:
        raise ValueError("SERVED_MODEL_NAME differs from the calibrated configuration")
    run = Path(run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    env.update(
        MODEL_PATH=str(model),
        SERVED_MODEL_NAME=alias,
        DP_SIZE=str(dp),
        TP_SIZE=str(tp),
        DEVICE_IDS=env.get("DEVICE_IDS")
        or env.get("ASCEND_RT_VISIBLE_DEVICES")
        or ",".join(map(str, range(dp * tp))),
        KVCOMPASS_API_HOST="0.0.0.0" if phase == "active" else "127.0.0.1",
        VLLM_SERVER_DEV_MODE="1" if phase == "measure" else "0",
        KVCOMPASS_OBSERVE_EVENTS="1",
        KVCOMPASS_ENGINE_STATE_ENABLED="1",
        KVCOMPASS_ENGINE_STATE_OFFLOAD="1",
        KVCOMPASS_ENGINE_STATE_LOCAL_EVENTS="1",
        KVCOMPASS_CALIBRATION_KEYS="1",
        KVCOMPASS_ENGINE_STATE_BASE_PORT=str(cfg.engine_state_base_port),
        KVCOMPASS_SSD_ENABLED="0" if phase == "measure" else "1",
        KVCOMPASS_STORE_ROUTING=routing,
        KVCOMPASS_ACTIVE_PASSTHROUGH="1" if phase == "measure" else "0",
        KVCOMPASS_CACHE_REPLACEMENT="native",
        KVCOMPASS_HYBRID_RETENTION="observe",
        KVCOMPASS_PREFIX_LEARNING="off",
        KVCOMPASS_PREFIX_LEARNING_ALIGNMENT="0",
        KVCOMPASS_PREFIX_AUDIT_ALIGNMENT="0",
        KVCOMPASS_INPROCESS_MODE=mode,
        KVCOMPASS_INPROCESS_LOG=str(run / "journal.jsonl"),
        KVCOMPASS_INPROCESS_STATUS=str(run / "status.json"),
        KVCOMPASS_ACTIVE_DISABLE_FILE=str(run / "active.disable"),
        KVCOMPASS_RECOVERY_REQUEST_FILE=str(run / "recovery"),
        VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES="0",
        KVCOMPASS_KV_EVENTS_CONFIG=json.dumps(dict(enable_kv_cache_events=False, publisher="null")),
    )
    if local:
        env.update(
            KVCOMPASS_ENGINE_STATE_OFFLOAD="0", KVCOMPASS_SSD_ENABLED="0", KVCOMPASS_CALIBRATION_KEYS="0"
        )
    else:
        env["KV_TRANSFER_CONFIG"] = json.dumps(transfer)
    if media:
        from store_media_check import MANIFEST, current, verify_business_calibration

        if phase != "active":
            with (run / MANIFEST).open("x") as output:
                json.dump(dict(current(media), arm=phase), output)
        elif media in BUSINESS:
            verify_business_calibration(run.parent, current(media))

        receipt = json.loads((run / MANIFEST).read_text())
        if receipt != dict(
            current(media), arm=("offonly" if offonly else "adaptive") if phase == "active" else phase
        ):
            raise ValueError("store media preflight receipt changed")
        if phase == "active" and not offonly and routing != "adaptive":
            raise ValueError("explicit media trials require adaptive routing")
        if media in BUSINESS:
            _isolate_compile_cache(env, run, media, receipt["arm"])
        if offonly:
            # Same connector, same graph and MTP settings. No KVCompass
            # routing, Inspect scheduler, EngineState or KV event injection.
            for key in list(env):
                if key.startswith("KVCOMPASS_") and key != "KVCOMPASS_API_HOST":
                    del env[key]
            env.update(
                KVCOMPASS_INPROCESS_MODE="off",
                KVCOMPASS_OBSERVE_EVENTS="0",
                KVCOMPASS_ENGINE_STATE_ENABLED="0",
            )
            return env
        if media in REDUCED:
            env[MODE_ENV] = media
            env[DIGEST_ENV] = receipt["config_sha256"]
    if path:
        env["KVCOMPASS_INPROCESS_CONFIG"] = str(Path(path).resolve())
    if mode == "active" and "VLLM_PLUGINS" in env:
        plugins = list(filter(None, env["VLLM_PLUGINS"].split(",")))
        if "kvcompass_inprocess" not in plugins:
            env["VLLM_PLUGINS"] = ",".join([*plugins, "kvcompass_inprocess"])
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("bootstrap", "measure", "active"))
    parser.add_argument("--config")
    parser.add_argument("--media", choices=(*REDUCED, FULL))
    parser.add_argument("--offonly", action="store_true")
    parser.add_argument("--run", required=True)
    args, extra = parser.parse_known_args()
    if args.media in LEGACY:
        parser.error("legacy pool HBM modes are offline-only; use local-hbm or host-shm")
    if extra and extra[0] != "--":
        parser.error("pass additional vllm arguments after --")
    if args.phase == "bootstrap" and args.config:
        parser.error("bootstrap discovers the layout without a router config")
    reference = os.getenv("KVCOMPASS_STORE_REFERENCE_LOG")
    business = (
        args.phase != "active" and args.media in BUSINESS and os.getenv("KVCOMPASS_BUSINESS_ARGS") == "1"
    )
    if reference or business:
        from store_reference import RECEIPT, check_calibration, configure, read_profile

        if extra[1:]:
            parser.error("do not override vLLM parameters when matching a reference log")
        profile = read_profile(reference) if reference else {}
        if args.phase != "active" and args.media in BUSINESS:
            from store_reference import calibration_profile

            profile = calibration_profile(profile, args.media)
        if args.media in (SHM, SHM_FULL) and args.phase == "measure":
            from store_reference import compare

            observed = read_profile(Path(args.config).parent / "bootstrap/vllm.log")
            compare(dict(profile, pool_blocks=observed["pool_blocks"]), observed)
            profile = observed
        if args.config:
            check_calibration(profile, args.config)
        extra = ["--", *configure(profile, os.environ)]
    if (args.media or args.offonly) and not (reference or business):
        parser.error("explicit media trials require a verified v3 execution reference")
    env = launch(args.phase, args.config, args.run, media=args.media, offonly=args.offonly)
    if reference:
        (Path(args.run) / RECEIPT).write_text(json.dumps(profile, indent=2))
    hash_algo = env.get("PREFIX_CACHING_HASH_ALGO", "sha256")
    if hash_algo not in ("sha256", "sha256_cbor"):
        parser.error("tier discovery requires sha256 or sha256_cbor")
    reserved = {
        "--host",
        "--port",
        "--kv-transfer-config",
        "--kv-events-config",
        "--scheduler-cls",
        "--prefix-caching-hash-algo",
        "--served-model-name",
        "--data-parallel-size",
        "--data-parallel-size-local",
        "--tensor-parallel-size",
        "--api-server-count",
        "--device-ids",
    }
    if any(arg.split("=", 1)[0] in reserved for arg in extra[1:]):
        parser.error(
            "configure the inference endpoint, topology and KV connector through the launch settings"
        )
    backend = Path(__file__).with_name("serve_backend.sh")
    os.execvpe("bash", ["bash", str(backend), "--prefix-caching-hash-algo", hash_algo, *extra[1:]], env)


if __name__ == "__main__":
    main()
