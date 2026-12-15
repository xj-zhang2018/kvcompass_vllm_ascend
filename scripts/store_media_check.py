"""Check an already configured MemCache pool, never mutate the pool or backend."""

import argparse
import ast
import importlib.util
import json
import os
from pathlib import Path

from prepare_store_media import _digest, read_allocations
from store_reference import RECEIPT, compare, read_profile

from kvcompass_ascend.config import Config
from kvcompass_ascend.store_media import (
    BUSINESS,
    DRAM_16,
    FULL,
    LOCAL,
    REDUCED,
    SHM,
    SHM_FULL,
    pool_config,
    validate_business_fields,
)

MANIFEST = "store-media.json"
# Fixed v3 experiment profile. Never resize a pool or rewrite a server config.
V3_DRAM_BYTES = DRAM_16
LOCAL_CONFIG = "/usr/local/memcache_hybrid/latest/config/mmc-local.conf"
BACKEND = Path("distributed/kv_transfer/kv_pool/ascend_store/backend/memcache_backend.py")


def installed_backend():
    spec = importlib.util.find_spec("vllm_ascend")
    paths = list(spec.submodule_search_locations or ()) if spec else []
    if len(paths) != 1:
        raise ValueError("cannot identify a unique vllm_ascend package")
    return Path(paths[0]) / BACKEND


def allocation_medium(path):
    """Check the 0.30 batch_alloc setting as a deployment fingerprint.

    Non-layerwise put uses batch_put_from_layers. This value cannot establish
    where MemCache actually placed a key or whether its RDMA write succeeded.
    """
    tree = ast.parse(path.read_bytes())
    calls = [
        call
        for cls in tree.body
        if isinstance(cls, ast.ClassDef) and cls.name == "MemcacheBackend"
        for method in cls.body
        if isinstance(method, ast.FunctionDef) and method.name == "batch_alloc"
        for call in ast.walk(method)
        if isinstance(call, ast.Call) and ast.unparse(call.func) == "self.store.batch_alloc"
    ]
    if len(calls) == 1 and len(calls[0].args) == 4 and not calls[0].keywords:
        keys, sizes, medium, lease = calls[0].args
        if (
            isinstance(medium, ast.Constant)
            and type(medium.value) is int
            and [ast.unparse(n) for n in (keys, sizes, lease)] == ["keys", "sizes", "lease_ttl_ms"]
        ):
            return medium.value
    raise ValueError("cannot verify MemcacheBackend.batch_alloc media in vLLM-Ascend 0.30")


def check_v3_dram(fields):
    # HBM-only has no DRAM by definition. Keep historical logs readable and
    # validate the experiment at launch, verification and pair comparison.
    if fields["mode"] not in ("hbm", LOCAL) and fields["dram_bytes"] != V3_DRAM_BYTES:
        raise ValueError(
            f"v3 {fields['mode']} requires 16 GiB DRAM, got {fields['dram_bytes']} bytes. "
            "No configuration has been changed."
        )


def current(mode):
    fields = pool_config(os.getenv("MMC_LOCAL_CONFIG_PATH", LOCAL_CONFIG), mode)
    check_v3_dram(fields)
    if mode != LOCAL and allocation_medium(installed_backend()) != fields["media"]:
        raise ValueError(f"MemcacheBackend.batch_alloc must use media={fields['media']} for {mode}")
    return fields


CALIBRATION = "business-calibration.json"


def calibration_manifest(work, fields):
    validate_business_fields(fields)
    mode = fields["mode"]
    cfg = Config.load(work / "active.json")
    contract = cfg.engine_contract or {}
    if (
        not cfg.affinity_enabled
        or not cfg.engine_state_enabled
        or cfg.engine_state_offload != (mode != LOCAL)
        or cfg.cpu_enabled != (mode != LOCAL)
        or cfg.ssd_enabled != (mode != LOCAL)
        or bool(contract.get("native_hbm")) != (mode == LOCAL)
        or not cfg.namespace.startswith(f"{cfg.served_model}:{mode}:")
    ):
        raise ValueError("wrong business calibration or layout")
    files = ["active.json", "bootstrap/vllm.log", "prefill.json", "bootstrap/store-media.json"]
    bootstrap = json.loads((work / "bootstrap/store-media.json").read_text())
    if bootstrap != dict(fields, arm="bootstrap"):
        raise ValueError("business bootstrap is not from this physical mode")
    if mode in (SHM, SHM_FULL):
        files.extend(["measure.json", "samples.jsonl", "reload.json"])
        from calibrate_store_tiers import fit

        reload = json.loads((work / "reload.json").read_text())
        # A receipt must bind the price and its source to real request pairs.
        # JSON round-trip normalizes the integer length keys to strings.
        rows = (
            json.loads(line) for line in (work / "samples.jsonl").read_text().splitlines() if line.strip()
        )
        replay = json.loads(json.dumps(fit(rows, media=mode), allow_nan=False))
        if reload != replay:
            raise ValueError("host_shm price report differs from the recorded measurement pairs")
        if (
            reload.get("store_media_mode") != mode
            or (mode == SHM and reload.get("ssd_calibrated") is not False)
            or (
                mode == SHM_FULL
                and (
                    reload.get("ssd_calibrated") is not True
                    or reload.get("ssd_gamma_ms_per_token") != cfg.ssd_gamma_ms_per_token
                )
            )
            or reload.get("store_media_config_sha256") != fields["config_sha256"]
            or reload.get("gamma_ms_per_token") != cfg.gamma_ms_per_token
            or reload.get("config_sha256") != Config.load(work / "measure.json").fingerprint()
        ):
            raise ValueError("missing host_shm DRAM calibration or wrong pool")
    else:
        files.append("bootstrap/cache-capacity.prom")
    return dict(schema=1, physical=fields, files={name: _digest(work / name) for name in files})


def verify_business_calibration(work, fields):
    work = Path(work)
    actual = calibration_manifest(work, fields)
    if json.loads((work / CALIBRATION).read_text()) != actual:
        raise ValueError("business calibration changed, keep calibrations isolated")


def seal_business_calibration(work, mode):
    record = calibration_manifest(work, current(mode))
    with (work / CALIBRATION).open("x") as stream:
        json.dump(record, stream, indent=2)


def prepare(run, mode, offonly):
    fields = current(mode)
    if mode in BUSINESS:
        verify_business_calibration(run.parent, fields)
    # A per-mode offonly reference may have a different local KV block count.
    # Never borrow the *physical* allocation from a three-tier bootstrap.
    if not offonly and (run.parent / "media-reference.json").is_file():
        reference = run.parent / "bootstrap/vllm.log"
        if read_allocations(reference) != (fields["hbm_bytes"], fields["dram_bytes"]):
            raise ValueError("same-mode offonly reference has different MemCache allocations")
    info = dict(fields, arm="offonly" if offonly else "adaptive")
    with (run / MANIFEST).open("x", encoding="utf-8") as stream:
        json.dump(info, stream, indent=2)
    return info


def verify(run, *, offonly=False, status=None):
    info = json.loads((run / MANIFEST).read_text())
    mode = info["mode"]
    expected = current(mode)
    if info != dict(expected, arm="offonly" if offonly else "adaptive"):
        raise ValueError("pool settings, batch_alloc media or requested arm changed")
    if mode in BUSINESS:
        verify_business_calibration(run.parent, expected)
    if mode == LOCAL:
        from business_capacity import capture

        capture(run, json.loads((run / RECEIPT).read_text())["workers"])
    verify_logs(run, info, offonly=offonly)
    if not offonly:
        if status is None:
            status = json.loads((run / "status.json").read_text())
        if status.get("store_media_mode", FULL) != mode or (
            mode in REDUCED and status.get("store_media_config_sha256") != info["config_sha256"]
        ):
            raise ValueError("runtime routing mode differs from physical pool")
    return info


def verify_logs(run, info, *, offonly=False):
    """Repeat the runtime checks from the evidence archive without a live server."""
    log = run / ("deploy.log" if offonly else "vllm.log")
    if info["mode"] == LOCAL:
        from business_capacity import verify_capacity

        verify_capacity(run, json.loads((run / RECEIPT).read_text())["workers"])
    elif read_allocations(log) != (info["hbm_bytes"], info["dram_bytes"]):
        raise ValueError("runtime MemCache HBM/DRAM allocations differ from requested mode")
    if offonly:
        if (run / "status.json").exists() or (run / "journal.jsonl").exists():
            raise ValueError("unexpected router artifacts in pure offload run")
        with log.open(encoding="utf-8", errors="replace") as stream:
            if any(
                "KVCOMPASS_LAYOUT " in line or "kvcompass_ascend.diagnostics.Inspect" in line
                for line in stream
            ):
                raise ValueError("unexpected scheduler in pure offload run")
        actual = read_profile(log)
        reference = json.loads((run / RECEIPT).read_text())
        if not isinstance(reference, dict) or reference.keys() != actual.keys():
            raise ValueError("incomplete pure offload execution reference")
        if info["mode"] in BUSINESS:
            compare(reference, actual)
        else:
            compare(dict(reference, pool_blocks=actual["pool_blocks"]), actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "prepare", "verify"))
    parser.add_argument("--run", type=Path)
    parser.add_argument("--media", choices=(*REDUCED, FULL))
    parser.add_argument("--offonly", action="store_true")
    args = parser.parse_args()
    try:
        if args.action == "inspect":
            if not args.media or args.run or args.offonly:
                parser.error("use inspect --media MODE")
            info = current(args.media)
        elif not args.run:
            parser.error("--run is required to prepare or verify a run")
        elif args.action == "prepare":
            if not args.media:
                parser.error("--media is required to prepare a run")
            info = prepare(args.run, args.media, args.offonly)
        else:
            info = verify(args.run, offonly=args.offonly)
            if args.media and info["mode"] != args.media:
                parser.error("requested mode differs from the verified receipt")
        print(json.dumps(info))
    except (ValueError, OSError, KeyError, SyntaxError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
