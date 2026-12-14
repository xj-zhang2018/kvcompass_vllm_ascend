"""Calibrate one isolated vLLM-Ascend 0.30 service and its MemCache pool before enabling routing."""

import argparse
import math
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
from benchmark import local_status
from calibrate_store_tiers import measurement_epoch
from store_calibration_lookahead import fixture_guard, prepare_lookahead
from store_calibration_pool import StorePool

from kvcompass_ascend.config import Config
from kvcompass_ascend.engine_state import LayoutContractMismatch
from kvcompass_ascend.layout import parse_layouts
from kvcompass_ascend.store_media import LOCAL, SHM, SHM_FULL

SCRIPTS = Path(__file__).resolve().parent
API = "http://127.0.0.1:8811"


def script(name, *args):
    return [sys.executable, str(SCRIPTS / name), *map(str, args)]


def run(name, *args):
    subprocess.run(script(name, *args), check=True)


@contextmanager
def server(phase, work, cfg_path, extra, timeout, *, media=None):
    directory = work / phase
    directory.mkdir()
    log = directory / "vllm.log"
    cmd = script("serve_store_tiers.py", phase, "--run", directory)
    if media:
        cmd.extend(["--media", media])
    if cfg_path:
        cmd += ["--config", str(cfg_path)]
    with log.open("w") as output, httpx.Client(base_url=API, timeout=3, trust_env=False) as client:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", 8811))
        print(f"{phase}: {log}", flush=True)
        proc = subprocess.Popen(cmd + extra, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"{phase} exited with {proc.returncode}; see {log}")
                try:
                    if client.get("/health").is_success:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError(f"{phase} startup timed out; see {log}")
            reference = os.getenv("KVCOMPASS_STORE_REFERENCE_LOG")
            if reference or (media and os.getenv("KVCOMPASS_BUSINESS_ARGS") == "1"):
                from store_reference import compare, read_profile, verify_run

                profile = read_profile(reference) if reference else {}
                if media and os.getenv("KVCOMPASS_BUSINESS_ARGS") == "1":
                    from store_reference import calibration_profile

                    profile = calibration_profile(profile, media)
                if media:
                    # Keep all v3 launch parameters. Only the measured number of
                    # available KV blocks may differ when the connector changes.
                    actual = read_profile(log, local=media == LOCAL)
                    compare(dict(profile, pool_blocks=actual["pool_blocks"]), actual)
                    profile = actual
                    if cfg_path:
                        compare(read_profile(work / "bootstrap/vllm.log", local=media == LOCAL), actual)
                    if media in (SHM, SHM_FULL):
                        from prepare_store_media import read_allocations
                        from store_media_check import current

                        physical = current(media)
                        if read_allocations(log) != (physical["hbm_bytes"], physical["dram_bytes"]):
                            raise ValueError("runtime allocations differ from the host_shm calibration pool")
                verify_run(directory, profile)
            yield directory, client
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def reset_local(client):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        response = client.post(
            "/reset_prefix_cache",
            params={"reset_running_requests": "false", "reset_external": "false"},
            timeout=60,
        )
        response.raise_for_status()
        if response.json().get("success") is True:
            return
        time.sleep(1)
    raise RuntimeError("local HBM reset did not finish on the dedicated calibration service")


def wait_for_measurement(status, cfg, rank, old_generation=-1, timeout=60):
    # A native HBM reset can temporarily invalidate the API subscriber's snapshot.
    deadline = time.monotonic() + timeout
    while True:
        try:
            epoch = measurement_epoch(status, cfg)
            if local_status(status)["discovery"]["ranks"][rank]["recovery_generation"] > old_generation:
                return epoch
            raise ValueError("waiting for the local reset to reach the API subscriber")
        except LayoutContractMismatch:
            raise
        except (OSError, ValueError, RuntimeError) as exc:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"measurement state did not recover: {exc}") from exc
            time.sleep(0.25)


def collect(
    work, directory, client, cfg_path, lengths, tail, rank, repeats, *, startup_timeout=60, media=None
):
    if media not in (None, SHM, SHM_FULL):
        raise ValueError("unsupported reload calibration mode")
    scope = ["--media", media] if media else []
    tool = "calibrate_store_tiers.py"
    cfg = Config.load(cfg_path)
    status = directory / "status.json"
    wait_for_measurement(status, cfg, rank, timeout=startup_timeout)
    for length in lengths:
        for rep in range(repeats):
            pair = f"{length}-{rep}"
            tokens, manifest = work / f"{pair}.tokens.json", work / f"{pair}.keys.json"
            run(
                tool,
                "prompt",
                "--config",
                cfg_path,
                "--hit-tokens",
                length,
                "--tail-tokens",
                tail,
                "--output",
                tokens,
            )
            fixture = [
                "--config",
                cfg_path,
                "--prompt-tokens",
                tokens,
                "--rank",
                rank,
                "--manifest",
                manifest,
            ]
            run("store_calibration_pool.py", "seed", *fixture, "--hit-tokens", length)
            tiers = ["dram", "ssd"] if rep % 2 == 0 else ["ssd", "dram"]
            if media == SHM:
                # The seed is already in DRAM. Do not request SSD prefetch/eviction
                # on a pool with storage disabled. Every sample checks each shard.
                tiers = ["dram"]
            for tier in ["hbm", *tiers]:
                prepare_lookahead(cfg_path, tokens, manifest, rank, length)
                old_generation = -1
                if tier != "hbm":
                    old_generation = local_status(status)["discovery"]["ranks"][rank]["recovery_generation"]
                    reset_local(client)
                    if media != SHM:
                        run("store_calibration_pool.py", "place", "--tier", tier, "--manifest", manifest)
                wait_for_measurement(status, cfg, rank, old_generation)
                run(
                    tool,
                    "sample",
                    *scope,
                    *fixture,
                    "--tier",
                    tier,
                    "--hit-tokens",
                    length,
                    "--pair",
                    pair,
                    "--samples",
                    work / "samples.jsonl",
                    "--journal",
                    directory / "journal.jsonl",
                )
    run(tool, "fit", *scope, "--samples", work / "samples.jsonl", "--output", work / "reload.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--media", choices=(SHM, SHM_FULL), help="measure host_shm with or without SSD")
    parser.add_argument("--work", type=Path, required=True, help="new directory for this isolated experiment")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--lengths", help="comma-separated reusable lengths aligned to the observed store geometry"
    )
    parser.add_argument("--startup-timeout", type=int, default=1800)
    args, extra = parser.parse_known_args(argv)
    if extra and extra[0] != "--":
        parser.error("pass extra vllm arguments after --")
    if (
        args.media
        and not os.getenv("KVCOMPASS_STORE_REFERENCE_LOG")
        and (os.getenv("KVCOMPASS_BUSINESS_ARGS") != "1" or extra)
    ):
        parser.error("host_shm calibration requires KVCOMPASS_STORE_REFERENCE_LOG")
    if reference := os.getenv("KVCOMPASS_STORE_REFERENCE_LOG"):
        from store_reference import configure, read_profile

        if extra[1:]:
            parser.error("do not override vLLM parameters when matching a reference log")
        configure(read_profile(reference), os.environ)
    dp = int(os.environ.get("DP_SIZE", "4"))
    model = os.environ.get("SERVED_MODEL_NAME", Config().served_model)
    if not 0 <= args.rank < dp or args.repeats < 3 or args.startup_timeout <= 0:
        parser.error("need a valid DP rank, at least three repeats, and a positive startup timeout")
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    os.environ["MMC_LOCAL_CONFIG_PATH"] = str(Path(os.environ["MMC_LOCAL_CONFIG_PATH"]).resolve(strict=True))
    os.environ["MMC_META_CONFIG_PATH"] = str(Path(os.environ["MMC_META_CONFIG_PATH"]).resolve(strict=True))
    namespace = f"{model}:{work.name}:dp{dp}:0.30"
    if args.media:
        from store_media_check import current

        current(args.media)
        namespace = f"{model}:{args.media}:{work.name}:dp{dp}:0.30"
    with StorePool() as pool:
        pool.counters()
    config, calibrated, measured = work / "layout.json", work / "beta.json", work / "measure.json"
    base = SCRIPTS.parent / "configs/dp4_tp2.json"
    log = work / "bootstrap/vllm.log"
    with server("bootstrap", work, None, extra, args.startup_timeout, media=args.media):
        run(
            "configure_from_log.py",
            "--store-measurement",
            "--config",
            base,
            "--log",
            log,
            "--workers",
            dp,
            "--served-model",
            model,
            "--namespace",
            namespace,
            "--output",
            config,
        )
        layout = parse_layouts(log.read_text(), dp)[args.rank]
        align = math.lcm(
            layout["cache_transfer_granularity"],
            layout["cache_geometry"]["hit_alignment_tokens"],
            *(group["block_size"] for group in layout["groups"]),
        )
        unit = max(align, math.ceil(1024 / align) * align)
        lengths = [int(v) for v in args.lengths.split(",")] if args.lengths else [unit, 2 * unit, 4 * unit]
        tail = max(fixture_guard(layout) + 1, layout.get("store_checkpoint_split", {}).get("tail_tokens", 1))
        maximum = layout["runtime_limits"]["max_model_len"]
        if (
            tail < 1
            or len(set(lengths)) < 2
            or len(set(lengths)) != len(lengths)
            or any(n <= 0 or n % align or n + tail + 1 > maximum for n in lengths)
        ):
            raise ValueError(f"choose at least two distinct multiples of {align} below model limit {maximum}")
        run(
            "calibrate_prefill.py",
            "--config",
            config,
            "--lengths",
            ",".join(map(str, lengths)),
            "--repeats",
            args.repeats,
            "--output",
            calibrated,
            "--measurements",
            work / "prefill.json",
        )
        run("configure_shared_beta.py", "--config", calibrated, "--output", measured)
    with server("measure", work, measured, extra, args.startup_timeout, media=args.media) as (
        directory,
        client,
    ):
        collect(
            work,
            directory,
            client,
            measured,
            lengths,
            tail,
            args.rank,
            args.repeats,
            startup_timeout=args.startup_timeout,
            media=args.media,
        )
    run(
        "configure_from_log.py",
        "--config",
        measured,
        "--log",
        log,
        "--store-costs",
        work / "reload.json",
        "--output",
        work / "active.json",
    )
    print(f"Ready for active routing: {work / 'active.json'}", flush=True)


if __name__ == "__main__":
    # A terminating supervisor must also unwind the calibration server context.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
