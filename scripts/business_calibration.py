"""Calibrate one mode at a time. Use only the observed no-connector layout for local HBM."""

import argparse
import os
import signal
import sys
from pathlib import Path

from business_capacity import capture
from first_run_store_tiers import run, server
from store_media_check import seal_business_calibration
from store_reference import check_calibration, read_profile
from store_transport import scan_transport

from kvcompass_ascend.store_media import BUSINESS, LOCAL


def calibrate_local(work):
    work.mkdir(parents=True, exist_ok=False)
    model, dp = os.environ["SERVED_MODEL_NAME"], int(os.environ["DP_SIZE"])
    config, beta = work / "layout.json", work / "beta.json"
    with server("bootstrap", work, None, [], 1800, media=LOCAL) as (directory, _):
        capture(directory, dp)
        run(
            "configure_from_log.py",
            "--config",
            "configs/dp4_tp2.json",
            "--workers",
            dp,
            "--served-model",
            model,
            "--namespace",
            f"{model}:{LOCAL}:{work.name}:dp{dp}:0.30",
            "--log",
            directory / "vllm.log",
            "--output",
            config,
        )
        run(
            "calibrate_prefill.py",
            "--config",
            config,
            "--repeats",
            3,
            "--output",
            beta,
            "--measurements",
            work / "prefill.json",
        )
    run("configure_shared_beta.py", "--config", beta, "--output", work / "active.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--media", choices=BUSINESS, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    if args.media == LOCAL:
        calibrate_local(work)
    else:
        # Run in-process so SIGTERM unwinds the owned service context.
        import first_run_store_tiers

        first_run_store_tiers.main(["--media", args.media, "--work", str(work)])
    for phase in ["bootstrap"] if args.media == LOCAL else ["bootstrap", "measure"]:
        evidence, issues = scan_transport(work / phase / "vllm.log")
        if issues:
            raise RuntimeError(f"calibration transport failure in {phase}: {evidence}")
    check_calibration(read_profile(work / "bootstrap/vllm.log"), work / "active.json")
    seal_business_calibration(work, args.media)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
