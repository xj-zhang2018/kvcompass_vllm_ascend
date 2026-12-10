"""Machine-readable readiness without a bootstrap inference request."""

import argparse
import json
import math
import os
import time
from pathlib import Path

from .config import Config, strict_json
from .engine_state import reported_contract_errors


def assess(status, *, expected_mode="active", expected_config=None, max_age_s=3, now=None):
    now = time.time() if now is None else now
    checks = dict(
        fresh=type(status.get("updated_at")) in (int, float) and 0 <= now - status["updated_at"] <= max_age_s,
        mode=status.get("mode") == expected_mode,
        runtime_ready=status.get("readiness", {}).get("ready") is True,
        not_closed=not status.get("closed", False),
        healthy=status.get("last_error") is None,
        config=expected_config is None or status.get("config_sha256") == expected_config.fingerprint(),
    )
    layout_errors = (
        reported_contract_errors(status) if checks["fresh"] and checks["config"] and checks["mode"] else []
    )
    if layout_errors:
        checks["layout_compatible"] = False
    if expected_mode == "active":
        checks["active_enabled"] = status.get("effective_active") is True
    if expected_config and expected_config.engine_state_enabled:
        checks["authoritative_state"] = status.get("engine_state_enabled") is True
        checks["storage_tiers"] = status.get("ssd_enabled", False) is expected_config.ssd_enabled
        checks["offload_scope"] = (
            status.get("engine_state_offload", False) is expected_config.engine_state_offload
        )
    if expected_config and expected_config.index_backend == "native":
        checks["native_loaded"] = status.get("index_backend", "").startswith("native-ludo")
        checks["membership_filter_matches"] = bool(
            status.get("index", {}).get("membership_filter", {}).get("bytes")
        ) == bool(expected_config.native_filter_bits)
    if os.name == "posix":
        pid = status.get("pid")
        checks["api_process_exists"] = type(pid) is int and Path(f"/proc/{pid}/stat").is_file()
        if checks["api_process_exists"]:
            try:
                fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
                boot = next(
                    int(line.split()[1])
                    for line in Path("/proc/stat").read_text().splitlines()
                    if line.startswith("btime ")
                )
                process_start = boot + int(fields[19]) / os.sysconf("SC_CLK_TCK")
                checks["same_api_epoch"] = status.get("started_at", 0) >= process_start - 1
            except (OSError, ValueError, IndexError, StopIteration):
                checks["same_api_epoch"] = False
    return dict(
        passed=all(checks.values()),
        layout_errors=layout_errors,
        checks=checks,
        disabled_reasons=status.get("readiness", {}).get("disabled_reasons", []),
        last_error=status.get("last_error"),
        mode=status.get("mode"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", required=True)
    parser.add_argument("--config")
    parser.add_argument("--mode", choices=("active", "shadow"), default="active")
    parser.add_argument("--timeout", type=float, default=60)
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or not 0 <= args.timeout <= 600:
        parser.error("timeout must be finite and within 0..600 seconds")
    cfg = Config.load(args.config) if args.config else None
    deadline = time.monotonic() + args.timeout
    while True:
        try:
            status = strict_json(Path(args.status).read_text(encoding="utf-8"))
            result = assess(status, expected_mode=args.mode, expected_config=cfg)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            result = dict(passed=False, error=type(exc).__name__ + ": " + str(exc))
        if result["passed"] or result.get("layout_errors") or time.monotonic() >= deadline:
            print(json.dumps(result, indent=2))
            raise SystemExit(0 if result["passed"] else 1)
        time.sleep(0.2)


if __name__ == "__main__":
    main()
