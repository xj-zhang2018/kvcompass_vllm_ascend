"""Report current A3 versus a verified pure-native A0, separately for every metric."""

import argparse
import json
import math
from pathlib import Path
from urllib.parse import urlsplit

from analyze_router_log import benchmark_discovery_delta
from benchmark import percentile
from benefit_protocol import common_options, core_freeze, validate_options
from compare_trials import compare
from p1_diagnostics import load_json, require

from kvcompass_ascend.native_build import save_progress


def latency_windows(records):
    windows = {}
    for row in records:
        bucket = int(row["planned_offset_s"] // 120)
        windows.setdefault(bucket, []).append(row)
    return [
        {
            "arrival_start_s": bucket * 120,
            "requests": len(rows),
            "failures": sum(bool(r["failed"]) for r in rows),
            "ttft_p50_ms": percentile([r["ttft_ms"] for r in rows if not r["failed"]], 0.5),
            "ttft_p99_ms": percentile([r["ttft_ms"] for r in rows if not r["failed"]], 0.99),
            "actual_zero_cache_successes": sum(not r["failed"] and r.get("cached_tokens") == 0 for r in rows),
            "cached_tokens": sum(r.get("cached_tokens") or 0 for r in rows if not r["failed"]),
        }
        for bucket, rows in sorted(windows.items())
    ]


def report(manifest, root):
    protocol = manifest.get("protocol") or {}
    require(
        protocol.get("revision") == "benefit-v064",
        "use a new benefit protocol; historical R4 data are not contemporary controls",
    )
    require(
        protocol.get("core_freeze_sha256") == core_freeze(verify_current=False),
        "implementation freeze differs",
    )
    require(
        isinstance(protocol.get("max_pair_gap_s"), (int, float))
        and math.isfinite(protocol["max_pair_gap_s"])
        and protocol["max_pair_gap_s"] > 0,
        "invalid pair window",
    )
    groups = {}
    trials = []
    installed = None
    for entry in manifest["trials"]:
        require(entry["arm"] in ("A0", "A3"), "this report compares A0/A3 only")
        summary, launch = (load_json(root / entry[key]) for key in ("summary", "launch"))
        endpoint = urlsplit(summary["url"])
        require(
            endpoint.scheme == "http"
            and endpoint.hostname in ("127.0.0.1", "localhost", "::1")
            and endpoint.port == manifest["conditions"].get("api_port", 2411)
            and endpoint.path in ("", "/"),
            "all clients must directly use the recorded local inference port",
        )
        if installed is None:
            installed = launch.get("installed_versions")
        require(installed == launch.get("installed_versions"), "backend packages changed across trials")
        require(
            launch.get("passed") and launch.get("arm") == entry["arm"], "missing arm-specific launch evidence"
        )
        validate_options(launch["options"], launch["environment"], manifest["conditions"], entry["arm"])
        require(
            launch.get("core_freeze_sha256") == protocol["core_freeze_sha256"], "trial implementation changed"
        )
        require(launch["identity"]["epoch"] == entry["backend_epoch"], "epoch and observed process differ")
        require(
            summary.get("started_at_unix", 0) > 0
            and summary.get("finished_at_unix", 0) >= summary["started_at_unix"],
            "need measured trial timestamps",
        )
        require(
            summary.get("usage_coverage") == summary.get("cache_feedback_coverage") == 1,
            "actual usage/cache feedback missing from successful requests",
        )
        require(
            all(
                isinstance(summary.get("slo", {}).get(k), (int, float))
                and math.isfinite(summary["slo"][k])
                and summary["slo"][k] > 0
                for k in ("ttft_ms", "e2e_ms")
            ),
            "SLO thresholds missing",
        )
        warm = load_json(root / entry["warmup"])
        require(all(f.get("complete_stream") is True for f in warm["families"]), "warmup stream incomplete")
        records = [
            json.loads(line) for line in (root / entry["records"]).read_text().splitlines() if line.strip()
        ]
        require(
            len(records) == summary["requests"]
            and {r["request"] for r in records} == set(range(summary["requests"]))
            and sum(bool(r["failed"]) for r in records) == summary["failures"],
            "client outcome records incomplete",
        )
        if entry["arm"] == "A0":
            after = load_json(root / entry["launch_after"])
            require(
                after.get("passed")
                and after["identity"] == launch["identity"]
                and after["options"] == launch["options"]
                and after["environment"] == launch["environment"]
                and launch["captured_at_unix"] <= summary["started_at_unix"]
                and after["captured_at_unix"] >= summary["finished_at_unix"],
                "baseline live launch interval is not verified",
            )
        else:
            require(
                all(
                    str(summary[k].get("pid")) == entry["backend_epoch"].split(":", 1)[0]
                    for k in ("router_status_before", "router_status_after")
                ),
                "candidate status and launch PID differ",
            )
            require(
                all(
                    summary[k]["discovery"].get("metadata_expiration") == "verified_stream_inactivity"
                    for k in ("router_status_before", "router_status_after")
                ),
                "candidate lease fix not loaded",
            )
            require(
                benchmark_discovery_delta(summary)["counter_delta"].get("metadata_ttl_clear", 0) == 0,
                "candidate cleared metadata during measurement",
            )
        key = (summary["seed"], summary["requested_rate"])
        groups.setdefault(key, {})[entry["arm"]] = (summary, launch)
        trials.append(
            {
                "arm": entry["arm"],
                "seed": key[0],
                "rate": key[1],
                "requests": summary["requests"],
                "failures": summary["failures"],
                "ttft_p50_ms": summary["ttft_p50_ms"],
                "ttft_p95_ms": summary["ttft_p95_ms"],
                "ttft_p99_ms": summary["ttft_p99_ms"],
                "e2e_p99_ms": summary["e2e_p99_ms"],
                "completion_tokens": summary.get("completion_tokens"),
                "cached_tokens": summary["cached_tokens"],
                "client_queue_p99_ms": summary["client_queue_p99_ms"],
                "arrival_windows_120s": latency_windows(records),
                "slo": summary.get("slo"),
            }
        )
    orders = []
    for pair in groups.values():
        require(set(pair) == {"A0", "A3"}, "incomplete pair")
        (a, al), (b, bl) = pair["A0"], pair["A3"]
        require(
            abs(a["started_at_unix"] - b["started_at_unix"]) <= protocol["max_pair_gap_s"],
            "pair is outside the predeclared time window; rerun instead of relabeling old data",
        )
        require(common_options(al) == common_options(bl), "actual common launch options differ")
        require(al["installed_versions"] == bl["installed_versions"], "installed backend versions differ")
        require(
            a["finished_at_unix"] <= b["started_at_unix"] or b["finished_at_unix"] <= a["started_at_unix"],
            "arms overlap; isolate each backend trial",
        )
        require(
            a.get("concurrency") == b.get("concurrency") and a.get("timeout_s") == b.get("timeout_s"),
            "client execution settings differ",
        )
        orders.append("A0_then_A3" if a["started_at_unix"] < b["started_at_unix"] else "A3_then_A0")
    comparisons = compare(manifest, root, "A0", "A3")
    for group in comparisons["rates"].values():
        for name, metric in group["metrics"].items():
            delta, ci = metric["mean_change_pct"], metric["seed_bootstrap_95pct_ci"]
            favorable = (lambda v: v > 0) if name.startswith("slo.") else (lambda v: v < 0)
            if delta is None:
                verdict = "unavailable"
            elif ci is None:
                verdict = "single_or_few_seed_direction_only"
            elif ci[0] <= 0 <= ci[1]:
                verdict = "uncertain"
            elif all(favorable(v) for v in ci):
                verdict = "improvement_signal"
            else:
                verdict = "regression_signal"
            metric["assessment"] = verdict
    return {
        "comparisons": comparisons,
        "trial_metrics": trials,
        "arm_orders": orders,
        "counterbalanced_orders_present": len(set(orders)) > 1,
        "overall_net_benefit": (
            "assess per metric and workload; a TTFT improvement can coexist with E2E regression"
        ),
        "capacity_gain_demonstrated": False,
        "scope": (
            "One pair gives current-workload direction only. At least five independent seed pairs are "
            "needed for the reported descriptive bootstrap CI; also counterbalance order and use enough "
            "requests. Goodput near offered rate is not maximum sustainable SLO throughput. Failures and "
            "output work must be read alongside successful-request latency. Arrival windows can expose "
            "initial replication effects versus later behavior; they are not independent repeats."
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    path = Path(args.manifest)
    result = report(load_json(path), path.parent)
    save_progress(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
