"""Read-only, pasteable checks for one fixed-output AISBench trial (including its warmup)."""

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

from audit_store_routing import aisbench_evidence, assess, is_count
from prometheus_client.parser import text_string_to_metric_families
from store_reference import read_profile

_COUNTERS = {
    "request_success_total",
    "generation_tokens_total",
    "num_preemptions_total",
    "prefix_cache_queries_total",
    "prefix_cache_hits_total",
    "external_prefix_cache_hits_total",
    "request_prefill_kv_computed_tokens_sum",
}


def snapshot(path):
    values = {}
    for family in text_string_to_metric_families(path.read_text(encoding="utf-8")):
        for sample in family.samples:
            name = sample.name.removeprefix("vllm:")
            if not sample.name.startswith("vllm:") or name not in _COUNTERS:
                continue
            key = name, tuple(sorted(sample.labels.items()))
            if key in values or not float(sample.value).is_integer() or sample.value < 0:
                raise ValueError("invalid counter")
            values[key] = int(sample.value)
    return values


def server(run, workers, expected, tokens, lines, issues):
    before, after = (snapshot(run / f"metrics.{phase}.prom") for phase in ("before", "after"))
    if before.keys() != after.keys():
        raise ValueError("counter set changed")
    values = Counter()
    for (name, labels), value in after.items():
        delta = value - before[name, labels]
        if delta < 0:
            raise ValueError("counter reset")
        tags = dict(labels)
        name = tags["finished_reason"] if name == "request_success_total" else name
        values[name, int(tags["engine"])] += delta

    def total(name):
        ranks = {rank for key, rank in values if key == name}
        if ranks != set(range(workers)):
            raise ValueError("missing rank")
        return sum(values[name, rank] for rank in ranks)

    generated = total("generation_tokens_total")
    length, errors, aborts = total("length"), total("error"), total("abort")
    preemptions = total("num_preemptions_total")
    lines.append(
        f"含预热　定长完成 {length}/{expected}，输出 {generated}/{expected * tokens}，"
        f"error {errors}，abort {aborts}，抢占 {preemptions}"
    )
    if (
        errors
        or aborts
        or length != expected
        or any(v for (k, _), v in values.items() if k not in _COUNTERS | {"length"})
    ):
        issues.append("服务端存在异常结束或请求数不符")
    if generated != expected * tokens or any(
        values["generation_tokens_total", r] != tokens * values["length", r] for r in range(workers)
    ):
        issues.append("服务端输出量不符")

    prompt = total("prefix_cache_queries_total")
    local = total("prefix_cache_hits_total")
    external = total("external_prefix_cache_hits_total")
    computed = total("request_prefill_kv_computed_tokens_sum")
    if not prompt or prompt != local + external + computed:
        issues.append("服务端命中与重算计数不相符")
    if prompt:
        lines.append(
            f"含预热　输入 {prompt}，HBM {local / prompt:.2%}，外池 {external / prompt:.2%}，"
            f"合计 {(local + external) / prompt:.2%}，重算 {computed}"
        )


def client(run, expected, tokens, lines, issues):
    text = (run / "aisbench.stdout.log").read_text(encoding="utf-8", errors="replace")
    window = aisbench_evidence(text)
    with (run / "result.rows.csv").open(encoding="utf-8", newline="") as stream:
        (row,) = [r for r in csv.reader(stream) if r]
    # AISBench stream CSV has no header. Verify its columns against the original table.
    table = {}
    for line in text.splitlines():
        cells = [x.strip() for x in re.split("[│|]", line)]
        if len(cells) > 4 and cells[2] == "total":
            table[cells[1]] = cells[3:-1]
    ttft, p90, tpot, throughput = (float(row[i]) for i in (9, 10, 11, 14))
    p99 = float(table["TTFT"][6].split()[0])
    if any(not math.isfinite(v) or v <= 0 or v == 99999 for v in (ttft, p90, p99, tpot, throughput)):
        issues.append("客户端性能指标无效")
    if (
        window["business_count"] != expected
        or int(row[5]) <= 0
        or int(row[5]) != int(table["Max Concurrency"][0])
        or float(row[4]) != expected
        or float(row[3]) != tokens
        or int(table["Total Generated Tokens"][0]) != expected * tokens
        or any(float(v) != tokens for v in table["OutputTokens"][:3])
    ):
        issues.append("客户端请求数或逐条输出长度不符")
    if any(
        float(table[name][idx].split()[0]) != value
        for name, idx, value in (
            ("TTFT", 0, ttft),
            ("TTFT", 5, p90),
            ("TPOT", 0, tpot),
            ("Output Token Throughput", 0, throughput),
        )
    ):
        issues.append("结果行与 AISBench 日志不符")
    lines.append(
        f"业务 {window['business_count']}/{expected}，预热 {window['warmup_count']}，"
        f"并发 {int(row[5])}，目标输出 {tokens}"
    )
    lines.append(
        f"TTFT 均值/P90/P99 {ttft:g}/{p90:g}/{p99:g} ms，TPOT {tpot:g} ms，吞吐 {throughput:.2f} tok/s"
    )
    return window, int(row[5])


def load(run, name):
    return json.loads((run / name).read_text(encoding="utf-8"))


def execution(run, offonly, lines, issues):
    log = run / ("deploy.log" if offonly else "vllm.log")
    with log.open(encoding="utf-8", errors="replace") as stream:
        if any(
            "due to KV load failure" in line or "Failed to get " in line and "keys out of" in line
            for line in stream
        ):
            issues.append("KV 回载失败")
    profile = read_profile(log)
    spec = profile["speculative_config"]
    graph = profile["compilation_config"].get("cudagraph_mode", "NONE")
    workers = profile["workers"]
    lines.append(
        f"DP{workers} TP{profile['tensor_parallel_size']}，{graph}，"
        f"MTP{spec['num_speculative_tokens']} 草稿 eager={spec['enforce_eager']}，"
        f"每卡 KV 块 {profile['pool_blocks']}"
    )
    if not offonly:
        verified = load(run, "execution-verified.json")
        if (
            profile != load(run, "execution-reference.json")
            or verified.get("passed") is not True
            or verified["ranks"] != list(range(workers))
            or verified["pool_blocks"] != profile["pool_blocks"]
            or verified["enforce_eager"] != (profile["mode"] == "eager")
            or verified["cudagraph_mode"] != graph
            or verified["speculative_enforce_eager"] != spec["enforce_eager"]
            or verified["num_speculative_tokens"] != spec["num_speculative_tokens"]
        ):
            issues.append("实际执行配置与启动验收不符")
    return workers


def routing(run, window, expected, tokens, concurrency, lines, issues):
    status = load(run, "status.json")
    if (
        status["mode"] != "active"
        or status["effective_active"] is not True
        or status["readiness"]["ready"] is not True
        or status["shared_store_verified"] is not True
    ):
        issues.append("服务未保持 active 或共享池验证失败")
    with (run / "journal.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    # No service probes or pinned traffic in this protocol. Audit the entire epoch again.
    report = assess(rows, status, tokens, expected, aisbench=window)
    # The engine keeps refreshing its directory and status.json while we read.
    # Check immutable request results, not the latest engine refresh counters.
    saved = load(run, "routing-audit.json")
    keys = (
        "pid",
        "config_sha256",
        "store_routing",
        "completed_requests",
        "integrity",
        "aisbench",
        "excluded_aisbench_warmup_ids",
        "coverage",
        "routing",
        "actual",
    )
    if not report["integrity"]["passed"] or any(report[k] != saved[k] for k in keys):
        issues.append("原始审计未通过或与复算不符")
    warmup = set(report["excluded_aisbench_warmup_ids"])
    dispatch = [row for row in rows if row["type"] == "dispatch"]
    finished = {row["request_id"]: row for row in rows if row["type"] == "finish"}
    if len(dispatch) != expected + window["warmup_count"] or any(
        d["requested_output_tokens"] != tokens
        or d.get("explicit_rank") is not None
        or finished[d["request_id"]]["generated_tokens"] != tokens
        for d in dispatch
    ):
        issues.append("日志有额外请求或实际输出不符")
    active = report["routing"]
    fallbacks = active["fallback_reasons"]
    if (
        status["store_routing"] != "adaptive"
        or report["store_routing"] != "adaptive"
        or not active["modes"].get("active")
    ):
        issues.append("未观察到 adaptive 主动调度")
    coverage = report["coverage"]
    counters, hint_reasons = Counter(), Counter()
    first = {r["request_id"]: r["monotonic_ns"] for r in rows if r["type"] == "first_token"}
    business = [d for d in dispatch if d["request_id"] not in warmup]
    for i, d in enumerate(business):
        f = finished[d["request_id"]]
        local, external = f["actual_local_cached_tokens"], f["actual_external_cached_tokens"]
        if not (
            is_count(local)
            and is_count(external)
            and local + external == f["actual_cached_tokens"] <= d["prompt_tokens"]
        ):
            raise ValueError("invalid actual token counts")
        decision = d.get("decision") or {}
        store = decision.get("store") or {}
        if i < concurrency:
            counters["first_ns"] += first[d["request_id"]] - d["monotonic_ns"]
            tiers = decision.get("tier_tokens")
            if tiers and external and not any(tiers[d["dispatch_rank"]][1:]):
                counters["first_missed"] += 1
        hint = store.get("inflight_prefix") or {}
        counters["step"] += bool(store.get("decode_step_ms"))
        if hint.get("shared_tokens_hint", 0) > 0:
            counters["hint"] += 1
            reason = hint.get("reason")
            if reason in (
                "verified_prefix",
                "already_local",
                "no_progress",
                "stale_progress",
                "pressure",
                "queue_cost",
            ):
                hint_reasons[reason] += 1
            counters["progress"] += hint.get("progress_tokens", 0) > 0
            if hint.get("applied"):
                counters["applied"] += 1
                if d["routing_mode"] == "active" and d["dispatch_rank"] == hint.get("candidate_rank"):
                    counters["selected"] += 1
                    counters["hit"] += local + external > 0
                    counters["hbm"] += local > 0
    act = report["actual"]
    h, e = act["local_hit_fraction"], act["external_hit_fraction"]
    lines.append(
        f"业务命中　HBM {h:.2%}，外池 {e:.2%}，合计 {h + e:.2%}，"
        f"外池零预测后命中 {report['prediction']['external']['false_negative_requests']}"
    )
    lines.append(
        f"主动/原生 {active['modes'].get('active', 0)}/{active['modes'].get('native', 0)}，"
        f"改派 {active['active_changed_native_rank']}/{active['native_preview_comparisons']}，"
        f"选路 P99 {report['selection_us']['p99'] / 1000:.2f} ms，"
        f"状态异常 {sum(v['count'] for v in report['engine_state']['errors_by_rank'].values())}"
    )
    lines.append(
        f"跨 DP 机会/选中且回载 {coverage['cross_rank_opportunities']}/"
        f"{coverage['cross_rank_selected_with_external_hit']}，调价 {coverage['adjusted_reload_prices']}，"
        f"DRAM/SSD 反馈 {report['store_load']['feedback_by_tier']}"
    )
    batch = min(concurrency, len(business))
    if batch:
        lines.append(
            f"前 {batch} 条派发到首字均值 {counters['first_ns'] / batch / 1e6:.1f} ms，"
            f"外池零预测后命中 {counters['first_missed']}"
        )
    if counters["step"]:
        lines.append(
            f"P0 单轮压力覆盖 {counters['step']}，容量/Decode/冷请求保护 "
            f"{fallbacks.get('store_capacity_pressure', 0)}/{fallbacks.get('store_decode_pressure', 0)}/"
            f"{fallbacks.get('cold_native_pressure', 0)}"
        )
        lines.append(
            f"P1 在途机会/有进度/干预/落到目标/其中命中/其中 HBM "
            f"{counters['hint']}/{counters['progress']}/{counters['applied']}/"
            f"{counters['selected']}/{counters['hit']}/{counters['hbm']}"
        )
        if counters["hint"]:
            lines.append(
                f"P1 已有命中/已同实例/无新鲜进度/压力限制/队列代价限制 "
                f"{hint_reasons['verified_prefix']}/{hint_reasons['already_local']}/"
                f"{hint_reasons['no_progress'] + hint_reasons['stale_progress']}/"
                f"{hint_reasons['pressure']}/{hint_reasons['queue_cost']}"
            )
    if confidence := status.get("store_confidence"):
        lines.append(
            f"HBM 置信度 {[round(x, 3) for x in confidence['hbm']]}，"
            f"DRAM/SSD {confidence['dram']:.3f}/{confidence['ssd']:.3f}，"
            f"外池样本 {confidence['samples_dram']}/{confidence['samples_ssd']}"
        )


def summarize(run, expected, tokens, *, offonly=False, commit="", expected_concurrency=None):
    lines, issues = [], []
    stage = "启动日志及执行回执"
    try:
        if (run / "trial.exit").exists() and (run / "trial.exit").read_text().strip() != "0":
            issues.append("压测、指标采集或请求审计退出异常")
        if (run / "commit.txt").exists() and commit and (run / "commit.txt").read_text().strip() != commit:
            issues.append("运行版本和提交号不同")
        workers = execution(run, offonly, lines, issues)
        stage = "AISBench 日志及结果行"
        window, concurrency = client(run, expected, tokens, lines, issues)
        if expected_concurrency is not None and concurrency != expected_concurrency:
            issues.append("实际并发与实验配置不符")
        stage = "服务端指标及计数器连续性"
        server(run, workers, expected + window["warmup_count"], tokens, lines, issues)
        if not offonly:
            stage = "调度状态、原始请求日志及审计"
            routing(run, window, expected, tokens, concurrency, lines, issues)
    except (OSError, ValueError, OverflowError, KeyError, TypeError, IndexError, AttributeError, csv.Error):
        # Only bounded, non-sensitive diagnostics are pasted back to the developer.
        issues.append(f"{stage}缺失或异常")
    name = "offonly" if offonly else "KVCompass adaptive"
    verdict = "无效" if issues else "数据完整"
    lines.insert(0, f"【{name}{' ' + commit if commit else ''} 单轮】{verdict}")
    if issues:
        lines.append("请暂停后续压测，" + "，".join(issues))
    return not issues, "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--expected-requests", type=int, required=True)
    parser.add_argument("--output-tokens", type=int, required=True)
    parser.add_argument("--expected-concurrency", type=int)
    parser.add_argument("--offonly", action="store_true", help="audit an offload-only trial with deploy.log")
    parser.add_argument("--commit", default="", help="optional Git SHA label from the trial runner")
    args = parser.parse_args()
    if (
        min(args.expected_requests, args.output_tokens) <= 0
        or args.commit
        and not re.fullmatch("[0-9a-f]{7,40}", args.commit)
    ):
        parser.error("expected positive counts and an optional Git SHA")
    passed, summary = summarize(
        args.run,
        args.expected_requests,
        args.output_tokens,
        offonly=args.offonly,
        commit=args.commit,
        expected_concurrency=args.expected_concurrency,
    )
    print(summary)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
