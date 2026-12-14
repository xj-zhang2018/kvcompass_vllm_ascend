"""Read-only, pasteable checks for one fixed-output AISBench trial (including its warmup)."""

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

from analyze_router_log import distribution
from audit_store_routing import aisbench_evidence, assess, is_count, selected
from prometheus_client.parser import text_string_to_metric_families
from store_media_check import MANIFEST, verify_logs
from store_reference import read_profile
from store_transport import scan_transport

from kvcompass_ascend.store_media import (
    BUSINESS,
    FULL,
    LOCAL,
    REDUCED,
    SHM,
    SHM_FULL,
    receipt_digest,
    validate_business_fields,
)

# Fixture sizes are the v3 experiment protocol; never derive routing from dataset names.
V3_DATASETS = {
    "hit80": ("32k_228", 228),
    "hit50": ("32k_233_hit50_mean20", 233),
    "hit30": ("32k_190_hit30_mean20", 190),
}


def dataset_spec(path):
    """Validate JSONL records even if the file lacks its final newline."""
    if not path.is_file():
        raise ValueError("请提供 v3 的 GSM8K JSONL 文件")
    count = 0
    with path.open("rb") as stream:
        for count, row in enumerate(stream, 1):
            try:
                json.loads(row)
            except ValueError:
                raise ValueError(f"第 {count} 行为空或不是有效 JSON") from None
    for name, (folder, expected) in V3_DATASETS.items():
        if folder in (path.parent.name, path.resolve().parent.name) and count != expected:
            raise ValueError(f"{name} 应有 {expected} 条，实有 {count} 条")
    for name, (_, expected) in V3_DATASETS.items():
        if count == expected:
            return name, count
    raise ValueError(f"实际 {count} 条，和 v3 的 hit80、hit50、hit30 数量均不一致")


_COUNTERS = {
    "request_success_total",
    "generation_tokens_total",
    "num_preemptions_total",
    "prefix_cache_queries_total",
    "prefix_cache_hits_total",
    "external_prefix_cache_hits_total",
    "request_prefill_kv_computed_tokens_sum",
}


_EXTERNAL_QUERIES = "external_prefix_cache_queries_total"


def snapshot(path, *, local_only=False):
    values = {}
    counters = _COUNTERS | {_EXTERNAL_QUERIES} if local_only else _COUNTERS
    for family in text_string_to_metric_families(path.read_text(encoding="utf-8")):
        for sample in family.samples:
            name = sample.name.removeprefix("vllm:")
            if not sample.name.startswith("vllm:") or name not in counters:
                continue
            key = name, tuple(sorted(sample.labels.items()))
            if key in values or not float(sample.value).is_integer() or sample.value < 0:
                raise ValueError("invalid counter")
            values[key] = int(sample.value)
    return values


def server(run, workers, expected, tokens, lines, issues, *, local_only=False):
    before, after = (
        snapshot(run / f"metrics.{phase}.prom", local_only=local_only) for phase in ("before", "after")
    )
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
    allowed = _COUNTERS | {"length"}
    if local_only:
        allowed.add(_EXTERNAL_QUERIES)
    lines.append(
        f"含预热　定长完成 {length}/{expected}，输出 {generated}/{expected * tokens}，"
        f"error {errors}，abort {aborts}，抢占 {preemptions}"
    )
    if errors or aborts or length != expected or any(v for (k, _), v in values.items() if k not in allowed):
        issues.append("服务端存在异常结束或请求数不符")
    if generated != expected * tokens or any(
        values["generation_tokens_total", r] != tokens * values["length", r] for r in range(workers)
    ):
        issues.append("服务端输出量不符")

    prompt = total("prefix_cache_queries_total")
    local = total("prefix_cache_hits_total")
    # Native 0.30 normally publishes both series even without a connector.
    # Treat a wholly absent family as unreported, never as an observed zero.
    # The native execution proof, per-request audit and local accounting
    # remain mandatory, including the warmup.
    key = "external_prefix_cache_hits_total"
    computed = total("request_prefill_kv_computed_tokens_sum")
    if local_only:
        reported = {name for name, _ in values}
        hits = total(key) if key in reported else None
        queries = total(_EXTERNAL_QUERIES) if _EXTERNAL_QUERIES in reported else None
        if hits or queries:
            issues.append("仅本地 HBM 模式出现外池命中或查询")
        if not prompt or prompt != local + computed:
            issues.append("服务端本地命中与重算计数不相符")
        if prompt:
            lines.append(
                f"含预热　输入 {prompt}，本地 HBM {local / prompt:.2%}，重算 {computed}，"
                f"外池查询/命中 {queries if queries is not None else '未上报'}/"
                f"{hits if hits is not None else '未上报'}"
            )
        return
    external = total(key)
    if not prompt or prompt != local + external + computed:
        issues.append("服务端命中与重算计数不相符")
    if prompt:
        lines.append(
            f"含预热　输入 {prompt}，HBM {local / prompt:.2%}，外池 {external / prompt:.2%}，"
            f"合计 {(local + external) / prompt:.2%}，重算 {computed}"
        )


def pool_reads(run, mode, lines, issues):
    """MetaService counts storage hits, not tokens or routing predictions."""
    counts = []
    for phase in ("before", "after"):
        samples = json.loads((run / f"pool.{phase}.json").read_text())
        values = [samples[name] for name in ("get_hit_dram", "get_hit_ssd", "rewarm", "rewarm_fail")]
        if not all(is_count(v) for v in values):
            raise ValueError("invalid MemCache counters")
        counts.append(values)
    dram, ssd, warm, failed = delta = [end - start for start, end in zip(*counts)]
    lines.append(f"MemCache 计数增量　DRAM/SSD 命中 {dram}/{ssd}，回温/失败 {warm}/{failed}")
    if min(delta) < 0 or failed or (mode == SHM and (ssd or warm)):
        issues.append("MemCache 计数回退、回温失败或两级模式出现 SSD 活动")
    if mode == SHM_FULL and ssd == 0:
        lines.append("压测窗口无 SSD 命中，不能据此判断 SSD 对业务收益的贡献")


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


def media_receipt(run, *, offonly=False):
    """The physical pool config digest is distinct from the router calibration digest."""
    if not (run / MANIFEST).exists():
        return None
    receipt = load(run, MANIFEST)
    fields = {k: v for k, v in receipt.items() if k not in ("arm", "config_sha256")}
    if (
        receipt.get("arm") != ("offonly" if offonly else "adaptive")
        or receipt.get("mode") not in (*REDUCED, FULL)
        or not {"hbm_bytes", "dram_bytes", "media", "storage", "protocol"} <= fields.keys()
        or receipt.get("config_sha256") != receipt_digest(fields)
    ):
        raise ValueError("invalid store media receipt")
    if receipt["mode"] in BUSINESS:
        validate_business_fields(receipt)
    return receipt


def control_name(receipt):
    """The --offonly CLI denotes the non-routing arm, including connector-free vLLM."""
    return "native" if receipt and receipt["mode"] == LOCAL else "offonly"


def epoch_health(rows):
    """Count invalidations even if readiness recovered before the final snapshot."""
    started = False
    resets = errors = stale = 0
    for event in rows:
        if event["type"] == "dispatch":
            started = True
            stale += event.get("fallback_reason") == "stale_events"
        if event["type"] == "discovery_invalidation":
            errors += event["reason"] in ("engine_state_error", "engine_state_suspended")
            resets += started and event["reason"] == "engine_state_bootstrap"
    return started, errors, resets, stale


def check_media(receipt, rows, status, report, business, workers, lines, issues):
    """Audit every candidate, including ones rejected by admission or native fallback."""
    start = next(row for row in rows if row["type"] == "start")
    mode = receipt["mode"] if receipt else FULL
    if any(s.get("store_media_mode", FULL) != mode for s in (start, status)):
        issues.append("存储模式与启动回执、服务状态或日志不符")
        return
    if mode == FULL:
        return  # Preserve the original three-tier protocol and historical summaries.
    if any(s.get("store_media_config_sha256") != receipt["config_sha256"] for s in (start, status)):
        issues.append("存储池配置摘要与启动回执不符")
    if report["engine_state"]["errors_by_rank"] or report["routing"]["fallback_reasons"].get("stale_events"):
        issues.append("补测发生状态异常或 stale_events 回退")

    if mode in BUSINESS:
        started, errors, resets, stale = epoch_health(rows)
        lines.append(f"目录复核　异常/派发后重建/stale_events {errors}/{resets}/{stale}")
        if not started or errors or resets or stale:
            issues.append("目录全程复核未通过")
    enabled = {LOCAL: 1, "hbm": 1, "hbm-dram": 2, SHM: 2, SHM_FULL: 3}[mode]

    def feedback_ok(data):
        counts = data.get("feedback_by_tier")
        return (
            isinstance(counts, list)
            and len(counts) == 2
            and all(map(is_count, counts))
            and not any(counts[enabled - 1 :])
        )

    bad_feedback = not feedback_ok(status["store_load"])
    if mode in BUSINESS:
        confidence = status.get("store_confidence") or {}
        if (enabled < 3 and confidence.get("samples_ssd")) or (
            enabled < 2 and confidence.get("samples_dram")
        ):
            issues.append("禁用介质出现回载置信度样本")
    selected_totals = [0, 0, 0]
    audited = 0
    for dispatch in business:
        decision = dispatch.get("decision")
        if decision is None and dispatch["routing_mode"] == "native":
            continue  # A pre-scoring fallback has no candidates.
        tiers = (decision or {}).get("tier_tokens")
        store = record_store(dispatch)
        if (
            store.get("mode") != "adaptive"
            or not isinstance(tiers, list)
            or len(tiers) != workers
            or not all(
                isinstance(t, list)
                and len(t) == 3
                and all(map(is_count, t))
                and sum(t) <= dispatch["prompt_tokens"]
                and not any(t[enabled:])
                for t in tiers
            )
        ):
            issues.append("补测候选分层预测缺失、无效或包含禁用层")
            break
        bad_feedback |= not feedback_ok(store)
        if mode in BUSINESS and any(
            any(pending[enabled - 1 :]) for pending in store.get("pending_tier_tokens", [])
        ):
            issues.append("禁用介质出现待回载 token")
            break
        if mode == LOCAL:
            if any(source is not None for source in store.get("external_sources", [])):
                issues.append("仅本地 HBM 模式出现跨 DP 外池来源")
                break
            if any(decision.get("reload_ms") or ()) or any(
                any(store.get(k) or ()) for k in ("static_reload_ms", "pending_reload_ms")
            ):
                issues.append("仅本地 HBM 模式出现外池回载代价")
                break
        audited += 1
        for i, count in enumerate(tiers[dispatch["dispatch_rank"]]):
            selected_totals[i] += count
    if bad_feedback:
        issues.append("补测回载调价反馈缺失、无效或包含禁用层")
    refreshes = [
        ((rank or {}).get("registry") or {}).get("tier_refresh") or {}
        for rank in status.get("engine_progress", [])
    ]
    samples = [
        sum(stats.get("readable_samples_" + label, 0) for stats in refreshes)
        for label in ("store_hbm", "cpu", "ssd")
    ]
    if mode == LOCAL:
        if any(samples):
            issues.append("本地 HBM 模式出现外池可读副本")
        lines.append(
            f"存储模式 {mode}，业务预测覆盖 {audited}/{len(business)}，"
            f"实际落点预测本地 HBM token {selected_totals[0]}"
        )
        return
    if any(samples[enabled:]) or (mode in (SHM, SHM_FULL) and samples[0]):
        issues.append("池目录出现禁用层的可读副本")
    lines.append(
        f"池内可读键采样 HBM/DRAM/SSD {samples}（含跨轮询重复，非命中数）"
        + ("" if any(samples) else "，未观测到可读副本，需核实池写入与淘汰")
    )
    # In a mixed pool the connector reports the external suffix as a single total.
    label = {
        SHM: "实际外池命中对应共享 DRAM",
        SHM_FULL: "实际外池命中为 DRAM 和 SSD 合计，预测不能证明实际从 SSD 回载",
    }.get(mode, "实际外池命中按连接器合计，可能含池内 HBM")
    lines.append(
        f"存储模式 {mode}，业务预测覆盖 {audited}/{len(business)}，"
        f"实际落点预测 token 本地 HBM/DRAM/SSD {selected_totals}，{label}"
    )


def execution(run, offonly, lines, issues):
    log = run / ("deploy.log" if offonly else "vllm.log")
    if (run / MANIFEST).is_file():
        transport, failures = scan_transport(log)
        lines.append(transport)
        issues.extend(failures)
    else:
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


def record_store(dispatch):
    return (dispatch.get("decision") or {}).get("store") or {}


# Historical journals grouped all snapshot exceptions under snapshot_error. Only
# classify exact subscriber messages. Log payloads, paths and request IDs stay local.
_STATE_MESSAGES = {
    "snapshot lacks a resident prefix's ancestor descriptors": "snapshot_missing_ancestor",
    "unusable engine state: snapshot_expired_or_invalid": "snapshot_expired",
    "cache state invalidated; restore a new snapshot": "snapshot_invalidation",
    "snapshot descriptor cycle": "snapshot_cycle",
    "inconsistent snapshot ancestor evidence": "snapshot_error",
    "invalid snapshot descriptor": "snapshot_error",
    "snapshot contains unsupported state": "snapshot_error",
    "snapshot descriptors duplicate or exceed API capacity": "snapshot_error",
    "snapshot pagination changed revision": "snapshot_error",
    "empty nonterminal snapshot page": "snapshot_error",
    "incomplete snapshot": "snapshot_error",
    "unusable engine state: revision_gap": "revision_gap",
    "engine revision is not contiguous": "revision_gap",
    "unusable engine state: epoch_changed": "epoch_changed",
    "engine epoch changed": "epoch_changed",
    "paused (tier_evidence_stale)": "tier_evidence_stale",
    "paused (timeout)": "timeout",
}
_STATE_KINDS = set(_STATE_MESSAGES.values()) | {
    "contract_mismatch",
    "connector_invalid_blocks",
    "capacity",
    "transport",
    "unknown",
    "KeyError",
    "TypeError",
    "ValueError",
    "RuntimeError",
}
_READINESS_CHECKS = (
    "client_verified",
    "observer_healthy",
    "index_healthy",
    "metrics_fresh",
    "engine_views_verified",
    "manual_enabled",
    "engine_progress_verified",
)


def state_lines(run, status, rows, workers):
    """Diagnostics only. A subsequent recovery cannot turn a failed gate into a pass."""
    causes = Counter()
    for row in rows:
        if row.get("type") != "dispatch" or row.get("fallback_reason") != "stale_events":
            continue
        reasons = (row.get("load_snapshot") or {}).get("stale_by_rank")
        if not isinstance(reasons, list) or len(reasons) != workers:
            continue
        for rank, reason in enumerate(reasons):
            if reason in (
                "suspended",
                "invalidated",
                "catch_up",
                "bootstrap",
                "unknown_groups",
                "layout",
                "tier_lease",
                "event_ttl",
            ):
                causes[rank, reason] += 1
    if causes:
        detail = " ".join(f"DP{r} {cause}={n}" for (r, cause), n in sorted(causes.items()))
        yield f"派发时 stale_events（含预热，同请求可涉及多个 DP）　{detail}"
    counters = status.get("discovery", {}).get("counters", {})
    recovered, absent = (counters.get("ancestor_descriptors_" + k, 0) for k in ("recovered", "absent"))
    if is_count(recovered) and is_count(absent) and (recovered or absent):
        yield f"祖先补查　找回描述符 {recovered}，引擎缺失哈希 {absent}"
    seen, dispatched, resets = set(), False, Counter()
    prefixes = nodes = 0
    for row in rows:
        dispatched |= row.get("type") == "dispatch"
        if row.get("type") != "discovery_invalidation" or row.get("reason") != "engine_state_bootstrap":
            continue
        rank = row.get("rank")
        if not is_count(rank) or rank >= workers:
            continue
        # A bootstrap can clear a live rank before the subsequent error clears
        # an already empty rank. Count it separately, excluding startup per DP.
        p, n = row.get("forgotten_prefixes", 0), row.get("forgotten_nodes", 0)
        if dispatched or rank in seen or row.get("last_sync_age_s") is not None or p or n:
            resets[rank] += 1
            prefixes += p
            nodes += n
        seen.add(rank)
    if resets:
        detail = " ".join(f"DP{r}={n}" for r, n in sorted(resets.items()))
        yield f"非初始 bootstrap {sum(resets.values())}，另清前缀/节点 {prefixes}/{nodes}，{detail}"

    warnings = Counter()
    with (run / "vllm.log").open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if "KVCompass state rank " not in line:
                continue
            line = re.sub(r"\x1b\[[0-9;]*m", "", line)
            match = re.search(r"\bKVCompass state rank ([0-9]{1,6}): (.*)$", line)
            if match and (rank := int(match[1])) < workers:
                warnings[rank, _STATE_MESSAGES.get(match[2].strip(), "其他")] += 1
    if warnings:
        detail = " ".join(f"DP{r} {kind}={n}" for (r, kind), n in sorted(warnings.items()))
        yield f"状态日志行数（独立于异常计数）　{detail}"

    def count(value):
        return value if is_count(value) else "-"

    states = []
    for item in status.get("discovery", {}).get("ranks", []):
        rank = item.get("rank")
        if not is_count(rank) or rank >= workers:
            continue
        kind = item.get("state_error_kind")
        detail = str(item.get("state_error") or "").removeprefix("ValueError: ")
        error = kind if kind in _STATE_KINDS else "其他" if kind or detail else "无"
        if not kind or kind == "snapshot_error":
            error = _STATE_MESSAGES.get(detail, error)
        fresh = int(item["fresh"]) if type(item.get("fresh")) is bool else "-"
        states.append(
            f"DP{rank} {fresh}/{count(item.get('recovery_generation'))}/"
            f"{count(item.get('quarantined_nodes'))}/{error}"
        )
    if states:
        yield "末次状态　新鲜/恢复代际/隔离节点/当前错误（- 未记录）　" + "　".join(states)


def dispatch_lines(business, finished, workers, report):
    """Use verified business completions, not the scorer's candidate or predicted hit."""
    requests, computed, last = [0] * workers, [0] * workers, {}
    missing = 0
    for d in business:
        f = finished[d["request_id"]]
        rank = f["engine_index"]
        requests[rank] += 1
        computed[rank] += d["prompt_tokens"] - f["actual_cached_tokens"]
        last[rank] = max(last.get(rank, 0), f["monotonic_ns"])
        native = (d.get("load_snapshot") or {}).get("native_lb") or {}
        missing += not is_count(native.get("rank"))
    # API completion skew is observable. It does not measure device utilization.
    end = max(last.values())
    gaps = [f"{(end - last[r]) / 1e9:.2f}" if r in last else "-" for r in range(workers)]
    yield (
        f"业务按 DP 顺序　请求 {requests}，重算 token {computed}，末次完成距全局结束秒数 [{', '.join(gaps)}]"
    )

    def labels(counts):
        # Emit bounded reason codes only. Never include exception text or paths.
        safe = Counter()
        for label, n in counts.items():
            safe[label if re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,47}", label) else "其他"] += n
        return " ".join(f"{key}={n}" for key, n in safe.most_common()) or "无"

    yield f"无原生快照 {missing}，原生回退 {labels(report['routing']['fallback_reasons'])}"
    state = report["engine_state"]
    invalid = report["epoch_invalidations"]
    if state["errors_by_rank"]:
        kinds = []
        for r, errors in state["errors_by_rank"].items():
            safe = Counter()
            for kind, n in errors["kinds"].items():
                safe[kind if kind in _STATE_KINDS else "其他"] += n
            rank = r if r in {str(i) for i in range(workers)} else "?"
            kinds.append(f"DP{rank} {labels(safe)}")
        forgotten = sum(v["forgotten_prefixes"] for v in state["errors_by_rank"].values())
        yield (
            f"全程状态异常　清目录/暂停 {invalid.get('engine_state_error', 0)}/"
            f"{invalid.get('engine_state_suspended', 0)}，遗忘前缀 {forgotten}，{' '.join(kinds)}"
        )
    # Temporal association only. The latest preceding invalidation may be on another DP.
    prior = state["stale_events_ms_since_last_error_any_rank"]
    without = state["stale_events_without_prior_error"]
    if prior["samples"] or without:
        detail = f"stale_events 有/无先前状态异常 {prior['samples']}/{without}"
        if prior["samples"]:
            detail += f"，距最近一次任意 DP 异常 {prior['min']:.1f}~{prior['max']:.1f} ms"
        yield detail


def timing_lines(business, status, report):
    """Show latency tails by ordinal only, hiding IDs, tokens, paths and log strings."""
    fields = ("identity", "index_and_holder_scan", "queue_and_score", "eligibility_and_guards")
    measured = [(i, d) for i, d in enumerate(business, 1) if d.get("shadow_us") is not None]
    budget = (status.get("active_options") or {}).get("budget_ms")
    timeouts = sum(d["shadow_us"] > budget * 1000 for _, d in measured) if budget else "?"
    fallbacks = report["routing"]["fallback_reasons"].get("time_budget", 0)
    skipped = Counter()
    for dispatch in business:
        store = record_store(dispatch)
        skip = store.get("optional_skipped")
        # One slow hash can exhaust the later admission budget as well.
        skipped["hash_budget"] += skip == "hash_budget"
        skipped["selection_budget"] += (
            skip == "selection_budget" or (store.get("joint") or {}).get("reason") == "budget"
        )
        skipped["hint_budget"] += (
            skip == "hint_budget" or (store.get("inflight_prefix") or {}).get("reason") == "budget"
        )
    yield (
        f"选路预算 {budget or '?'} ms，超预算/回退 {timeouts}/{fallbacks}，"
        f"跳过哈希/评分/P1 {skipped['hash_budget']}/{skipped['selection_budget']}/{skipped['hint_budget']}"
    )
    if not any(d.get("timing_us") for _, d in measured):
        return

    def ms(v):
        return f"{v / 1000:.2f}" if v is not None else "-"

    details = [row.get("timing_us") or {} for _, row in measured]
    p99 = [distribution(d.get(k) for d in details).get("p99") for k in fields]
    yield "分项 identity/scan/score/guards P99 ms　" + "/".join(map(ms, p99))
    # Component quantiles are not additive. Keep the four observed values of each slow dispatch.
    slow = []
    for i, d in sorted(measured, key=lambda pair: -pair[1]["shadow_us"])[:3]:
        if d["shadow_us"] < report["selection_us"]["p99"]:
            break
        parts = "/".join(ms((d.get("timing_us") or {}).get(k)) for k in fields)
        slow.append(f"#{i} {ms(d['shadow_us'])} [{parts}]")
    yield "≥P99 总耗时 [同序分项] ms　" + "　".join(slow)


def admission_lines(business, finished, fallbacks):
    stage, reasons, counts = Counter(), Counter(), Counter()
    for d in business:
        store = record_store(d)
        hint = store.get("inflight_prefix") or {}
        joint = store.get("joint") or {}
        active = d["routing_mode"] == "active"
        rank = d["dispatch_rank"]
        if any(store.get("decode_counts") or ()) and store.get("decode_rate_source"):
            counts["rate_" + store["decode_rate_source"]] += 1
        counts["step"] += bool(store.get("decode_step_ms"))
        counts["joint"] += bool(joint)
        spare = selected((store.get("capacity") or {}).get("spare_blocks"), rank)
        if spare is not None:
            counts["capacity_samples"] += 1
            counts["negative_spare"] += spare < 0
        reason = joint.get("reason")
        # P1 or the final guard may override the new candidate.
        landed = active and joint.get("rank") == rank and not hint.get("applied")
        if reason in ("decode", "capacity") and joint["original_rank"] != joint["rank"]:
            counts[reason] += 1
            counts[reason + "_selected"] += landed
        backlog = joint.get("backlog_ms")
        if backlog:
            counts["backlog_samples"] += 1
            prior = joint["prior_rank"]
            # A new choice can undo the previous guard and return to the initial rank.
            if reason == "backlog" and prior != joint["rank"]:
                counts["backlog"] += 1
                if landed:
                    counts["backlog_selected"] += 1
                    counts["backlog_vs_initial"] += rank != joint["original_rank"]
                    counts["backlog_delta_ms"] += backlog[rank] - backlog[prior]
        reasons[hint.get("reason")] += 1
        if hint.get("shared_tokens_hint", 0) <= 0:
            continue
        counts["hint"] += 1
        counts["progress"] += hint.get("progress_tokens", 0) > 0
        kind = hint.get("stage")
        stage[kind] += 1
        if hint.get("applied"):
            counts["applied"] += 1
            if active and rank == hint.get("candidate_rank"):
                f = finished[d["request_id"]]
                counts["selected"] += 1
                stage[kind, "selected"] += 1
                if kind == "predicted" and "queue_adjusted" in hint:
                    counts["queue_samples"] += 1
                    counts["earlier_ready"] += hint["queue_adjusted"] is True
                counts["hit"] += f["actual_cached_tokens"] > 0
                counts["hbm"] += f["actual_local_cached_tokens"] > 0
                depth = hint.get("predicted_tokens") or hint.get("progress_tokens")
                if kind == "predicted" and depth:
                    counts["predicted_depth"] += 1
                    counts["covered"] += f["actual_cached_tokens"] >= depth
                    counts["local_covered"] += f["actual_local_cached_tokens"] >= depth
    if not counts["step"]:
        return
    yield (
        f"P0 单轮压力覆盖 {counts['step']}，容量/Decode/冷请求保护 "
        f"{fallbacks.get('store_capacity_pressure', 0)}/{fallbacks.get('store_decode_pressure', 0)}/"
        f"{fallbacks.get('cold_native_pressure', 0)}"
    )
    if counts["rate_fresh"] + counts["rate_prior"] + counts["rate_floor"]:
        yield (
            f"有 Decode 时步价来源　新鲜/近期同负载/配置下限 "
            f"{counts['rate_fresh']}/{counts['rate_prior']}/{counts['rate_floor']}"
        )
    if counts["joint"]:
        yield (
            f"P0 相对初选改派，Decode 最终采用/提议 {counts['decode_selected']}/{counts['decode']}，"
            f"容量 {counts['capacity_selected']}/{counts['capacity']}，"
            f"实际落点预计余量为负/有估算 {counts['negative_spare']}/{counts['capacity_samples']}"
        )
    if counts["backlog_samples"]:
        yield (
            f"P0 积压估算覆盖 {counts['backlog_samples']}，改派提议 {counts['backlog']}，"
            f"相对初选/保护后实际改派 {counts['backlog_vs_initial']}/{counts['backlog_selected']}，"
            f"预计积压累计变化（实派−保护后）{counts['backlog_delta_ms']:+.1f} ms"
        )
    yield (
        f"P1 在途机会/有进度/干预/落到目标/其中命中/其中 HBM "
        f"{counts['hint']}/{counts['progress']}/{counts['applied']}/"
        f"{counts['selected']}/{counts['hit']}/{counts['hbm']}"
    )
    if counts["predicted_depth"]:
        yield (
            f"P1 预测改派后命中覆盖预测长度 HBM/任意层/总数 "
            f"{counts['local_covered']}/{counts['covered']}/{counts['predicted_depth']}"
        )
    if counts["hint"] or reasons["budget"]:
        if counts["joint"] or stage["predicted"] or stage["observed"]:
            opportunities = (
                f"预测与已观测各自采用/机会 {stage['predicted', 'selected']}/{stage['predicted']}、"
                f"{stage['observed', 'selected']}/{stage['observed']}"
            )
        else:
            opportunities = "阶段未记录"
        if counts["queue_samples"]:
            opportunities += f"，其中预测采用更早就绪估算 {counts['earlier_ready']}"
        yield f"P1 {opportunities}，已有命中/已同实例 {reasons['verified_prefix']}/{reasons['already_local']}"
        yield (
            f"P1 等待/缺样本/过期/进度不足/回载中/太晚/压力/排队/预算 "
            f"{reasons['waiting']}/{reasons['no_sample']}/{reasons['stale_progress']}/"
            f"{reasons['no_progress'] + reasons['unaligned']}/{reasons['loading']}/"
            f"{reasons['too_late']}/{reasons['pressure']}/{reasons['queue_cost']}/{reasons['budget']}"
        )


def routing(run, window, expected, tokens, concurrency, workers, lines, issues, *, receipt=None):
    mode = receipt["mode"] if receipt else FULL
    status = load(run, "status.json")
    with (run / "journal.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if receipt and status.get("closed") is True:
        # close() sets readiness/effective_active to false by design. Only
        # accept the final live snapshot for an orderly close of this epoch.
        live = load(run, "benchmark-status.json")
        identity = (
            "pid",
            "started_at",
            "config_sha256",
            "store_routing",
            "mode",
            "store_media_mode",
            "store_media_config_sha256",
        )
        if (
            not rows
            or rows[-1]["type"] != "close"
            or rows[-1].get("pending_tracking") != 0
            or sum(row["type"] == "close" for row in rows) != 1
            or status.get("last_error")
            or status.get("counters", {}).get("journal_dropped")
            or live.get("closed") is not False
            or live.get("last_error")
            or any(live.get(key) != status.get(key) for key in identity)
            or not live["started_at"] <= live["updated_at"] <= status["updated_at"]
        ):
            raise ValueError("unverified final benchmark epoch")
        status = live
    if status.get("closed"):
        issues.append("服务已关闭")
    if status["mode"] != "active":
        issues.append("服务模式非 active")
    if status["effective_active"] is not True:
        issues.append("服务未保持 active（effective_active 未通过）")
    readiness = status["readiness"]
    if readiness["ready"] is not True:
        failed = [
            key
            for key in _READINESS_CHECKS
            if key in readiness.get("disabled_reasons", []) or readiness.get("checks", {}).get(key) is False
        ]
        issues.append("服务未就绪（" + ("、".join(failed) or "未记录已知原因") + "）")
    if mode == LOCAL:
        disabled = ("shared_store_verified", "engine_state_offload", "ssd_enabled")
        if any(status.get(k) is not False for k in disabled):
            issues.append("仅本地 HBM 模式未确认关闭外池")
    elif status["shared_store_verified"] is not True:
        issues.append("共享池验证失败（shared_store_verified 未通过）")
    lines.extend(state_lines(run, status, rows, workers))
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
    if mode in BUSINESS:
        keys += ("store_media_mode",)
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
    counters = Counter()
    first = {r["request_id"]: r["monotonic_ns"] for r in rows if r["type"] == "first_token"}
    business = [d for d in dispatch if d["request_id"] not in warmup]
    check_media(receipt, rows, status, report, business, workers, lines, issues)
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
        if i < concurrency:
            counters["first_ns"] += first[d["request_id"]] - d["monotonic_ns"]
            tiers = decision.get("tier_tokens")
            if tiers and external and not any(tiers[d["dispatch_rank"]][1:]):
                counters["first_missed"] += 1
    act = report["actual"]
    h, e = act["local_hit_fraction"], act["external_hit_fraction"]
    if mode == LOCAL:
        lines.append(f"业务命中　本地 HBM {h:.2%}，外池关闭")
    else:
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
    if report["integrity"]["passed"]:
        lines.extend(dispatch_lines(business, finished, workers, report))
    if mode != LOCAL:
        lines.append(
            f"跨 DP 机会/选中且回载 {coverage['cross_rank_opportunities']}/"
            f"{coverage['cross_rank_selected_with_external_hit']}，"
            f"调价 {coverage['adjusted_reload_prices']}，"
            f"DRAM/SSD 累计反馈 {report['store_load']['feedback_by_tier']}"
        )
        if mode == SHM_FULL and not report["store_load"]["feedback_by_tier"][1]:
            lines.append("本轮 SSD 回载调价反馈为零，不能单独归因 SSD 收益")
    batch = min(concurrency, len(business))
    if batch:
        timing = f"前 {batch} 条派发到首字均值 {counters['first_ns'] / batch / 1e6:.1f} ms"
        if mode != LOCAL:
            timing += f"，外池零预测后命中 {counters['first_missed']}"
        lines.append(timing)
    lines.extend(timing_lines(business, status, report))
    lines.extend(admission_lines(business, finished, fallbacks))
    if mode != LOCAL and (confidence := status.get("store_confidence")):
        lines.append(
            f"HBM 置信度 {[round(x, 3) for x in confidence['hbm']]}，"
            f"DRAM/SSD {confidence['dram']:.3f}/{confidence['ssd']:.3f}，"
            f"当前代际外池样本 {confidence['samples_dram']}/{confidence['samples_ssd']}"
        )


def summarize(
    run, expected, tokens, *, offonly=False, commit="", expected_concurrency=None, dataset_label=None
):
    lines, issues = [], []
    receipt = None
    if dataset_label and V3_DATASETS[dataset_label][1] != expected:
        issues.append("请求数与 v3 档位不符")
    stage = "启动日志及执行回执"
    try:
        if (run / "trial.exit").exists() and (run / "trial.exit").read_text().strip() != "0":
            issues.append("压测、指标采集或请求审计退出异常")
        if (run / "commit.txt").exists() and commit and (run / "commit.txt").read_text().strip() != commit:
            issues.append("运行版本和提交号不同")
        workers = execution(run, offonly, lines, issues)
        stage = "存储模式、实验臂或物理配置摘要"
        receipt = media_receipt(run, offonly=offonly)
        if receipt:
            stage = "存储池实际分配或服务执行凭证"
            verify_logs(run, receipt, offonly=offonly)
            if receipt["mode"] == LOCAL:
                lines.append("仅 vLLM 本地 HBM，已核对无外池 connector 和执行凭证")
            else:
                lines.append(
                    f"MemCache 实际分配 HBM/DRAM {receipt['hbm_bytes'] / 2**30:g}/"
                    f"{receipt['dram_bytes'] / 2**30:g} GiB，batch_alloc.media={receipt['media']}，"
                    f"storage.enabled={str(receipt['storage']).lower()}"
                )
                if receipt["mode"] in (SHM, SHM_FULL):
                    stage = "压测前后 MemCache 计数"
                    pool_reads(run, receipt["mode"], lines, issues)
                    media = "仅 DRAM" if receipt["mode"] == SHM else "DRAM + SSD"
                    lines.append(f"协议 host_shm，池内{media}，batch_alloc.media 为部署指纹")
                if offonly:
                    lines.append(f"纯卸载存储模式 {receipt['mode']}，物理分配与执行凭证已核对")
        stage = "AISBench 日志及结果行"
        window, concurrency = client(run, expected, tokens, lines, issues)
        if expected_concurrency is not None and concurrency != expected_concurrency:
            issues.append("实际并发与实验配置不符")
        stage = "服务端指标及计数器连续性"
        server(
            run,
            workers,
            expected + window["warmup_count"],
            tokens,
            lines,
            issues,
            local_only=bool(receipt and receipt["mode"] == LOCAL),
        )
        if not offonly:
            stage = "调度状态、原始请求日志及审计"
            routing(run, window, expected, tokens, concurrency, workers, lines, issues, receipt=receipt)
    except (OSError, ValueError, OverflowError, KeyError, TypeError, IndexError, AttributeError, csv.Error):
        # Only bounded, non-sensitive diagnostics are pasted back to the developer.
        issues.append(f"{stage}缺失或异常")
    name = control_name(receipt) if offonly else "KVCompass adaptive"
    if dataset_label:
        name += " " + dataset_label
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
    parser.add_argument("--dataset-label", choices=V3_DATASETS)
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
        dataset_label=args.dataset_label,
    )
    print(summary)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
