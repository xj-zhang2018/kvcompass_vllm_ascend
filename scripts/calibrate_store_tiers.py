"""Calibrate per-tier reload cost from paired TTFT and verified scheduler receive intervals."""

import argparse
import asyncio
import hashlib
import json
import math
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import httpx
from benchmark import local_status
from calibrate_prefill import calibration_prompt
from probe_cache_locality import complete
from smoke_active import correlated

from kvcompass_ascend.config import Config
from kvcompass_ascend.engine_state import LayoutContractMismatch, reported_contract_errors
from kvcompass_ascend.engine_subscriber import StateClient
from kvcompass_ascend.index import token_bytes
from kvcompass_ascend.store_media import SHM, SHM_FULL, business_fields


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, indent=2)
        output.write("\n")


def media_histogram(media, keys):
    if set(media) != set(keys):
        raise ValueError("incomplete MemCache metadata reply")
    return dict(Counter("+".join(sorted(media[key])) or "NONE" for key in keys))


def check_placement(tier, histogram, *, media=None):
    if media == SHM and (tier not in ("hbm", "dram") or set(histogram) != {"DRAM"}):
        raise ValueError("host_shm calibration requires DRAM-only pool replicas and HBM/DRAM pairs")
    if media == SHM_FULL and not set(histogram) <= {"DRAM", "SSD", "DRAM+SSD"}:
        raise ValueError("unexpected physical media in host_shm calibration")
    if tier == "ssd" and set(histogram) != {"SSD"}:
        raise ValueError(
            f"need SSD-only readable replicas for every fixture key before SSD read: {histogram}"
        )
    if tier == "dram" and not set(histogram) <= {"DRAM", "DRAM+SSD"}:
        raise ValueError(
            f"need readable DRAM and no pool HBM for every fixture key before DRAM read: {histogram}"
        )


def check_evidence(row, *, media=None):
    tier, hit = row["tier"], row["hit_tokens"]
    if (
        any(
            type(row[k]) is not int
            for k in (
                "hit_tokens",
                "prompt_tokens",
                "local_tokens",
                "external_tokens",
                "client_cached_tokens",
                "rank",
            )
        )
        or row["rank"] < 0
    ):
        raise ValueError("invalid token or rank counters")
    if tier not in ("hbm", "dram", "ssd") or not 0 < hit < row["prompt_tokens"]:
        raise ValueError("invalid tier or matched prefix length")
    local, external = (hit, 0) if tier == "hbm" else (0, hit)
    if (row["local_tokens"], row["external_tokens"], row["client_cached_tokens"]) != (local, external, hit):
        raise ValueError(
            "partial, mixed, or missing local/external hit: "
            + str((row["local_tokens"], row["external_tokens"], row["client_cached_tokens"], hit))
        )
    elapsed = row["ttft_ms"]
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("stream did not provide a positive finite TTFT")
    before, after = row["counters_before"], row["counters_after"]
    counters = ("get_hit_dram", "get_hit_ssd", "rewarm", "rewarm_fail")
    if any(type(s.get(k)) is not int or s[k] < 0 for k in counters for s in (before, after)):
        raise ValueError("required MemCache 1.3 counters unavailable")
    delta = {k: after[k] - before[k] for k in counters}
    if min(delta.values()) < 0 or delta["rewarm_fail"]:
        raise ValueError(f"MemCache counters reset or a rewarm failed: {delta}")
    if (
        type(row["key_count"]) is not int
        or row["key_count"] <= 0
        or not isinstance(row["media_before"], dict)
        or any(type(v) is not int or v <= 0 for v in row["media_before"].values())
        or sum(row["media_before"].values()) != row["key_count"]
    ):
        raise ValueError("missing fixture shard observations")
    if row.get("store_media_mode") != media:
        raise ValueError("sample is from a different store media mode")
    check_placement(tier, row["media_before"], media=media)
    if media == SHM and row.get("media_after") != row["media_before"]:
        raise ValueError("host_shm fixture replicas changed during measurement")
    # With every fixture key initially SSD-only, TP followers can hit DRAM after the first reader rewarms it.
    if (
        (tier == "hbm" and delta["get_hit_dram"] > 0)
        or (tier == "dram" and delta["get_hit_dram"] == 0)
        or (delta["get_hit_ssd"] > 0) != (tier == "ssd")
        or (delta["rewarm"] > 0) != (tier == "ssd")
    ):
        raise ValueError(f"actual get/rewarm counters contradict isolated {tier} placement: {delta}")


def measurement_epoch(path, cfg):
    status = local_status(path)
    if status.get("config_sha256") == cfg.fingerprint() and (errors := reported_contract_errors(status)):
        raise LayoutContractMismatch("; ".join(errors))
    if (
        status.get("config_sha256") != cfg.fingerprint()
        or status.get("mode") != "active"
        or status.get("active_options", {}).get("passthrough") is not True
        or status.get("effective_active") is not False
        or status.get("engine_state_offload") is not True
        or status.get("ssd_enabled") is not False
        or status.get("last_error") is not None
        or not status.get("readiness", {}).get("ready")
    ):
        raise ValueError("need this config's fresh ready offload service in measurement passthrough")
    return status["pid"], status["started_at"]


async def check_engine_epoch(cfg, rank, expected):
    client = StateClient(cfg, rank)
    try:
        await client.call({"op": "hello", "epoch": expected})
    finally:
        client.close()


def finish_feedback(path, offset, request_id, rank, pid, since_ns):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        with path.open("rb") as source:
            source.seek(offset)
            rows = [json.loads(line) for line in source if line.endswith(b"\n")]
        # A preceding warm-up may have buffered journal rows that flush after this sample starts.
        events = [e for e in rows if e["type"] in ("dispatch", "finish") and e["monotonic_ns"] >= since_ns]
        case = {"id": request_id}
        dispatches, finishes = (correlated(events, case, kind) for kind in ("dispatch", "finish"))
        if len(events) != len(dispatches) + len(finishes):
            raise ValueError("other inference traffic overlapped this isolated measurement")
        if finishes:
            if len(dispatches) != 1 or len(finishes) != 1:
                raise ValueError("ambiguous request feedback")
            dispatch, end = dispatches[0], finishes[0]
            if (
                dispatch["request_id"] != end["request_id"]
                or dispatch["dispatch_rank"] != rank
                or end["engine_index"] != rank
                or end["engine_error"]
                or end["abort_requested"]
                or dispatch["pid"] != pid
                or end["pid"] != pid
            ):
                raise ValueError("request failed or ran on a different DP rank")
            return end
        time.sleep(0.1)
    raise ValueError("no dispatch/finish feedback: check current journal and active passthrough")


def run_request(args, cfg, client, tokens):
    if not 0 <= args.rank < cfg.workers:
        raise ValueError("rank outside configured DP topology")
    args.model, args.output_tokens, args.ignore_eos = cfg.served_model, 1, True
    client.get("/health").raise_for_status()  # Reuse an open connection for timed TTFT.
    if args.command == "warm":
        response = complete(client, args, tokens, args.rank, "warm", [])
        if response["failed"] or (args.expect_cold and response["cached_tokens"] != 0):
            raise ValueError(f"warm-up incomplete or prefix already cached: {response}")
        print(json.dumps(response))
        return

    media = getattr(args, "media", None)
    if media:
        from store_media_check import current

        physical = current(media)
        if not cfg.namespace.startswith(f"{cfg.served_model}:{media}:"):
            raise ValueError("use a measurement configuration generated for this store media mode")
    hit = args.hit_tokens if args.hit_tokens is not None else len(tokens) - 1
    if not 0 < hit < len(tokens):
        raise ValueError("--hit-tokens must be positive and smaller than the measured prompt")
    manifest = json.loads(args.manifest.read_text())
    keys = manifest["keys"]
    prompt_digest = digest(tokens)
    if not isinstance(keys, list) or not keys or any(not isinstance(k, str) or not k for k in keys):
        raise ValueError("manifest must contain the isolated fixture's actual MemCache keys")
    if (
        manifest.get("schema") != 1
        or sorted(set(keys)) != keys
        or manifest.get("keys_sha256") != digest(keys)
    ):
        raise ValueError("fixture's key list differs from the captured manifest")
    if (manifest["prompt_sha256"], manifest["rank"], manifest["model"], manifest.get("hit_tokens")) != (
        prompt_digest,
        args.rank,
        cfg.served_model,
        hit,
    ):
        raise ValueError("fixture belongs to a different prompt, rank, model or hit length")
    engine_epoch = manifest.get("engine_epoch")
    if (
        not isinstance(engine_epoch, str)
        or not engine_epoch
        or manifest.get("config_sha256") != cfg.fingerprint()
    ):
        raise ValueError("fixture is missing its EngineCore epoch or belongs to a different configuration")
    from store_calibration_pool import StorePool

    status_path = args.status or args.journal.with_name("status.json")
    epoch = measurement_epoch(status_path, cfg)
    asyncio.run(check_engine_epoch(cfg, args.rank, engine_epoch))
    offset = args.journal.stat().st_size
    since_ns = time.monotonic_ns()
    with StorePool() as pool:
        if manifest["endpoint"] != pool.endpoint:
            raise ValueError("manifest belongs to another MetaService")
        observed = time.monotonic()
        before = media_histogram(pool.media(keys), keys)
        check_placement(args.tier, before, media=media)
        counters_before = pool.counters()
        if time.monotonic() - observed > args.evidence_window_s:
            raise ValueError("pre-request metadata capture exceeded --evidence-window-s")
        request_start_ns = time.monotonic_ns()
        response = complete(client, args, tokens, args.rank, args.tier, [])
        request_end_ns = time.monotonic_ns()
        counters_after = pool.counters()
        after = media_histogram(pool.media(keys), keys)
    if response["failed"]:
        raise ValueError(f"stream or cache usage failed: {response}")
    rid = response["client_request_id"]
    finish = finish_feedback(args.journal, offset, rid, args.rank, epoch[0], since_ns)
    receive = None
    if media and args.tier != "hbm":
        from kvcompass_ascend.measure_receive import read_receive

        receive = asyncio.run(
            read_receive(
                cfg,
                args.rank,
                engine_epoch,
                finish["request_id"],
                request_start_ns,
                request_end_ns,
                len(tokens),
                hit,
            )
        )
    asyncio.run(check_engine_epoch(cfg, args.rank, engine_epoch))
    if measurement_epoch(status_path, cfg) != epoch:
        raise ValueError("API service restarted during measurement")
    row = dict(
        pair=args.pair,
        tier=args.tier,
        rank=args.rank,
        model=cfg.served_model,
        config_sha256=cfg.fingerprint(),
        api_pid=epoch[0],
        api_started_at=epoch[1],
        engine_epoch=engine_epoch,
        endpoint=manifest["endpoint"],
        prompt_sha256=prompt_digest,
        manifest_sha256=digest(sorted(keys)),
        prompt_tokens=len(tokens),
        hit_tokens=hit,
        request_id=rid,
        engine_request_id=finish["request_id"],
        local_tokens=finish["actual_local_cached_tokens"],
        external_tokens=finish["actual_external_cached_tokens"],
        client_cached_tokens=response["cached_tokens"],
        ttft_ms=response["ttft_ms"],
        counters_before=counters_before,
        counters_after=counters_after,
        key_count=len(keys),
        media_before=before,
        media_after=after,
    )
    if receive is not None:
        row.update(receive=receive, request_start_ns=request_start_ns, request_end_ns=request_end_ns)
    if media:
        row.update(store_media_mode=media, store_media_config_sha256=physical["config_sha256"])
    try:
        check_evidence(row, media=media)
    except ValueError as exc:
        raise ValueError(f"{rid}: {exc}") from exc
    args.samples.parent.mkdir(parents=True, exist_ok=True)
    with args.samples.open("a", encoding="utf-8") as output:
        output.write(json.dumps(row) + "\n")
    print(json.dumps(row))


def verified_receive_ms(row, media):
    """Check the EngineCore receipt again when replaying a persisted measurement."""
    if "receive" not in row:
        return None
    if not media or row["tier"] == "hbm":
        raise ValueError("unexpected receive interval on local/legacy sample")
    from kvcompass_ascend.measure_receive import validate_receive

    receipt = validate_receive(
        row["receive"],
        row["rank"],
        row["engine_epoch"],
        row.get("engine_request_id"),
        row.get("request_start_ns"),
        row.get("request_end_ns"),
        row["prompt_tokens"],
        row["external_tokens"],
    )
    return receipt["load_elapsed_ms"]


def through_origin(medians):
    # The runtime charges gamma * matched tokens, with no fixed intercept.
    slope = sum(n * v for n, v in medians.items()) / sum(n * n for n in medians)
    if not math.isfinite(slope):
        raise ValueError("non-finite reload estimate")
    return slope


def fit(rows, *, media=None):
    if media not in (None, SHM, SHM_FULL):
        raise ValueError("unsupported reload calibration mode")
    tiers = ("dram",) if media == SHM else ("dram", "ssd")
    physical_digest = business_fields(media)["config_sha256"] if media else None
    pairs, request_ids, setups = defaultdict(dict), set(), set()
    waits = {tier: defaultdict(list) for tier in tiers}
    engine_ids = set()
    for row in rows:
        check_evidence(row, media=media)
        if media and row.get("store_media_config_sha256") != physical_digest:
            raise ValueError("host_shm sample does not match the 16 GiB pool configuration")
        pair, tier = pairs[row["pair"]], row["tier"]
        if tier in pair or row["request_id"] in request_ids:
            raise ValueError("repeated request ID or duplicate tier within a pair")
        request_ids.add(row["request_id"])
        engine_id = row.get("engine_request_id")
        if engine_id is not None:
            if not isinstance(engine_id, str) or not engine_id or engine_id in engine_ids:
                raise ValueError("invalid or duplicate EngineCore request ID")
            engine_ids.add(engine_id)
        wait_ms = verified_receive_ms(row, media)
        if wait_ms is not None:
            waits[tier][row["hit_tokens"]].append(wait_ms)
        api_pid, api_started_at, engine_epoch = (
            row.get(field) for field in ("api_pid", "api_started_at", "engine_epoch")
        )
        if (
            type(api_pid) is not int
            or api_pid <= 0
            or type(api_started_at) not in (int, float)
            or not math.isfinite(api_started_at)
            or api_started_at <= 0
            or not isinstance(engine_epoch, str)
            or not engine_epoch
        ):
            raise ValueError("sample is missing a valid API process identity or EngineCore epoch")
        setups.add(
            (
                row["config_sha256"],
                row["model"],
                row["rank"],
                row["endpoint"],
                api_pid,
                api_started_at,
                engine_epoch,
            )
        )
        pair[tier] = row
    if len(setups) != 1:
        raise ValueError(
            "need one fixed API and EngineCore epoch, configuration, MetaService, model and rank"
        )
    by_length = defaultdict(lambda: {tier: [] for tier in tiers})
    for name, pair in pairs.items():
        if set(pair) != {"hbm", *tiers}:
            required = "HBM/DRAM" if media == SHM else "HBM/DRAM/SSD"
            raise ValueError(f"incomplete {required} comparison: {name}")
        for field in ("prompt_sha256", "prompt_tokens", "hit_tokens", "manifest_sha256"):
            if len({r[field] for r in pair.values()}) != 1:
                raise ValueError(f"{name}: prompt, shard set or amount of remaining prefill differs")
        hbm = pair["hbm"]
        for tier in tiers:
            by_length[hbm["hit_tokens"]][tier].append(pair[tier]["ttft_ms"] - hbm["ttft_ms"])
    if len(by_length) < 2 or any(len(x["dram"]) < 3 for x in by_length.values()):
        raise ValueError("need at least two matched hit lengths and three complete comparisons per length")
    report = {"fit_quality": {}}
    if media:
        report.update(
            store_media_mode=media,
            store_media_config_sha256=physical_digest,
            ssd_calibrated=media == SHM_FULL,
        )
    for tier in tiers:
        field = "gamma_ms_per_token" if tier == "dram" else "ssd_gamma_ms_per_token"
        deltas = {length: v[tier] for length, v in by_length.items()}
        delta_medians = {n: statistics.median(x) for n, x in deltas.items()}
        delta_slope = through_origin(delta_medians)
        # The two-tier run has no SSD placement barrier. Comparing its two
        # client TTFTs can give a negative difference even on a verified read.
        # Use a single source for the whole tier, never splice lengths or
        # clamp negative samples. Retain positive three-tier prices exactly.
        confirmed = waits[tier]
        complete_waits = all(len(confirmed.get(n, ())) == len(x) for n, x in deltas.items())
        use_wait = complete_waits and (media == SHM or delta_slope <= 0)
        selected = confirmed if use_wait else deltas
        medians = {n: statistics.median(x) for n, x in selected.items()}
        slope = through_origin(medians)
        if slope <= 0:
            raise ValueError(
                f"{tier}: no positive finite reload slope and no complete verified receive timing; "
                f"observed paired medians in ms: {delta_medians}"
            )
        report[field] = slope
        diagnostics = {}
        for length, measured in sorted(medians.items()):
            samples = selected[length]
            prediction = length * slope
            diagnostics[length] = {
                "pairs": len(samples),
                "median_ms": measured,
                "min_ms": min(samples),
                "max_ms": max(samples),
                "median_absolute_deviation_ms": statistics.median(abs(x - measured) for x in samples),
                "predicted_ms": prediction,
                "observed_minus_predicted_ms": measured - prediction,
            }
        mean_n, mean_ms = statistics.mean(medians), statistics.mean(medians.values())
        free_slope = sum((n - mean_n) * (y - mean_ms) for n, y in medians.items()) / sum(
            (n - mean_n) ** 2 for n in medians
        )
        report["fit_quality"][tier] = {
            "by_hit_tokens": diagnostics,
            "price_source": "receive_wait" if use_wait else "paired_ttft",
            "paired_slope_ms_per_token": delta_slope,
            "paired_median_ms": delta_medians,
            "receive_samples": sum(map(len, confirmed.values())),
            "external_samples": sum(map(len, deltas.values())),
            "receive_median_ms": {n: statistics.median(x) for n, x in confirmed.items()},
            "median_residual_rmse_ms": math.sqrt(
                statistics.mean(item["observed_minus_predicted_ms"] ** 2 for item in diagnostics.values())
            ),
            "nonpositive_median_hit_lengths": sorted(n for n, y in medians.items() if y <= 0),
            "diagnostic_free_intercept_ms": mean_ms - free_slope * mean_n,
            "diagnostic_free_slope_ms_per_token": free_slope,
        }
    report["matched_delta_ms_by_hit_tokens"] = dict(by_length)
    fields = ("config_sha256", "model", "rank", "endpoint", "api_pid", "api_started_at", "engine_epoch")
    report.update(zip(fields, setups.pop(), strict=True))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prompt", "warm", "sample", "fit"):
        p = sub.add_parser(name)
        if name != "fit":
            p.add_argument("--config", required=True)
        if name in ("prompt", "sample"):
            p.add_argument("--hit-tokens", type=int, required=name == "prompt")
        if name == "prompt":
            p.add_argument(
                "--tail-tokens", type=int, default=1, help="render extra lookahead / prefill tokens"
            )
        if name in ("prompt", "fit"):
            p.add_argument("--output", type=Path, required=True)
        if name in ("warm", "sample"):
            p.add_argument("--rank", type=int, required=True)
            p.add_argument("--prompt-tokens", type=Path, required=True)
        if name == "warm":
            p.add_argument("--expect-cold", action="store_true")
        if name in ("sample", "fit"):
            p.add_argument("--samples", type=Path, required=True)
            p.add_argument("--media", choices=(SHM, SHM_FULL))
        if name == "sample":
            p.add_argument("--tier", choices=["hbm", "dram", "ssd"], required=True)
            p.add_argument("--journal", type=Path, required=True)
            p.add_argument("--manifest", type=Path, required=True)
            p.add_argument("--status", type=Path, help="defaults to status.json next to journal")
            p.add_argument("--pair", required=True)
            p.add_argument("--evidence-window-s", type=float, default=10)
    args = parser.parse_args()
    if args.command == "fit":
        rows = [json.loads(row) for row in args.samples.read_text().splitlines() if row.strip()]
        result = fit(rows, media=args.media)
        write_new(args.output, result)
        print(json.dumps(result, indent=2))
        return
    cfg = Config.load(args.config)
    with httpx.Client(base_url=cfg.upstream, timeout=cfg.request_timeout_s, trust_env=False) as client:
        if args.command == "prompt":
            if min(args.hit_tokens, args.tail_tokens) <= 0:
                parser.error("--hit-tokens and --tail-tokens must be positive")
            length = args.hit_tokens + args.tail_tokens
            tokens = calibration_prompt(client, cfg.served_model, length)
            write_new(args.output, tokens)
        else:
            tokens = json.loads(args.prompt_tokens.read_text())
            if not isinstance(tokens, list) or len(tokens) < 2:
                parser.error("expected a JSON array of rendered token IDs")
            token_bytes(tokens)
            if args.command == "sample" and (
                not math.isfinite(args.evidence_window_s) or args.evidence_window_s <= 0
            ):
                parser.error("--evidence-window-s must be positive and finite")
            run_request(args, cfg, client, tokens)


if __name__ == "__main__":
    main()
