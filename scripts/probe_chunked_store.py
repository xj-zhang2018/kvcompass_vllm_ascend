"""Verify physical cold writes and native external replay across an unchanged prefill budget."""

import argparse
import asyncio
import json
import os
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
from benchmark import local_status
from calibrate_prefill import calibration_prompt
from calibrate_store_tiers import check_engine_epoch, finish_feedback, measurement_epoch
from first_run_store_tiers import SCRIPTS, reset_local, run, server, wait_for_measurement
from probe_cache_locality import complete
from store_calibration_pool import StorePool

from kvcompass_ascend.config import Config, positive_int, strict_json
from kvcompass_ascend.layout import parse_layouts


def physical_pages(layout, tokens):
    # Use the installed engine's root seed, serialization and chain hash for a plain token-ID request.
    from vllm.utils.hashing import get_hash_fn_by_name
    from vllm.v1.core.kv_cache_utils import hash_block_tokens, init_none_hash

    unit = layout["cache_geometry"]["hash_block_size"]
    granularity = layout["cache_transfer_granularity"]
    end = len(tokens) // granularity * granularity
    algo = layout["prefix_caching_hash_algo"]
    if algo not in ("sha256", "sha256_cbor"):
        raise ValueError(f"unsupported store key hash: {algo}")
    fn = get_hash_fn_by_name(algo)
    init_none_hash(fn)
    chain, parent = {}, None
    for depth in range(unit, end + 1, unit):
        parent = hash_block_tokens(fn, parent, tokens[depth - unit : depth])
        chain[depth] = parent.hex()
    return {
        group["group_idx"]: {
            depth: [prefix + chain[depth] for prefix in layout["store_key_prefixes"][str(group["group_idx"])]]
            for depth in range(group["block_size"], end + 1, group["block_size"])
        }
        for group in layout["groups"]
    }


def physical_coverage(layout, pages, media):
    report, all_full = {}, True
    common = None
    for group in layout["groups"]:
        idx, kind = group["group_idx"], group["kind"]
        complete_depths, missing, count = [], {}, 0
        for depth, keys in pages[idx].items():
            absent = [key for key in keys if not media.get(key, set()) & {"DRAM", "SSD"}]
            count += len(keys) - len(absent)
            if not absent:
                complete_depths.append(depth)
            elif kind == "full_attention" or len(absent) < len(keys):
                missing[depth] = absent
        row = dict(
            kind=kind, block_size=group["block_size"], readable_keys=count, complete_depths=complete_depths
        )
        if kind == "full_attention":
            row["missing_full_pages"] = missing
            all_full = all_full and bool(complete_depths) and not missing
        else:
            row["incomplete_checkpoint_shards"] = missing
            depths = set(complete_depths)
            common = depths if common is None else common & depths
        report[idx] = row
    return dict(full_pages_complete=all_full, common_checkpoint_depths=sorted(common or ()), groups=report)


def send_request(client, options, tokens, rank, directory, pid, name):
    journal = directory / "journal.jsonl"
    offset = journal.stat().st_size if journal.exists() else 0
    started = time.monotonic_ns()
    response = complete(client, options, tokens, rank, name, [])
    if response["failed"]:
        raise RuntimeError(f"{name} inference failed: {response}")
    ids = response.get("output_token_ids")
    output_count = (response.get("usage") or {}).get("completion_tokens")
    if (
        type(output_count) is not int
        or output_count != 1
        or not isinstance(ids, list)
        or len(ids) != 1
        or type(ids[0]) is not int
        or ids[0] < 0
    ):
        raise ValueError(
            f"{name} expected one generated token ID, received count={output_count}, IDs={ids!r}"
        )
    rid = response["client_request_id"]
    end = finish_feedback(journal, offset, rid, rank, pid, started)
    return dict(
        request_id=rid,
        engine_request_id=end["request_id"],
        local=end["actual_local_cached_tokens"],
        external=end["actual_external_cached_tokens"],
        cached=response["cached_tokens"],
        output_token_id=ids[0],
    )


def scheduled_steps(log, offset, rank, request_id):
    steps = []
    with log.open("rb") as stream:
        stream.seek(offset)
        for line in stream:
            if b"KVCOMPASS_STORE_STEP " in line:
                record, _ = json.JSONDecoder().raw_decode(line.split(b"KVCOMPASS_STORE_STEP ", 1)[1].decode())
                if record["rank"] == rank and record["request_id"] == request_id:
                    steps.append(record)
    return steps


def probe(cfg, client, pool, layout, directory, path, rank, length, timeout, minimum):
    budget = layout["runtime_limits"]["max_num_batched_tokens"]
    if not budget < length < layout["runtime_limits"]["max_model_len"]:
        raise ValueError(
            f"probe length {length} must exceed budget {budget} and fit the model with one output"
        )
    minimum = max(budget + 1, length - budget) if minimum is None else minimum
    if not budget < minimum < length:
        raise ValueError(f"minimum replay must be greater than {budget} and shorter than prompt {length}")
    if not any(g["kind"] == "full_attention" for g in layout["groups"]):
        raise ValueError("multi-chunk Full Attention coverage requires a Full Attention group")
    status = directory / "status.json"
    epoch = measurement_epoch(status, cfg)
    options = SimpleNamespace(model=cfg.served_model, output_tokens=1, ignore_eos=True, return_token_ids=True)
    tokens = calibration_prompt(client, cfg.served_model, length)
    path.with_suffix(".tokens.json").write_text(json.dumps(tokens))
    pages = physical_pages(layout, tokens)
    keys = [key for depths in pages.values() for shards in depths.values() for key in shards]
    before = pool.all_keys()
    if not keys or not before.isdisjoint(keys):
        raise ValueError("empty physical key plan or fixture already present before the cold request")
    result = dict(
        passed=False,
        length=length,
        model=cfg.served_model,
        config_sha256=cfg.fingerprint(),
        hash_algo=layout["prefix_caching_hash_algo"],
        transfer_granularity=layout["cache_transfer_granularity"],
        rank=rank,
        budget=budget,
        minimum_external_tokens=minimum,
        engine_epoch=layout["engine_epoch"],
        event_source=layout["engine_state_event_source"],
    )
    log = directory / "vllm.log"
    log_offset = log.stat().st_size
    sparse = any(g["kind"] == "mamba" for g in layout["groups"])
    required_depth = None
    if sparse and layout.get("mamba_cache_mode") == "align":
        policy = layout.get("store_checkpoint_split")
        if not policy or policy["transfer_granularity"] != layout["cache_transfer_granularity"]:
            raise ValueError("EngineCore did not install the AscendStore Mamba checkpoint split")
        unit = policy["transfer_granularity"]
        nominal = (length - 1) // unit * unit
        # The native retention mask includes the replay page. Multi-module MTP can
        # reserve a wider tail, in which case earlier allowed pages depend on its mask.
        if 0 < nominal <= length - policy["tail_tokens"]:
            required_depth = nominal
    result["required_common_checkpoint_depth"] = required_depth
    try:
        asyncio.run(check_engine_epoch(cfg, rank, layout["engine_epoch"]))
        cold = result["cold"] = send_request(client, options, tokens, rank, directory, epoch[0], "cold")
        if (cold["local"], cold["external"], cold["cached"]) != (0, 0, 0):
            raise ValueError(f"expected a cold admission, received {cold}")
        steps = result["cold_steps"] = scheduled_steps(log, log_offset, rank, cold["engine_request_id"])
        if len(steps) < 2 or sum(step["scheduled_tokens"] for step in steps) < length:
            raise ValueError("no complete multi-step schedule trace for this cold EngineCore request")
        deadline = time.monotonic() + timeout
        while True:
            newly_visible = pool.all_keys() - before
            unexpected = newly_visible.difference(keys)
            if unexpected:
                raise ValueError(
                    f"{len(unexpected)} new keys outside the prompt chain; check hash seed and pool isolation"
                )
            coverage = physical_coverage(layout, pages, pool.media(sorted(newly_visible)))
            result["after_cold"] = coverage
            common = coverage["common_checkpoint_depths"]
            checkpoints_ok = not sparse or (
                max(common, default=0) >= minimum and (required_depth is None or required_depth in common)
            )
            if coverage["full_pages_complete"] and checkpoints_ok:
                break
            if time.monotonic() >= deadline:
                break
            time.sleep(0.5)
        # Freeze the cold-write evidence before replay can repair a missing page.
        path.write_text(json.dumps(result, indent=2))
        generation = local_status(status)["discovery"]["ranks"][rank]["recovery_generation"]
        reset_local(client)
        if wait_for_measurement(status, cfg, rank, generation) != epoch:
            raise RuntimeError("measurement API restarted during local reset")
        replay = result["replay"] = send_request(client, options, tokens, rank, directory, epoch[0], "replay")
        asyncio.run(check_engine_epoch(cfg, rank, layout["engine_epoch"]))
        if measurement_epoch(status, cfg) != epoch:
            raise RuntimeError("measurement API restarted during probe")
        result["first_token_match"] = cold["output_token_id"] == replay["output_token_id"]
        result["passed"] = (
            coverage["full_pages_complete"]
            and checkpoints_ok
            and replay["local"] == 0
            and isinstance(replay["external"], int)
            and minimum <= replay["external"] == replay["cached"]
            and result["first_token_match"]
        )
        if not result["passed"]:
            raise RuntimeError(
                f"physical Full pages complete={coverage['full_pages_complete']}, common checkpoint "
                f"coverage={checkpoints_ok} (required depth {required_depth}), replay local/external/API="
                f"{replay['local']}/{replay['external']}/{replay['cached']} (minimum {minimum}), "
                f"greedy token cold/replay={cold['output_token_id']}/{replay['output_token_id']}"
            )
    except Exception as exc:
        result["error"] = str(exc)
        raise
    finally:
        path.write_text(json.dumps(result, indent=2) + "\n")
        print(f"Cold-write and replay evidence: {path}", flush=True)


def apply_launch_hints(path):
    """Read only topology and service alias from a historical measurement."""
    hint = strict_json(path.read_text())
    if not isinstance(hint, dict) or hint.get("engine_state_offload") is not True or hint.get("ssd_enabled"):
        raise ValueError("--config must be an offload measurement configuration")
    contract, alias = hint.get("engine_contract"), hint.get("served_model")
    if not isinstance(contract, dict) or not isinstance(alias, str) or not alias.strip():
        raise ValueError("missing topology or served model in --config")
    dp, tp = hint.get("workers"), contract.get("tensor_parallel_size")
    positive_int(dp, "workers", maximum=16)
    positive_int(tp, "tensor_parallel_size")
    os.environ.setdefault("DP_SIZE", str(dp))
    os.environ.setdefault("TP_SIZE", str(tp))
    os.environ.setdefault("SERVED_MODEL_NAME", alias)
    print(f"Using launch hints from {path}; measuring a fresh EngineCore layout.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work", type=Path, required=True, help="new output directory on the isolated test host"
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="optional measure.json for DP/TP and served-model defaults; always bootstrap a new layout",
    )
    parser.add_argument("--lengths", default="5761,32769")
    parser.add_argument("--min-replay", help="minimum external tokens for each length, comma-separated")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument(
        "--timeout", type=int, default=120, help="seconds to observe asynchronous store writes"
    )
    parser.add_argument("--startup-timeout", type=int, default=1800)
    args, extra = parser.parse_known_args()
    if extra and extra[0] != "--":
        parser.error("pass additional vllm arguments after --")
    if args.config is not None:
        apply_launch_hints(args.config)
    dp = int(os.environ.get("DP_SIZE", "4"))
    lengths = [int(n) for n in args.lengths.split(",")]
    minima = [int(n) for n in args.min_replay.split(",")] if args.min_replay else [None] * len(lengths)
    if len(minima) != len(lengths):
        parser.error("supply one minimum external token count per prompt length")
    if not 0 <= args.rank < dp or not 0 < min(lengths) or len(set(lengths)) != len(lengths):
        parser.error("supply a valid DP rank and distinct positive prompt lengths")
    if min(args.timeout, args.startup_timeout) <= 0:
        parser.error("timeouts must be positive")
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    config = work / "measure.json"
    with StorePool() as pool:
        pool.counters()
        with server("bootstrap", work, None, extra, args.startup_timeout) as (directory, _):
            run(
                "configure_from_log.py",
                "--store-measurement",
                "--config",
                SCRIPTS.parent / "configs/dp4_tp2.json",
                "--log",
                directory / "vllm.log",
                "--workers",
                dp,
                "--served-model",
                os.environ.get("SERVED_MODEL_NAME", Config().served_model),
                "--namespace",
                f"chunk-probe:{work.name}:dp{dp}",
                "--output",
                config,
            )
        cfg = Config.load(config)
        os.environ["KVCOMPASS_TRACE_STORE_STEPS"] = "1"
        with server("measure", work, config, extra, args.startup_timeout) as (directory, _):
            layout = parse_layouts((directory / "vllm.log").read_text(), dp)[args.rank]
            if (
                layout.get("engine_state_event_source") != "local_block_pools"
                or layout.get("ascend_store_kv_events") is not False
            ):
                raise ValueError("this probe requires the current release's local BlockPool observation")
            with httpx.Client(
                base_url=cfg.upstream, timeout=cfg.request_timeout_s, trust_env=False
            ) as client:
                wait_for_measurement(directory / "status.json", cfg, args.rank, timeout=args.startup_timeout)
                for length, minimum in zip(lengths, minima, strict=True):
                    path = work / f"{length}.json"
                    try:
                        probe(
                            cfg,
                            client,
                            pool,
                            layout,
                            directory,
                            path,
                            args.rank,
                            length,
                            args.timeout,
                            minimum,
                        )
                    except Exception as exc:
                        if not path.exists():
                            path.write_text(
                                json.dumps(
                                    dict(passed=False, length=length, rank=args.rank, error=str(exc)),
                                    indent=2,
                                )
                                + "\n"
                            )
                        raise


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
