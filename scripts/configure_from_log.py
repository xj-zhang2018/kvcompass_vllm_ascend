"""Create a separate affinity configuration from actual startup cache-group layouts."""

import argparse
import copy
import json
import math
from pathlib import Path

from kvcompass_ascend.config import Config
from kvcompass_ascend.layout import parse_layouts
from kvcompass_ascend.store_media import SHM, SHM_FULL, business_fields


def retarget_base(cfg, *, workers, served_model, namespace):
    """Create an uncalibrated base for another model/topology, never inherit a fitted 9B prior."""
    cfg.validate()
    if type(workers) is not int or not 1 <= workers <= 16:
        raise ValueError("retarget workers must be an integer in 1..16")
    if (
        cfg.affinity_enabled
        or cfg.group_modes
        or cfg.load_model != "legacy"
        or cfg.phase_load_model is not None
        or cfg.affinity_admission_enabled
        or cfg.prefill_reservation_release != "first_token"
        or cfg.cpu_enabled
        or cfg.migration_enabled
        or cfg.engine_state_offload
        or cfg.engine_contract is not None
        or cfg.hbm_load_mode != "off"
        or cfg.hbm_load_model is not None
        or cfg.native_filter_bits
    ):
        raise ValueError("retarget requires an unbound base with no verified groups or other experiments")
    if not served_model.strip() or not namespace.strip() or namespace == cfg.namespace:
        raise ValueError("retarget requires a served model and a new model/topology/precision namespace")
    candidate = copy.deepcopy(cfg)
    candidate.workers, candidate.served_model, candidate.namespace = workers, served_model, namespace
    candidate.beta_ms_per_token = [0.1] * workers  # Explicit placeholder; measure on the new backend.
    candidate.network_ms = [0.0] * workers
    candidate.validate()
    return candidate


def generate_config(cfg, text, *, store_measurement=False, store_costs=None):
    layouts = parse_layouts(text, cfg.workers)
    if store_measurement or store_costs is not None:
        from kvcompass_ascend.engine_state import layout_contract

        if any(
            str(row.get("vllm_version", "")).split(".")[:2] != ["0", "30"]
            or row.get("ssd_enabled") is not True
            or row.get("engine_state_offload") is not True
            or row.get("engine_state_enabled") is not True
            for row in layouts.values()
        ):
            raise ValueError("use the complete 0.30 bootstrap log with the tier observer enabled")
        for row in layouts.values():
            layout_contract(row)
        if store_measurement:
            # The measure process keeps the same connector and layout, with API tier scoring disabled.
            layouts = {rank: dict(row, ssd_enabled=False) for rank, row in layouts.items()}
        else:
            if store_costs.get("config_sha256") != cfg.fingerprint() or any(
                layout_contract(dict(row, ssd_enabled=False)) != cfg.engine_contract
                for row in layouts.values()
            ):
                raise ValueError("measurements, calibrated config and bootstrap layouts must match")
            media = next(
                (m for m in (SHM, SHM_FULL) if cfg.namespace.startswith(f"{cfg.served_model}:{m}:")),
                None,
            )
            if media:
                with_ssd = media == SHM_FULL
                if (
                    store_costs.get("store_media_mode") != media
                    or store_costs.get("ssd_calibrated") is not with_ssd
                    or ("ssd_gamma_ms_per_token" in store_costs) != with_ssd
                    or set(store_costs.get("fit_quality", {})) != ({"dram", "ssd"} if with_ssd else {"dram"})
                    or store_costs.get("store_media_config_sha256") != business_fields(media)["config_sha256"]
                ):
                    raise ValueError(f"{media} requires a dedicated matched reload calibration")
            elif "store_media_mode" in store_costs:
                raise ValueError("cannot bind host_shm costs to a legacy calibration")
            cfg.engine_contract = None
            cfg.ssd_enabled = cfg.cpu_enabled = True
            cfg.gamma_ms_per_token = store_costs["gamma_ms_per_token"]
            # 0.30 requires a positive wire value for the tier-aware MTP observer.
            # Two-tier host_shm excludes SSD, with no SSD price fitted or consumed.
            cfg.ssd_gamma_ms_per_token = (
                cfg.gamma_ms_per_token if media == SHM else store_costs["ssd_gamma_ms_per_token"]
            )
    groups = layouts[0]["groups"]
    if any(layout["groups"] != groups for layout in layouts.values()):
        raise ValueError("DP replicas expose different cache layouts")
    if any(not layout["enable_prefix_caching"] for layout in layouts.values()):
        raise ValueError("prefix caching is disabled")
    modes = {}
    for group in groups:
        kind = group["kind"].lower()
        if kind == "full_attention":
            modes[group["group_idx"]] = "full"
        elif kind == "mamba":
            modes[group["group_idx"]] = "checkpoint"
        else:
            raise ValueError(f"unsupported cache group kind: {kind}")
    if not modes:
        raise ValueError("no cache groups")
    if "checkpoint" in modes.values() and any(
        layout["mamba_cache_mode"] != "align" for layout in layouts.values()
    ):
        raise ValueError("hybrid checkpoint discovery requires mamba_cache_mode=align")
    if "checkpoint" in modes.values() and any(
        not layout.get("sparse_event_adapter") for layout in layouts.values()
    ):
        raise ValueError("hybrid discovery requires the sparse checkpoint event adapter on every rank")
    alignment = math.lcm(*(g["block_size"] for g in groups))
    cfg.cuts = sorted({math.ceil(c / alignment) * alignment for c in cfg.cuts})
    cfg.group_modes = modes
    cfg.cut_mode = "observed" if "checkpoint" in modes.values() else "fixed"
    cfg.affinity_enabled = True
    state_flags = [
        layout["engine_state_enabled"] for layout in layouts.values() if "engine_state_enabled" in layout
    ]
    offload_flags = [layout.get("engine_state_offload", False) for layout in layouts.values()]
    if any(type(flag) is not bool or flag != offload_flags[0] for flag in offload_flags):
        raise ValueError("DP layouts must agree on engine_state_offload")
    if not state_flags and (offload_flags[0] or cfg.engine_state_offload):
        raise ValueError("engine_state_offload requires explicit EngineState layouts")
    if any(layout.get("ssd_enabled", False) is not cfg.ssd_enabled for layout in layouts.values()):
        raise ValueError("tier mode must match all engine layouts; supply measured DRAM/SSD costs")
    if state_flags:
        if len(state_flags) != len(layouts) or any(
            type(flag) is not bool or flag != state_flags[0] for flag in state_flags
        ):
            raise ValueError("DP layouts must agree on engine_state_enabled")
        if offload_flags[0] and not state_flags[0]:
            raise ValueError("engine_state_offload requires enabled EngineState layouts")
        cfg.engine_state_enabled = state_flags[0]
        cfg.engine_state_offload = offload_flags[0]
        cfg.engine_contract = None
        if cfg.engine_state_enabled:
            from kvcompass_ascend.engine_state import layout_contract

            contracts = [layout_contract(layout) for layout in layouts.values()]
            if any(contract != contracts[0] for contract in contracts):
                raise ValueError("DP state contracts differ")
            cfg.engine_contract = contracts[0]
    cfg.validate()
    return cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dp4_tp2.json")
    parser.add_argument("--log", default="logs/dp4_tp2_events.log")
    parser.add_argument("--output", default="configs/dp4_tp2_affinity.json")
    parser.add_argument("--cut-mode", choices=("fixed", "observed"), help="override hybrid-aware default")
    parser.add_argument("--workers", type=int, help="new topology; requires --served-model and --namespace")
    parser.add_argument("--served-model", help="new server alias; requires --workers and --namespace")
    store = parser.add_mutually_exclusive_group()
    store.add_argument(
        "--store-measurement",
        action="store_true",
        help="create the unpriced offload config from the tier-enabled 0.30 bootstrap",
    )
    store.add_argument("--store-costs", type=Path, help="bind a measured tier cost report to the same layout")
    parser.add_argument(
        "--namespace", help="new model/topology/precision identity; requires both other overrides"
    )
    args = parser.parse_args()
    config = Config.load(args.config)
    overrides = (args.workers, args.served_model, args.namespace)
    retargeting = any(value is not None for value in overrides)
    if retargeting:
        if any(value is None for value in overrides):
            parser.error("set --workers, --served-model and --namespace together")
        config = retarget_base(
            config, workers=args.workers, served_model=args.served_model, namespace=args.namespace
        )
        if Path(args.output).exists():
            parser.error("retarget output already exists; choose a new model-specific output path")
    config = generate_config(
        config,
        Path(args.log).read_text(encoding="utf-8"),
        store_measurement=args.store_measurement,
        store_costs=json.loads(args.store_costs.read_text()) if args.store_costs else None,
    )
    if args.cut_mode:
        config.cut_mode = args.cut_mode
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output).open("x" if retargeting else "w", encoding="utf-8") as stream:
        stream.write(json.dumps(config.to_dict(), indent=2))
    print(args.output)
