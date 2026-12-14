"""Startup layout inspection and event observation, preserving AsyncScheduler.

Opt in using --scheduler-cls kvcompass_ascend.diagnostics.InspectAsyncScheduler.
This module is imported only by the vLLM engine, never by the CPU router.
"""

import hashlib
import json
import multiprocessing
import os
import time
import uuid
from pathlib import Path

import vllm
from vllm.logger import init_logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.kv_cache_interface import get_kv_cache_spec_kind

from .cache_lookup_observer import install_cache_lookup_observer
from .cache_replacement import configure_cache_replacement
from .checkpoint_observer import install_checkpoint_observer
from .engine_events import enable_local_pool_events, install_pool_event_adapter
from .hybrid_retention import configure_retention
from .layout import capacity_profile, resolve_dp_rank, resolve_global_dp_size
from .store_media import LOCAL, MODE_ENV


class InspectAsyncScheduler(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        vllm_version = getattr(vllm, "__version__", None)
        legacy = vllm_version is not None and vllm_version.split("+", 1)[0] == "0.23.0"
        retention = os.environ.get("KVCOMPASS_HYBRID_RETENTION", "observe")
        replacement = os.environ.get("KVCOMPASS_CACHE_REPLACEMENT", "native")
        if legacy and (
            retention != "observe"
            or replacement != "native"
            or os.environ.get("KVCOMPASS_TRACE_CHECKPOINTS", "0") == "1"
        ):
            raise ValueError(
                "vLLM 0.23.0 requires observe retention, native replacement and checkpoint trace off"
            )
        groups = []
        for index, group in enumerate(self.kv_cache_config.kv_cache_groups):
            spec = group.kv_cache_spec
            kind = get_kv_cache_spec_kind(spec)
            groups.append(
                {
                    "group_idx": index,
                    "kind": getattr(kind, "value", str(kind)),
                    "class": type(spec).__name__,
                    "block_size": spec.block_size,
                    "layers": len(group.layer_names),
                    "page_size_bytes": spec.page_size_bytes,
                    "dtype": str(spec.dtype) if getattr(spec, "dtype", None) is not None else None,
                    "state_dtypes": [str(dtype) for dtype in getattr(spec, "dtypes", ())],
                    "state_content_size_bytes": getattr(spec, "state_content_size_bytes", None),
                    "prefill_checkpoint_alignment": getattr(spec, "prefill_checkpoint_alignment", None),
                    "num_prefill_checkpoint_blocks": getattr(spec, "num_prefill_checkpoint_blocks", None),
                }
            )
        process_name = multiprocessing.current_process().name
        rank, rank_source = resolve_dp_rank(self.parallel_config, process_name)
        global_dp_size, global_dp_size_source = resolve_global_dp_size(
            os.environ.get("KVCOMPASS_GLOBAL_DP_SIZE")
        )
        model_path = Path(str(getattr(self.vllm_config.model_config, "model", "unknown")))
        model_config_path = model_path / "config.json"
        config_sha = (
            hashlib.sha256(model_config_path.read_bytes()).hexdigest()
            if model_config_path.is_file()
            else None
        )
        coordinator = self.kv_cache_manager.coordinator
        if legacy:
            hit_alignment = getattr(coordinator, "lcm_block_size", coordinator.scheduler_block_size)
        else:
            # v0.30 UnitaryKVCacheCoordinator passes its block_size directly;
            # the hybrid coordinator exposes the effective (possibly finer) alignment.
            hit_alignment = getattr(coordinator, "_cache_hit_alignment_tokens", None)
            if hit_alignment is None and len(groups) == 1:
                hit_alignment = getattr(coordinator, "block_size", None)
        speculative = getattr(self.vllm_config, "speculative_config", None)
        compilation = getattr(self.vllm_config, "compilation_config", None)
        graph = getattr(compilation, "cudagraph_mode", None)
        record = {
            # Performance provenance is separate from the cache layout contract.
            "execution": {
                "enforce_eager": getattr(self.vllm_config.model_config, "enforce_eager", None),
                "cudagraph_mode": str(graph).rsplit(".", 1)[-1] if graph is not None else None,
                "speculative_enforce_eager": getattr(speculative, "enforce_eager", None),
                "num_speculative_tokens": getattr(speculative, "num_speculative_tokens", None),
            },
            "vllm_version": vllm_version,
            "vllm_abi": "0.23.0" if legacy else None,
            "engine_epoch": uuid.uuid4().hex,
            "engine_started_monotonic_ns": time.monotonic_ns(),
            "rank": rank,
            "rank_source": rank_source,
            "configured_rank": self.parallel_config.data_parallel_rank,
            "process_name": process_name,
            "pid": os.getpid(),
            "dp_size": getattr(self.parallel_config, "data_parallel_size", None),
            "dp_size_scope": "engine_process",
            "global_dp_size": global_dp_size,
            "global_dp_size_source": global_dp_size_source,
            "tp_size": getattr(self.parallel_config, "tensor_parallel_size", None),
            "model_identity": {
                "model": str(getattr(self.vllm_config.model_config, "model", "unknown")),
                "dtype": str(getattr(self.vllm_config.model_config, "dtype", "unknown")),
                "quantization": getattr(self.vllm_config.model_config, "quantization", None),
                "config_sha256": config_sha,
            },
            "runtime_limits": {
                "max_num_seqs": getattr(self.scheduler_config, "max_num_seqs", None),
                "max_num_batched_tokens": self.scheduler_config.max_num_batched_tokens,
                # v0.30 SchedulerConfig accepts max_model_len as an InitVar.
                "max_model_len": self.vllm_config.model_config.max_model_len,
            },
            "groups": groups,
            "mamba_cache_mode": self.cache_config.mamba_cache_mode,
            "enable_prefix_caching": self.cache_config.enable_prefix_caching,
            "sparse_event_adapter": True,
            "mamba_fine_grained_prefix_cache": getattr(self, "mamba_fine_grained_prefix_cache", None),
            "cache_lookup_trace": os.environ.get("KVCOMPASS_TRACE_CACHE_LOOKUPS", "0") == "1",
            "cache_group_trace": os.environ.get("KVCOMPASS_TRACE_CACHE_GROUPS", "0") == "1",
            "checkpoint_trace": os.environ.get("KVCOMPASS_TRACE_CHECKPOINTS", "0") == "1",
            "cache_geometry": {
                "hash_block_size": self.kv_cache_manager.block_pool.hash_block_size,
                "scheduler_block_size": self.kv_cache_manager.coordinator.scheduler_block_size,
                "hit_alignment_tokens": hit_alignment,
                "max_num_batched_tokens": self.scheduler_config.max_num_batched_tokens,
                "manager_classes": [
                    type(m).__name__ for m in self.kv_cache_manager.coordinator.single_type_managers
                ],
                "internal_prefill_checkpoint_scope": "Extra checkpoints inside a chunk; "
                "zero does not disable chunk-end Mamba states",
            },
        }
        record["checkpoint_retention"] = configure_retention(self, groups, retention)
        record["cache_replacement"] = configure_cache_replacement(
            self,
            groups,
            replacement,
            float(os.environ.get("KVCOMPASS_CACHE_PROTECTED_FRACTION", "0.2")),
        )
        try:
            record["capacity"] = capacity_profile(self.kv_cache_config, self.vllm_config)
        except Exception as exc:
            record["capacity"] = {"available": False, "error": type(exc).__name__ + ": " + str(exc)}
        pools = {self.kv_cache_manager.block_pool}
        pools.update(manager.block_pool for manager in self.kv_cache_manager.coordinator.single_type_managers)
        checkpoint_groups = [group["group_idx"] for group in groups if group["kind"] == "mamba"]
        full_groups = [group["group_idx"] for group in groups if group["kind"] == "full_attention"]
        for pool in pools:
            install_pool_event_adapter(pool, checkpoint_groups, full_groups=full_groups if not legacy else ())
        state_enabled = os.environ.get("KVCOMPASS_ENGINE_STATE_ENABLED", "1")
        if state_enabled not in ("0", "1"):
            raise ValueError("KVCOMPASS_ENGINE_STATE_ENABLED must be 0/1")
        state_offload = os.environ.get("KVCOMPASS_ENGINE_STATE_OFFLOAD", "0")
        if state_offload not in ("0", "1"):
            raise ValueError("KVCOMPASS_ENGINE_STATE_OFFLOAD must be 0/1")
        record["engine_state_enabled"] = state_enabled == "1"
        if state_offload == "1":
            if not record["engine_state_enabled"]:
                raise ValueError("KVCOMPASS_ENGINE_STATE_OFFLOAD requires KVCOMPASS_ENGINE_STATE_ENABLED=1")
            record["engine_state_offload"] = True
        local_events = os.environ.get("KVCOMPASS_ENGINE_STATE_LOCAL_EVENTS", "0")
        standalone = os.environ.get(MODE_ENV) == LOCAL
        if standalone:
            if (
                state_enabled != "1"
                or state_offload != "0"
                or local_events != "1"
                or str(vllm_version).split(".")[:2] != ["0", "30"]
            ):
                raise ValueError("local HBM requires vLLM 0.30 and local EngineState events without offload")
            record["native_hbm"] = True
            record["engine_state_offload"] = False
            record["ssd_enabled"] = False
        if local_events not in ("0", "1"):
            raise ValueError("KVCOMPASS_ENGINE_STATE_LOCAL_EVENTS must be 0/1")
        if local_events == "1":
            if not standalone and (state_offload != "1" or legacy):
                raise ValueError("local pool events require modern offload EngineState")
            enable_local_pool_events(self, pools, standalone=standalone)
            record["engine_state_event_source"] = "local_block_pools"
            if not standalone:
                record["ascend_store_kv_events"] = self.connector.connector_scheduler.enable_kv_events
            record["prefix_caching_hash_algo"] = self.cache_config.prefix_caching_hash_algo
        tier_flag = os.environ.get("KVCOMPASS_SSD_ENABLED", "0")
        if tier_flag not in ("0", "1") or (tier_flag == "1" and state_offload != "1"):
            raise ValueError("KVCOMPASS_SSD_ENABLED requires 0/1 and offload EngineState when enabled")
        if not standalone and (tier_flag == "1" or local_events == "1"):
            pool_scheduler = getattr(getattr(self, "connector", None), "connector_scheduler", None)
            record["cache_transfer_granularity"] = getattr(pool_scheduler, "cache_transfer_granularity", None)
        if tier_flag == "1":
            record["ssd_enabled"] = True
        if standalone or tier_flag == "1":
            # Native managers own the EAGLE/MTP decision, even without a connector.
            managers = self.kv_cache_manager.coordinator.single_type_managers
            record["eagle_full_group_ids"] = [
                g["group_idx"]
                for g in groups
                if g["kind"] == "full_attention" and managers[g["group_idx"]].use_eagle
            ]
            if not legacy and not standalone:
                # v0.30 passes only the block-aligned local hit to AscendStore.
                record["store_hbm_prefix_alignment"] = self.block_size
                record["store_use_eagle"] = pool_scheduler.use_eagle
        key_flag = os.environ.get("KVCOMPASS_CALIBRATION_KEYS", "0")
        if key_flag not in ("0", "1") or (key_flag == "1" and state_offload != "1"):
            raise ValueError("KVCOMPASS_CALIBRATION_KEYS requires 0/1 and offload EngineState when enabled")
        if key_flag == "1":
            from .store_tiers import checked_store_key_prefixes

            prefixes = checked_store_key_prefixes(self, groups, record["cache_geometry"]["hash_block_size"])
            record["store_key_prefixes"] = {str(g): keys for g, keys in prefixes.items()}
        if state_enabled == "1":
            from .engine_observer import install_engine_state

            install_engine_state(self, record)
        if record["checkpoint_trace"]:
            trace_logger = init_logger("vllm.kvcompass_ascend.checkpoint")
            install_checkpoint_observer(
                self,
                rank,
                record["engine_epoch"],
                groups,
                lambda detail: trace_logger.info("KVCOMPASS_CHECKPOINT_TRACE %s", json.dumps(detail)),
            )
        if os.environ.get("KVCOMPASS_TRACE_CACHE_LOOKUPS", "0") == "1":
            logger = init_logger("vllm.kvcompass_ascend.cache_lookup")
            install_cache_lookup_observer(
                self.kv_cache_manager,
                rank,
                lambda detail: logger.info("KVCOMPASS_CACHE_LOOKUP %s", json.dumps(detail)),
                group_trace=record["cache_group_trace"],
                engine_epoch=record["engine_epoch"],
            )
        init_logger("vllm.kvcompass_ascend.diagnostics").info("KVCOMPASS_LAYOUT %s", json.dumps(record))
