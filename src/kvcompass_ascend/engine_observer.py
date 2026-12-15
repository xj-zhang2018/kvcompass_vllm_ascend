"""Sample scheduler-owned CPU metadata at native call boundaries; do not query a device or cache again."""

import atexit
import json
import logging
import os
import time
from collections import OrderedDict
from functools import wraps
from inspect import signature

from .engine_state import EngineRegistry, EngineStateServer
from .store_load import configured_store_mode

LOG = logging.getLogger("vllm.kvcompass_ascend.engine_observer")


def trace_store_steps(output, rank):
    """Report the native connector's save plan after scheduling, without consuming any of its state."""
    if not output.num_scheduled_tokens:
        return
    cached = output.scheduled_cached_reqs
    phases = dict.fromkeys(set(cached.req_ids).difference(getattr(cached, "resumed_req_ids", ())), "running")
    phases.update((request.req_id, "new") for request in output.scheduled_new_reqs)
    metadata = getattr(output, "kv_connector_metadata", None)
    saves = {}
    for request in getattr(metadata, "requests", ()):
        saves.setdefault(request.req_id, []).append(
            {
                key: getattr(request, key, None)
                for key in ("can_save", "save_start_token", "save_end_token", "target_token_len")
            }
        )
    for request_id, count in output.num_scheduled_tokens.items():
        LOG.info(
            "KVCOMPASS_STORE_STEP %s",
            json.dumps(
                dict(
                    rank=rank,
                    request_id=request_id,
                    scheduled_tokens=count,
                    phase=phases.get(request_id, "unknown"),
                    saves=saves.get(request_id, []),
                ),
                separators=(",", ":"),
            ),
        )


def validate_offload_connector(scheduler, layout):
    config = scheduler.vllm_config.kv_transfer_config
    connector = getattr(scheduler, "connector", None)
    pool_scheduler = getattr(connector, "connector_scheduler", None)
    if (
        layout.get("vllm_abi") not in ("0.23.0", None)  # InspectAsyncScheduler emits None on vLLM 0.30.
        or config is None
        or config.kv_connector != "AscendStoreConnector"
        or config.kv_role != "kv_both"
        or type(connector).__module__
        != "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector"
        or type(connector).__name__ != "AscendStoreConnector"
        or getattr(connector, "backend_name", None) != "memcache"
        or getattr(connector, "use_layerwise", None) is not False
        or pool_scheduler is None
    ):
        raise ValueError(
            "offload EngineState requires a supported vLLM ABI and AscendStoreConnector kv_both with MemCache"
        )
    # The v0.23 connector checks Python truthiness. Legacy launchers passed strings.
    load_async = getattr(pool_scheduler, "load_async", None)
    if load_async is not True and load_async not in ("true", "false"):
        raise ValueError("offload EngineState requires non-layerwise asynchronous KV loads (load_async=true)")


def observe_offload_admission(scheduler, registry, progress=None):
    """Check actual scheduler calls before trusting local admission events."""
    manager = scheduler.kv_cache_manager
    allocate, cache = manager.allocate_slots, manager.cache_blocks
    allocation_signature = signature(allocate)
    if not {"num_external_computed_tokens", "delay_cache_blocks"} <= allocation_signature.parameters.keys():
        raise ValueError("unsupported vLLM external KV allocation signature")

    @wraps(allocate)
    def allocate_slots(request, num_new_tokens, *args, **kwargs):
        fields = (
            allocation_signature.bind_partial(request, num_new_tokens, *args, **kwargs).arguments
            if args
            else kwargs
        )
        if (
            registry.error is None
            and fields.get("num_external_computed_tokens", 0)
            and fields.get("delay_cache_blocks") is not True
        ):
            registry.fail(ValueError("external KV allocation bypassed deferred cache admission"))
        if progress is None:
            return allocate(request, num_new_tokens, *args, **kwargs)
        blocks = allocate(request, num_new_tokens, *args, **kwargs)
        external = fields.get("num_external_computed_tokens", 0)
        if blocks is not None and external and fields.get("delay_cache_blocks"):
            progress.allocated(request, external)
        return blocks

    @wraps(cache)
    def cache_blocks(request, *args, **kwargs):
        if (
            registry.error is None
            and getattr(request.status, "name", None) == "WAITING_FOR_REMOTE_KVS"
            and request.request_id not in scheduler.finished_recving_kv_req_ids
        ):
            registry.fail(ValueError("external KV cache admission preceded receive completion"))
        return cache(request, *args, **kwargs)

    manager.allocate_slots, manager.cache_blocks = allocate_slots, cache_blocks


def request_progress(scheduler, retired):
    now = time.monotonic()
    requests = scheduler.requests
    running = {r.request_id for r in scheduler.running}
    previous = set(retired.get("previous", ()))
    previous_counts = retired.get("preemptions", {})
    tombstones = retired.setdefault("ids", OrderedDict())
    for rid in previous - requests.keys():
        tombstones[rid] = (now, previous_counts.get(rid, 0))
    retired["previous"] = set(requests)
    while tombstones and (len(tombstones) > 8192 or now - next(iter(tombstones.values()))[0] > 30):
        tombstones.popitem(last=False)
    rows = []
    for rid, request in requests.items():
        # v0.30 counts scheduled asynchronous work optimistically. Subtract in-flight tokens.
        prompt = request.num_prompt_tokens
        scheduled = request.num_computed_tokens
        inflight = request.num_in_flight_tokens
        if any(type(v) is not int or v < 0 for v in (prompt, scheduled, inflight)):
            raise ValueError("invalid native host progress")
        completed = max(0, scheduled - inflight)
        rows.append(
            dict(
                request_id=rid,
                prompt_tokens=prompt,
                computed_tokens=min(prompt, completed),
                scheduled_tokens=scheduled,
                in_flight_tokens=inflight,
                remaining_prefill_tokens=max(0, prompt - completed),
                running=rid in running,
                preemptions=getattr(request, "num_preemptions", 0),
                supported_text=not any(
                    getattr(request, name, None)
                    for name in ("lora_request", "mm_features", "cache_salt", "prompt_embeds")
                ),
            )
        )
    retired["preemptions"] = {row["request_id"]: row["preemptions"] for row in rows}
    return dict(
        available=True,
        observed_monotonic=now,
        requests=rows,
        retired_request_ids=list(tombstones),
        preempted_request_ids=[rid for rid, (_, count) in tombstones.items() if count]
        + [row["request_id"] for row in rows if row["preemptions"]],
        scope="Completed host progress = scheduled minus in-flight; not measured NPU time",
    )


def install_engine_state(
    scheduler, layout, *, start_server=True, port=None, converter=None, max_nodes=262144
):
    if getattr(scheduler, "_kvcompass_engine_registry", None) is not None:
        return scheduler._kvcompass_engine_registry
    offload = layout.get("engine_state_offload", False)
    modern = str(layout.get("vllm_version", "")).split(".")[:2] == ["0", "30"]
    if offload:
        validate_offload_connector(scheduler, layout)
        if modern and {group["kind"] for group in layout["groups"]} == {"full_attention", "mamba"}:
            from .store_checkpoint import install_store_checkpoint_split
            from .store_checkpoint_progress import install_store_checkpoint_progress
            from .store_checkpoint_projection import install_store_checkpoint_projection

            pool = scheduler.connector.connector_scheduler
            granularity = pool.cache_transfer_granularity
            if install_store_checkpoint_split(scheduler, granularity):
                install_store_checkpoint_progress(pool)
                install_store_checkpoint_projection(scheduler)
                layout["store_checkpoint_split"] = dict(
                    transfer_granularity=granularity, tail_tokens=max(1, scheduler.num_prefill_lookahead)
                )
    elif scheduler.vllm_config.kv_transfer_config is not None:
        raise ValueError("engine state supports standalone local HBM only")
    if converter is None:
        from msgspec.structs import asdict

        def converter(event):
            # Named fields are stable across map/array wire formats. Keep binary hashes as bytes.
            return {"type": type(event).__struct_config__.tag, **asdict(event)}

    registry = EngineRegistry(layout, max_nodes=max_nodes)
    pools = {scheduler.kv_cache_manager.block_pool}
    pools.update(m.block_pool for m in scheduler.kv_cache_manager.coordinator.single_type_managers)
    if any(not pool.enable_kv_cache_events for pool in pools):
        raise ValueError("authoritative engine state requires native KV cache events on every pool")
    store_progress = None
    if (offload and modern) or registry.contract.get("native_hbm"):
        # A connector-free deployment can use the same phase samples and
        # decode cadence. It never installs allocation or receive hooks.
        if configured_store_mode() in ("phases", "adaptive"):
            from .store_progress import StoreProgress

            store_progress = StoreProgress(native_hbm=not offload)
    if offload:
        admission = store_progress
        if (
            modern
            and configured_store_mode() == "baseline"
            and os.getenv("KVCOMPASS_ACTIVE_PASSTHROUGH") == "1"
        ):
            from .measure_receive import install_receive_probe

            admission = install_receive_probe(scheduler, registry)
        observe_offload_admission(scheduler, registry, admission)
        registry.progress = {"available": False, "reason": "store progress disabled"}
    cursors, retired = {}, {}

    def observe_pending():
        try:
            for pool in pools:
                if getattr(pool, "_kvcompass_event_adapter_errors", 0):
                    raise ValueError("sparse event adapter failed; registry cannot certify coverage")
                queue = pool.kv_event_queue
                previous, count = cursors.get(id(pool), (None, 0))
                first = count if previous is queue else 0
                if first > len(queue):
                    raise ValueError("native cache queue truncated outside the observed drain")
                if first < len(queue):
                    registry.ingest([converter(event) for event in queue[first:]])
                cursors[id(pool)] = (queue, len(queue))
        except Exception as exc:
            registry.fail(exc)

    def sample(*, completed_step=None):
        observe_pending()
        if offload and store_progress is None:
            return
        try:
            if store_progress is not None:
                progress = store_progress.sample(scheduler, completed_step=completed_step)
            else:
                progress = request_progress(scheduler, retired)
        except Exception as exc:
            progress = dict(available=False, reason=type(exc).__name__ + ": " + str(exc))
        # Values are detached from scheduler objects. The server reads one
        # immutable snapshot reference. Never block decode on a tier refresh.
        registry.progress = progress

    take = scheduler.kv_cache_manager.take_events

    @wraps(take)
    def take_events(*args, **kwargs):
        observe_pending()
        return take(*args, **kwargs)

    schedule, update = scheduler.schedule, scheduler.update_from_output
    trace_steps = offload and os.getenv("KVCOMPASS_TRACE_STORE_STEPS", "0") == "1"

    @wraps(schedule)
    def scheduled(*args, **kwargs):
        result = schedule(*args, **kwargs)
        if trace_steps:
            try:
                trace_store_steps(result, layout["rank"])
            except Exception:
                # Probe logs are best effort. Never change the native output or fail an EngineCore step.
                pass
        if store_progress is not None and store_progress.unchanged_decode(result):
            # Scheduling another round only advances optimistic counters. Do not
            # rebuild every row twice. Cache admissions are still synchronous.
            observe_pending()
        else:
            sample()
        return result

    @wraps(update)
    def updated(*args, **kwargs):
        if offload and registry.error is None:
            model_output = args[1] if len(args) > 1 else kwargs.get("model_runner_output")
            connector_output = getattr(model_output, "kv_connector_output", None)
            if getattr(connector_output, "invalid_block_ids", None):
                registry.fail(ValueError("connector reported invalid blocks during KV receive"))
        result = update(*args, **kwargs)
        if store_progress is not None:
            output = args[0] if args else kwargs.get("scheduler_output")
            sample(completed_step=getattr(output, "num_scheduled_tokens", {}))
        else:
            sample()
        return result

    scheduler.kv_cache_manager.take_events = take_events
    scheduler.schedule, scheduler.update_from_output = scheduled, updated
    for pool in pools:
        reset = pool.reset_prefix_cache

        def observed_reset(*args, _original=reset, **kwargs):
            result = _original(*args, **kwargs)
            observe_pending()
            return result

        pool.reset_prefix_cache = wraps(reset)(observed_reset)
    if registry.contract.get("ssd_enabled"):
        from .store_tiers import install_store_tier_observer

        registry.tier_observer = install_store_tier_observer(scheduler, registry)
        atexit.register(registry.tier_observer.close)
    scheduler._kvcompass_engine_registry = registry
    sample()
    if start_server:
        if port is None:
            base = int(os.environ.get("KVCOMPASS_ENGINE_STATE_BASE_PORT", "7557"))
            port = base + layout["rank"]
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("invalid engine state port")
        server = EngineStateServer(registry, port)
        server.start()
        scheduler._kvcompass_engine_state_server = server
        atexit.register(server.close)
        shutdown = scheduler.shutdown

        @wraps(shutdown)
        def closed(*args, **kwargs):
            try:
                return shutdown(*args, **kwargs)
            finally:
                if registry.tier_observer is not None:
                    registry.tier_observer.close()
                server.close()

        scheduler.shutdown = closed
    return registry
