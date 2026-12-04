"""Sample scheduler-owned CPU metadata at native call boundaries; do not query a device or cache again."""

import atexit
import os
import time
from collections import OrderedDict
from functools import wraps

from .engine_state import EngineRegistry, EngineStateServer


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
    if scheduler.vllm_config.kv_transfer_config is not None:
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

    def sample():
        observe_pending()
        try:
            progress = request_progress(scheduler, retired)
        except Exception as exc:
            progress = dict(available=False, reason=type(exc).__name__ + ": " + str(exc))
        with registry.lock:
            registry.progress = progress

    take = scheduler.kv_cache_manager.take_events

    @wraps(take)
    def take_events(*args, **kwargs):
        observe_pending()
        return take(*args, **kwargs)

    schedule, update = scheduler.schedule, scheduler.update_from_output

    @wraps(schedule)
    def scheduled(*args, **kwargs):
        result = schedule(*args, **kwargs)
        sample()
        return result

    @wraps(update)
    def updated(*args, **kwargs):
        result = update(*args, **kwargs)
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
                server.close()

        scheduler.shutdown = closed
    return registry
