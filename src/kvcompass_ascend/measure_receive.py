"""Measure admission-to-receive wait on the isolated 0.30 host_shm calibration service."""

import os
import time
from functools import wraps

from .engine_subscriber import StateClient
from .store_media import MODE_ENV, SHM, SHM_FULL


class _ReceiveProbe:
    """One external request at a time. Keep evidence past the one-token request's retirement."""

    def __init__(self, registry):
        self.registry = registry
        self.registry.measure_receive = None
        self.request = None

    def allocated(self, request, tokens):
        # The allocation succeeded with delay_cache_blocks, immediately before
        # connector.update_state_after_alloc. No network or device call here.
        started = time.monotonic_ns()
        previous = self.registry.measure_receive
        row = dict(
            rank=self.registry.rank,
            engine_epoch=self.registry.epoch,
            generation=self.registry.clear_generation,
            request_id=request.request_id,
            prompt_tokens=request.num_prompt_tokens,
            external_tokens=tokens,
            started_ns=started,
            completed_ns=None,
        )
        if previous and previous["request_id"] == request.request_id:
            row["error"] = "repeated_receive_allocation"
        elif self.request is not None and self.request.status.name == "WAITING_FOR_REMOTE_KVS":
            row["error"] = "overlapping_receives"
        elif getattr(request, "num_preemptions", 0):
            row["error"] = "preempted_receive"
        self.request = request
        self.registry.measure_receive = row

    def observe(self, scheduler, connector=None):
        row = self.registry.measure_receive
        if row is None or row.get("error"):
            return
        rid = row["request_id"]
        status = self.request.status.name
        if getattr(self.request, "num_preemptions", 0) or status == "PREEMPTED":
            self.registry.measure_receive = dict(row, error="preempted_receive")
        elif (
            rid in (getattr(connector, "failed_recving", None) or ())
            or rid in getattr(scheduler, "failed_recving_kv_req_ids", ())
            or status in ("FINISHED_ABORTED", "FINISHED_ERROR")
        ):
            self.registry.measure_receive = dict(row, error="failed_receive")
        elif rid in (getattr(connector, "finished_recving", None) or ()) or (
            row["completed_ns"] is None and rid in scheduler.finished_recving_kv_req_ids
        ):
            # The scheduler's accepted receive set survives worker output
            # consumption. A raw worker announcement alone is insufficient.
            if (
                row["completed_ns"] is not None
                or status != "WAITING_FOR_REMOTE_KVS"
                or scheduler.requests.get(rid) is not self.request
                or rid not in scheduler.finished_recving_kv_req_ids
            ):
                self.registry.measure_receive = dict(row, error="ambiguous_receive")
            else:
                self.registry.measure_receive = dict(row, completed_ns=time.monotonic_ns())


def install_receive_probe(scheduler, registry):
    if (
        os.getenv(MODE_ENV) not in (SHM, SHM_FULL)
        or os.getenv("KVCOMPASS_INPROCESS_MODE") != "active"
        or registry.contract.get("ssd_enabled")
    ):
        return None
    probe = _ReceiveProbe(registry)
    schedule, update = scheduler.schedule, scheduler.update_from_output
    cache = scheduler.kv_cache_manager.cache_blocks

    @wraps(cache)
    def admitted(request, *args, **kwargs):
        # Last possible confirmation before _update_waiting_for_remote_kv
        # consumes the native success/failure sets. Never overwrite a time
        # already recorded at update_from_output.
        if request is probe.request and request.status.name == "WAITING_FOR_REMOTE_KVS":
            probe.observe(scheduler)
        return cache(request, *args, **kwargs)

    @wraps(schedule)
    def scheduled(*args, **kwargs):
        result = schedule(*args, **kwargs)
        probe.observe(scheduler)  # Also reject preemption after a successful receive.
        return result

    @wraps(update)
    def updated(*args, **kwargs):
        result = update(*args, **kwargs)
        output = args[1] if len(args) > 1 else kwargs.get("model_runner_output")
        probe.observe(scheduler, getattr(output, "kv_connector_output", None))
        return result

    scheduler.schedule, scheduler.update_from_output = scheduled, updated
    scheduler.kv_cache_manager.cache_blocks = admitted
    return probe


def _identity(rank, epoch, request_id, since_ns, until_ns, prompt_tokens, external_tokens):
    if (
        type(rank) is not int
        or rank < 0
        or not all(isinstance(v, str) and v for v in (epoch, request_id))
        or not all(type(v) is int for v in (since_ns, until_ns, prompt_tokens, external_tokens))
        or not 0 < since_ns < until_ns
        or not 0 < external_tokens < prompt_tokens
    ):
        raise ValueError("invalid receive identity or observation window")
    return dict(
        rank=rank,
        engine_epoch=epoch,
        request_id=request_id,
        prompt_tokens=prompt_tokens,
        external_tokens=external_tokens,
    )


def _validate(record, identity, since_ns, until_ns, *, allow_missing=False):
    if (
        not isinstance(record, dict)
        or record.get("error")
        or any(type(record.get(k)) is not type(v) or record[k] != v for k, v in identity.items())
    ):
        raise ValueError("receive does not belong to this request, engine or token range")
    start, end = record.get("started_ns"), record.get("completed_ns")
    if type(start) is not int or not since_ns <= start < until_ns:
        raise ValueError("receive allocation outside request window")
    if allow_missing and "completed_ns" in record and end is None and "load_elapsed_ms" not in record:
        return None
    if type(end) is not int or not start < end <= until_ns:
        raise ValueError("receive completion outside request window")
    elapsed = (end - start) / 1_000_000
    if "load_elapsed_ms" in record and (
        type(record["load_elapsed_ms"]) not in (int, float) or record["load_elapsed_ms"] != elapsed
    ):
        raise ValueError("receive duration differs from the observed monotonic timestamps")
    return dict(identity, started_ns=start, completed_ns=end, load_elapsed_ms=elapsed)


def validate_receive(record, rank, epoch, request_id, since_ns, until_ns, prompt_tokens, external_tokens):
    """Recheck serialized evidence offline, without querying the live service."""
    identity = _identity(rank, epoch, request_id, since_ns, until_ns, prompt_tokens, external_tokens)
    return _validate(record, identity, since_ns, until_ns)


async def read_receive(cfg, rank, epoch, request_id, since_ns, until_ns, prompt_tokens, external_tokens):
    """An absent asynchronous observation is never a measured zero-duration transfer."""
    identity = _identity(rank, epoch, request_id, since_ns, until_ns, prompt_tokens, external_tokens)
    client = StateClient(cfg, rank)
    try:
        reply = await client.call(dict(op="measure_receive", epoch=epoch, request_id=request_id))
    finally:
        client.close()
    if "receive" not in reply:
        raise ValueError("missing receive protocol response")
    if reply["receive"] is None:
        return None
    return _validate(reply["receive"], identity, since_ns, until_ns, allow_missing=True)
