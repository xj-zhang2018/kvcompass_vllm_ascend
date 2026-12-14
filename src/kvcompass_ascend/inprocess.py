"""API-local shadow/active selection, with native dispatch and lifecycle ownership."""

import asyncio
import json
import logging
import os
import time
from collections import Counter, deque
from dataclasses import replace
from pathlib import Path

import httpx

from . import __version__
from .active import (
    DEFAULT_MAX_QUERY_CUTS,
    PhaseReservations,
    active_guard,
    admission_mode,
    affinity_admission,
    measured_us,
    native_inflight_counts,
    native_lb_view,
    validate_options,
)
from .events import Discovery, EventSubscriber
from .index import DRAM, SSD, make_index
from .inflight_prefix import InflightPrefixes
from .native_build import save_progress
from .policy import RouterPolicy
from .prefix_learning import PrefixLearning
from .prefix_opportunity import sketch
from .runtime_probe import RuntimeTimings
from .shared_store import verified_observation
from .store_admission import producer_hint
from .store_confidence import routing_verified
from .store_joint import joint_select

LOG = logging.getLogger(__name__)


def supported_request(request, *, ignore_explicit=False):
    if not ignore_explicit and getattr(request, "data_parallel_rank", None) is not None:
        return "explicit_rank"
    for field in ("pooling_params", "lora_request", "cache_salt", "prompt_embeds", "prompt_is_token_ids"):
        if getattr(request, field, None) is not None:
            return field
    if getattr(request, "mm_features", None):
        return "mm_features"
    for field in ("resumable", "session_id", "abort_immediately"):
        if getattr(request, field, None):
            return field
    params = getattr(request, "sampling_params", None)
    if params is None or getattr(params, "extra_args", None):
        return "sampling_params"
    tokens = getattr(request, "prompt_token_ids", None)
    return None if isinstance(tokens, list) and tokens else "prompt_token_ids"


class InProcessRuntime:
    """All state is API-local. Pending records contain lengths, never token arrays."""

    def __init__(
        self,
        cfg,
        journal,
        status_path,
        audit,
        *,
        mode="shadow",
        store_routing="baseline",
        max_pending=8192,
        journal_capacity=16384,
        budget_ms=10.0,
        max_prompt_tokens=262144,
        max_query_cuts=DEFAULT_MAX_QUERY_CUTS,
        disable_file=None,
        passthrough=False,
        prefix_audit_alignment=0,
        prefix_learning_mode="off",
        prefix_learning_alignment=0,
    ):
        cfg.validate()
        if (cfg.cpu_enabled and not cfg.ssd_enabled) or cfg.migration_enabled:
            raise ValueError(
                "in-process requires cpu_enabled=false outside verified store tiers; migration must be off"
            )
        if cfg.policy == "internal":
            raise ValueError("use off/shadow for the native baseline; active requires a selection policy")
        if mode not in ("shadow", "active"):
            raise ValueError("runtime mode must be shadow or active")
        if type(passthrough) is not bool or (passthrough and mode != "active"):
            raise ValueError("passthrough must be boolean and requires active lifecycle")
        if (
            type(prefix_audit_alignment) is not int
            or prefix_audit_alignment < 0
            or (prefix_audit_alignment and not passthrough)
        ):
            raise ValueError("prefix audit requires nonnegative integer alignment and passthrough")
        if cfg.load_model == "calibrated_phase" and mode != "active":
            raise ValueError("calibrated phase model requires in-process active lifecycle tracking")
        if cfg.affinity_admission_enabled and mode != "active":
            raise ValueError("affinity admission requires in-process active mode")
        if cfg.prefill_reservation_release == "completion" and mode != "active":
            raise ValueError("completion reservation requires in-process active mode")
        if cfg.hbm_load_mode != "off" and mode != "active":
            raise ValueError("engine-progress cost observation requires active lifecycle tracking")
        if cfg.hbm_load_mode != "off" and (passthrough or prefix_learning_mode != "off"):
            raise ValueError("keep progress costs separate from passthrough and prefix-learning experiments")
        if prefix_learning_mode not in ("off", "observe", "active"):
            raise ValueError("prefix learning accepts off/observe/active")
        if prefix_learning_mode != "off" and not (
            mode == "active"
            and cfg.workers >= 2
            and not passthrough
            and prefix_audit_alignment == 0
            and cfg.policy == "kvcompass"
            and cfg.load_model == "legacy"
            and cfg.phase_load_model is None
            and len(set(cfg.beta_ms_per_token)) == 1
            and cfg.index_backend == "exact"
            and cfg.affinity_enabled
            and not cfg.affinity_admission_enabled
            and cfg.prefill_reservation_release == "first_token"
            and "checkpoint" in cfg.group_modes.values()
            and type(prefix_learning_alignment) is int
            and prefix_learning_alignment > 0
        ):
            raise ValueError("prefix learning requires active legacy exact hybrid V5 and explicit alignment")
        if prefix_learning_mode == "off" and prefix_learning_alignment != 0:
            raise ValueError("prefix learning alignment requires observe/active mode")
        validate_options(budget_ms, max_prompt_tokens, max_query_cuts)
        self.mode = mode
        self.passthrough = passthrough
        self.prefix_audit_alignment = prefix_audit_alignment
        self.timings = RuntimeTimings()
        self.preemption_counts = None
        self.preemption_scrape_start_ns = None
        self.prefix_learning_mode = prefix_learning_mode
        self.prefix_learning = (
            PrefixLearning(cfg.workers, prefix_learning_alignment, ttl_s=cfg.metadata_ttl_s)
            if prefix_learning_mode != "off"
            else None
        )
        self.budget_ms, self.max_prompt_tokens, self.max_query_cuts = (
            budget_ms,
            max_prompt_tokens,
            max_query_cuts,
        )
        self.disable_file = Path(disable_file).resolve() if disable_file else None
        self.active_disabled_by_file = bool(self.disable_file and self.disable_file.is_file())
        self.cfg = cfg
        self.discovery = Discovery(
            cfg,
            make_index(cfg),
            on_invalidate=lambda detail: self.emit("discovery_invalidation", **detail),
            require_layout=cfg.engine_state_enabled,
        )
        self.policy = RouterPolicy(cfg, self.discovery, store_routing=store_routing)
        self.policy.profile_enabled = True
        self.policy.trusted_token_ids = True
        if (
            mode == "active"
            and store_routing == "adaptive"
            and not passthrough
            and cfg.policy == "kvcompass"
            and not cfg.affinity_admission_enabled
            and not self.prefix_learning
        ):
            self.policy.inflight_prefixes = InflightPrefixes(
                cfg.workers, max_keys=cfg.index_capacity, ttl_s=cfg.metadata_ttl_s
            )
        self.phases = PhaseReservations(self.policy)
        self.journal, self.status_path = Path(journal), Path(status_path)
        self.audit = audit
        self.vllm_abi = audit.get("vllm_abi")
        engine_abi = (cfg.engine_contract or {}).get("vllm_abi")
        if engine_abi is not None and engine_abi != self.vllm_abi:
            raise ValueError("configured engine layout ABI differs from API selector ABI")
        self.max_pending, self.journal_capacity = max_pending, journal_capacity
        self.pending = {}
        self.rows = deque()
        self.counters = Counter()
        self.tasks = []
        self.started_at = time.time()
        self.last_error = None
        self.native_pending = 0
        self.native_engine_inflight = []
        self.closed = False
        self.client_verified = False
        recovery = os.environ.get("KVCOMPASS_RECOVERY_REQUEST_FILE")
        self.recovery_file = Path(recovery) if recovery else None
        self.last_recovery_nonce = None
        self.preemptions_seen = {}
        self.emit(
            "start",
            **self.discovery.media_scope,
            store_routing=self.policy.store_routing,
            config_sha256=cfg.fingerprint(),
            audit=audit,
            passthrough=passthrough,
            prefix_audit_alignment=prefix_audit_alignment,
            prefix_learning_mode=prefix_learning_mode,
            prefix_learning_alignment=prefix_learning_alignment,
        )

    def emit(self, kind, **fields):
        if len(self.rows) >= self.journal_capacity:
            self.counters["journal_dropped"] += 1
            return
        self.rows.append(
            {
                "type": kind,
                "mode": self.mode,
                "pid": os.getpid(),
                "time": time.time(),
                "monotonic_ns": time.monotonic_ns(),
                **fields,
            }
        )

    def start(self):
        loop = asyncio.get_running_loop()
        self.tasks = [loop.create_task(self._metrics()), loop.create_task(self._maintenance())]
        self.tasks += [loop.create_task(self._subscribe(rank)) for rank in range(self.cfg.workers)]
        for task in self.tasks:
            task.add_done_callback(self._task_done)

    def _task_done(self, task):
        if not task.cancelled() and task.exception() is not None:
            self.error("background_task", task.exception())

    async def _subscribe(self, rank):
        if self.cfg.engine_state_enabled:
            from .engine_subscriber import EngineStateSubscriber

            await EngineStateSubscriber(
                self.cfg, self.discovery, rank, on_progress=self.engine_progress
            ).run()
        else:
            await EventSubscriber(self.cfg, self.discovery, rank).run()

    def engine_progress(self, rank, snapshot):
        self.policy.update_engine_progress(rank, snapshot)
        epoch = snapshot["engine_epoch"]
        for rid in snapshot.get("preempted_request_ids", []):
            if rid in self.pending and self.pending[rid]["dispatch_rank"] == rank:
                self.pending[rid]["preempted"] = True
                if self.policy.inflight_prefixes is not None:
                    self.policy.inflight_prefixes.remove(rid)
            key = (epoch, rid)
            if key not in self.preemptions_seen:
                self.preemptions_seen[key] = None
                self.emit("engine_preemption", request_id=rid, engine_index=rank, engine_epoch=epoch)
                if len(self.preemptions_seen) > 8192:
                    self.preemptions_seen.pop(next(iter(self.preemptions_seen)))

    async def _metrics(self):
        # Periodic telemetry only. Dispatch does no HTTP, rendering or tokenization.
        async with httpx.AsyncClient(base_url=self.cfg.upstream, trust_env=False, timeout=2) as client:
            while True:
                try:
                    scrape_start_ns = time.monotonic_ns()
                    response = await client.get("/metrics")
                    response.raise_for_status()
                    self.policy.update_metrics(response.text)
                    self.observe_preemptions(scrape_start_ns)
                except (httpx.HTTPError, ValueError, KeyError) as exc:
                    self.policy.metrics_error = type(exc).__name__ + ": " + str(exc)
                wake = time.monotonic() + self.cfg.metrics_period_s
                await asyncio.sleep(self.cfg.metrics_period_s)
                self.timings.record("metrics_loop_wakeup_lag", max(0, time.monotonic() - wake) * 1e6)

    def observe_preemptions(self, scrape_start_ns=None):
        tracker = self.policy.cache_pressure
        if "preemptions" in tracker.errors or "preemptions" not in tracker.states:
            return
        latest = list(tracker.states["preemptions"]["latest"])
        if latest != self.preemption_counts:
            self.emit(
                "preemption_sample",
                previous=self.preemption_counts,
                counts=latest,
                previous_scrape_start_ns=self.preemption_scrape_start_ns,
            )
            self.preemption_counts = latest
        self.preemption_scrape_start_ns = (
            scrape_start_ns if scrape_start_ns is not None else time.monotonic_ns()
        )

    async def _maintenance(self):
        while True:
            try:
                self.poll_control()
                self.discovery.expire()
                now = time.monotonic()
                for rid, record in list(self.pending.items()):
                    if now - record["started"] > self.cfg.request_timeout_s + 30:
                        self.pending.pop(rid)
                        self.release(rid, "tracking_expired")
                        self.counters["tracking_expired"] += 1
                        self.emit("tracking_expired", request_id=rid)
                        if self.mode == "active":
                            self.error("tracking", RuntimeError("request tracking expired; active disabled"))
                self.flush()
            except Exception as exc:
                self.error("maintenance", exc)
            await asyncio.sleep(1)

    def error(self, where, exc):
        self.last_error = where + ": " + type(exc).__name__ + ": " + str(exc)
        self.counters["observer_errors"] += 1
        LOG.warning("KVCOMPASS_SHADOW %s", self.last_error)

    def attach_client(self, client):
        if (
            client.client_count != 1
            or client.client_index != 0
            or client.engine_ranks_managed != list(range(self.cfg.workers))
            or len(client.core_engines) != self.cfg.workers
        ):
            raise ValueError("R2/R3 supports one API client and fixed internal DP ranks 0..workers-1")
        self.client_verified = True

    def before_select(self, client, request):
        self.attach_client(client)
        start = time.perf_counter_ns()
        bypass = supported_request(request)
        text_eligible = supported_request(request, ignore_explicit=True) is None
        prefix_sketch = None
        alignment = self.prefix_audit_alignment or (
            self.prefix_learning.alignment if self.prefix_learning else 0
        )
        if text_eligible and alignment:
            sketch_started = time.perf_counter_ns()
            prefix_sketch = sketch(request.prompt_token_ids, self.cfg.namespace, alignment)
            self.timings.record("prefix_sketch", (time.perf_counter_ns() - sketch_started) / 1000)
        if self.mode == "active":
            self.policy.native_inflight = native_inflight_counts(client, self.vllm_abi)
            self.policy.phase_load = self.phases.snapshot()
            self.policy.inflight_floor_ms = [
                max(0, count) * max(1.0, self.cfg.running_ms_per_request)
                for count in self.policy.native_inflight
            ]
        decision = None
        self.policy.current_output_tokens = getattr(request.sampling_params, "max_tokens", None)
        engine_features = self.policy.collect_engine_features() if self.cfg.hbm_load_mode != "off" else None
        self.policy.engine_forecast = None
        admission = None
        native_view = None
        learning = None
        learning_override = None
        signature = ()
        prefixes = self.policy.inflight_prefixes
        gate = active_guard(self, client, request, bypass) if self.mode == "active" else bypass
        if gate is None:
            if self.mode == "active":
                try:
                    native_view = native_lb_view(client, self.vllm_abi, self.policy.native_inflight)
                except (ValueError, TypeError, AttributeError):
                    # Native-relative guards fall back without this context; never run a selector twice.
                    pass
            # Leave room for mandatory directory lookups, the calibrated
            # scorer, and the final native admission guard. Never extend the
            # configured wall clock budget to accommodate optional work.
            if prefixes is not None:
                budget_ns = int(self.budget_ms * 1_000_000)
                self.policy.hint_deadline_ns = start + budget_ns * 3 // 4
                selection_deadline = start + budget_ns * 9 // 10
            try:
                decision = self.policy.decide(request.prompt_token_ids)
            finally:
                self.policy.hint_deadline_ns = None
            if prefixes is not None:
                confidence = self.policy.store_confidence
                verified = routing_verified(decision.store["confidence"])
                prefixes.reset(confidence.generation if verified else None)
                if verified:
                    signature = self.policy.inflight_signature
                self.policy.inflight_signature = ()
            if self.mode == "active":
                if decision.reason != self.cfg.policy:
                    gate = decision.reason
                elif type(decision.rank) is not int or not 0 <= decision.rank < self.cfg.workers:
                    raise ValueError("invalid active rank")
                else:
                    if prefixes is not None and native_view is not None:
                        joint_select(
                            self.policy,
                            decision,
                            native_view,
                            len(request.prompt_token_ids),
                            self.policy.current_output_tokens,
                            selection_deadline,
                            pending=self.pending,
                        )
                        if signature:
                            producer_hint(
                                self.policy,
                                decision,
                                native_view,
                                signature,
                                len(request.prompt_token_ids),
                                deadline_ns=selection_deadline,
                            )
                    gate, admission = affinity_admission(
                        self.policy, decision, native_view, len(request.prompt_token_ids)
                    )
                    if self.prefix_learning and not any(decision.matches):
                        learning = self.prefix_learning.recommend(
                            prefix_sketch, native_view, time.monotonic()
                        )
                        gate = "prefix_learning_" + learning["reason"]
                        if learning["reason"] == "eligible" and self.prefix_learning_mode == "active":
                            learning_override, gate = learning["candidate_rank"], None
        elapsed = measured_us(start)
        override = None
        if self.mode == "active" and gate is None:
            if elapsed > self.budget_ms * 1000:
                gate = "time_budget"
            else:
                override = learning_override if learning_override is not None else decision.rank
        candidate_override = override
        if self.passthrough and override is not None:
            override, gate = None, "passthrough"
        return {
            "request_id": request.request_id,
            "external_request_id": getattr(request, "external_req_id", None),
            "_inflight_signature": signature if gate != "time_budget" else (),
            "prompt_tokens": len(request.prompt_token_ids or []),
            "explicit_rank": request.data_parallel_rank,
            "bypass": bypass,
            "text_eligible": text_eligible,
            "fallback_reason": gate if self.mode == "active" else None,
            "override_rank": override,
            "candidate_override_rank": candidate_override,
            "prefix_sketch": prefix_sketch,
            "prefix_learning": learning,
            "decision": decision,
            "engine_load_features": engine_features,
            "engine_load_forecast": self.policy.engine_forecast,
            "admission": admission,
            "shadow_us": elapsed,
            "timing_us": {
                "eligibility_and_guards": max(0, elapsed - (decision.timing_us or {}).get("total", 0))
                if decision
                else elapsed,
                **(decision.timing_us or {} if decision else {}),
            },
            "started": time.monotonic(),
            "actual_cached_tokens": None,
            "actual_local_cached_tokens": None,
            "actual_external_cached_tokens": None,
            "first_token_seen": False,
            "generated_tokens": 0,
            "requested_output_tokens": getattr(request.sampling_params, "max_tokens", None),
            "abort_requested": False,
            "engine_error": False,
            "load_snapshot": {
                **self.phases.snapshot(),
                **(
                    {"stale_by_rank": [self.discovery.freshness_issue(r) for r in range(self.cfg.workers)]}
                    if gate == "stale_events"
                    else {}
                ),
                "native_inflight": list(self.policy.native_inflight),
                "metrics_running": list(self.policy.running),
                "metrics_waiting": list(self.policy.waiting),
                "metrics_fresh": self.policy.metrics_fresh(),
                "load_model": self.cfg.load_model,
                "native_lb": native_view,
            },
        }

    def _native_counts(self, client):
        self.native_pending = len(client.reqs_in_flight)
        self.native_engine_inflight = native_inflight_counts(client, self.vllm_abi)
        self.policy.native_inflight = list(self.native_engine_inflight)
        if self.mode == "active":
            self.policy.inflight_floor_ms = [
                max(0, n) * max(1.0, self.cfg.running_ms_per_request) for n in self.native_engine_inflight
            ]

    def dispatched(self, client, request, chosen, record, native_us):
        self._native_counts(client)
        self.counters["dispatches"] += 1
        if record is None:
            return
        rank = client.engine_ranks_managed[client.core_engines.index(chosen)]
        record.update(dispatch_rank=rank, native_selector_us=native_us)
        decision = record["decision"]
        routing_mode = "active" if record["override_rank"] is not None else "native"
        if self.mode == "active":
            self.counters["active_selected" if routing_mode == "active" else "native_fallback"] += 1
            if record["fallback_reason"]:
                self.counters["fallback_" + record["fallback_reason"]] += 1
            if record["override_rank"] is not None and rank != record["override_rank"]:
                self.error("dispatch", RuntimeError("active rank differs from native registered engine"))
        if decision is not None:
            self.counters["recommendations"] += 1
        elif record["bypass"]:
            self.counters["bypass_" + record["bypass"]] += 1
        else:
            self.counters["no_recommendation"] += 1
        self.emit(
            "dispatch",
            request_id=record["request_id"],
            external_request_id=record["external_request_id"],
            prompt_tokens=record["prompt_tokens"],
            explicit_rank=record["explicit_rank"],
            bypass=record["bypass"],
            routing_mode=routing_mode,
            fallback_reason=record["fallback_reason"],
            override_rank=record["override_rank"],
            candidate_override_rank=record["candidate_override_rank"],
            prefix_sketch=record["prefix_sketch"],
            prefix_learning=record["prefix_learning"],
            request_rank_restored=request.data_parallel_rank == record["explicit_rank"],
            dispatch_rank=rank,
            recommended_rank=decision.rank if decision else None,
            decision=decision.to_dict() if decision else None,
            engine_load_features=record["engine_load_features"],
            engine_load_forecast=record["engine_load_forecast"],
            admission=record["admission"],
            requested_output_tokens=record["requested_output_tokens"],
            shadow_us=record["shadow_us"],
            timing_us=record["timing_us"],
            native_selector_us=native_us,
            load_snapshot=record["load_snapshot"],
        )
        if len(self.pending) >= self.max_pending or request.request_id in self.pending:
            self.counters["tracking_overflow_or_duplicate"] += 1
            return
        signature = record.pop("_inflight_signature", ())
        if signature:
            self.policy.inflight_prefixes.add(request.request_id, rank, signature)
        self.pending[request.request_id] = record
        if self.prefix_learning and record["text_eligible"]:
            self.prefix_learning.note(request.request_id, rank, record["prefix_sketch"], time.monotonic())
        if self.mode == "active" and record["text_eligible"]:
            # Fallbacks use cold work when no safe decision exists; explicit text also counts.
            estimate = self.phases.reserve(
                request.request_id,
                rank,
                record["prompt_tokens"],
                decision,
                output_tokens=record["requested_output_tokens"],
            )
            self.counters["reservation_created"] += 1
            self.emit("reserve", request_id=request.request_id, **estimate)

    def outputs(self, client, outputs):
        # The pinned native handler changes inflight counts only for finished_requests.
        if outputs.finished_requests:
            self._native_counts(client)
        rank = outputs.engine_index
        finished = set(outputs.finished_requests or ())
        for output in outputs.outputs:
            record = self.pending.get(output.request_id)
            if record is None:
                continue
            self._verify_rank(record, rank)
            record["generated_tokens"] += len(output.new_token_ids or ())
            stats = getattr(output, "prefill_stats", None)
            if stats is not None:
                for target, field in (
                    ("actual_cached_tokens", "num_cached_tokens"),
                    ("actual_local_cached_tokens", "num_local_cached_tokens"),
                    ("actual_external_cached_tokens", "num_external_cached_tokens"),
                ):
                    value = getattr(stats, field, None)
                    if type(value) is int and value >= 0:
                        record[target] = value
            if output.new_token_ids and not record["first_token_seen"]:
                record["first_token_seen"] = True
                if self.prefix_learning:
                    self.prefix_learning.first_token(output.request_id, time.monotonic())
                if self.policy.inflight_prefixes is not None:
                    self.policy.inflight_prefixes.remove(output.request_id)
                phase = self.phases.first_token(output.request_id)
                if phase:
                    counter = (
                        "prefill_retained_on_first_token"
                        if self.cfg.prefill_reservation_release == "completion"
                        else "prefill_released_on_first_token"
                    )
                    self.counters[counter] += 1
                    self.emit("phase", request_id=output.request_id, **phase)
                self.counters["first_tokens"] += 1
                self.emit(
                    "first_token",
                    request_id=output.request_id,
                    engine_index=rank,
                    first_frame_tokens=len(output.new_token_ids),
                )
            if output.finish_reason is not None:
                # FinishReason.ERROR == 3 in the audited engine versions.
                record["engine_error"] = output.finish_reason == 3
                finished.add(output.request_id)
        for rid in finished:
            record = self.pending.pop(rid, None)
            if record is None:
                continue
            self._verify_rank(record, rank)
            self.counters["finished"] += 1
            self.release(rid, "finish")
            decision = record["decision"]
            if (
                decision is not None
                and rank == record["dispatch_rank"]
                and not record["abort_requested"]
                and not record["engine_error"]
            ):
                actual_decision = replace(decision, rank=record["dispatch_rank"])
                local_cached = record["actual_local_cached_tokens"]
                # A confirmed external prediction covers both the local prefix and the pool load.
                if self.cfg.ssd_enabled and actual_decision.tiers[rank] in (DRAM, SSD):
                    local_cached = record["actual_cached_tokens"]
                # Only the standalone EngineState path can use an older total-only report.
                if (
                    local_cached is None
                    and self.cfg.engine_state_enabled
                    and not self.cfg.engine_state_offload
                ):
                    local_cached = record["actual_cached_tokens"]
                self.policy.finish(rid, actual_decision, local_cached, cache_stats=record)
            self.emit(
                "finish",
                request_id=rid,
                external_request_id=record["external_request_id"],
                dispatch_rank=record["dispatch_rank"],
                engine_index=rank,
                recommended_rank=decision.rank if decision else None,
                actual_cached_tokens=record["actual_cached_tokens"],
                actual_local_cached_tokens=record["actual_local_cached_tokens"],
                actual_external_cached_tokens=record["actual_external_cached_tokens"],
                first_token_seen=record["first_token_seen"],
                abort_requested=record["abort_requested"],
                engine_error=record["engine_error"],
                generated_tokens=record["generated_tokens"],
            )

    def _verify_rank(self, record, rank):
        if rank != record["dispatch_rank"]:
            self.counters["actual_rank_mismatch"] += 1
            if self.mode == "active":
                self.error("output", RuntimeError("actual engine differs from dispatched rank"))

    def abort(self, request_ids):
        for rid in request_ids:
            if rid in self.pending:
                self.pending[rid]["abort_requested"] = True
                self.release(rid, "abort")
                self.counters["abort_requests"] += 1
                self.emit("abort", request_id=rid)
        # Only native finished_requests may decrement native inflight counters.

    def send_failed(self, request_id, exc):
        if self.pending.pop(request_id, None) is not None:
            self.release(request_id, "send_failed")
            self.counters["send_failed"] += 1
            self.emit("send_failed", request_id=request_id, error=type(exc).__name__)

    def snapshot(self):
        checks = dict(
            client_verified=self.client_verified,
            observer_healthy=self.last_error is None and not self.closed,
            index_healthy=getattr(self.discovery.index, "healthy", True),
            metrics_fresh=self.policy.metrics_fresh(),
            engine_views_verified=all(self.discovery.fresh(r) for r in range(self.cfg.workers)),
            manual_enabled=not self.active_disabled_by_file,
        )
        ready = all(checks.values())
        if self.cfg.hbm_load_mode == "active":
            from .engine_load import scope_reason

            features = self.policy.collect_engine_features()
            model = self.cfg.hbm_load_model
            checks["engine_progress_verified"] = (
                scope_reason(self.cfg, features, model["min_prompt_tokens"], model["output_tokens"]) is None
            )
            ready = all(checks.values())
        return {
            "version": __version__,
            "mode": self.mode,
            "readiness": dict(
                ready=ready,
                checks=checks,
                disabled_reasons=[name for name, value in checks.items() if not value],
            ),
            "effective_active": ready
            and self.mode == "active"
            and not self.passthrough
            and self.cfg.affinity_enabled,
            "engine_state_enabled": self.cfg.engine_state_enabled,
            "engine_state_offload": self.cfg.engine_state_offload,
            "ssd_enabled": self.cfg.ssd_enabled,
            **self.discovery.media_scope,
            "store_routing": self.policy.store_routing,
            "store_load": self.policy.store_load.status() if self.policy.store_load else None,
            "store_confidence": self.policy.store_confidence.status()
            if self.policy.store_confidence
            else None,
            "inflight_producers": len(self.policy.inflight_prefixes)
            if self.policy.inflight_prefixes is not None
            else 0,
            "shared_store_verified": self.cfg.ssd_enabled
            and all(verified_observation(s, time.monotonic()) for s in self.discovery.ranks)
            and len({s.store_identity for s in self.discovery.ranks}) == 1,
            "engine_contract_sha256": __import__("hashlib")
            .sha256(json.dumps(self.cfg.engine_contract, sort_keys=True).encode())
            .hexdigest()
            if self.cfg.engine_contract
            else None,
            "pid": os.getpid(),
            "started_at": self.started_at,
            "updated_at": time.time(),
            "config_sha256": self.cfg.fingerprint(),
            "audit": self.audit,
            "index_backend": self.discovery.index.name,
            "index": self.discovery.index.stats(),
            "process": process_sample(),
            "discovery_memory": directory_memory(self.discovery),
            "last_recovery_nonce": self.last_recovery_nonce,
            "counters": dict(self.counters),
            "pending_tracking": len(self.pending),
            "native_pending_last_observed": self.native_pending,
            "native_engine_inflight_last_observed": self.native_engine_inflight,
            "shadow_reservations": len(self.policy.reservations),
            "reservation_count": len(self.policy.reservations),
            "phase_reservations": self.phases.snapshot(),
            "native_inflight_floor_ms": self.policy.inflight_floor_ms,
            "active_disabled_by_file": self.active_disabled_by_file,
            "active_options": {
                "passthrough": self.passthrough,
                "prefix_audit_alignment": self.prefix_audit_alignment,
                "prefix_learning_mode": self.prefix_learning_mode,
                "prefix_learning_alignment": self.prefix_learning.alignment if self.prefix_learning else 0,
                "prefix_learning_entries": len(self.prefix_learning.entries) if self.prefix_learning else 0,
                "budget_ms": self.budget_ms,
                "max_prompt_tokens": self.max_prompt_tokens,
                "max_query_cuts": self.max_query_cuts,
                "disable_file": str(self.disable_file) if self.disable_file else None,
            },
            "policy": self.cfg.policy,
            "load_model": self.cfg.load_model,
            "hbm_load_mode": self.cfg.hbm_load_mode,
            "hbm_load_model": self.cfg.hbm_load_model,
            "phase_load_model": self.cfg.phase_load_model,
            "beta_ms_per_token": list(self.cfg.beta_ms_per_token),
            "cache_pressure": self.policy.cache_pressure.snapshot(),
            "prefill_reservation_release": self.cfg.prefill_reservation_release,
            "affinity_admission": {
                "mode": admission_mode(self.cfg),
                "enabled": self.cfg.affinity_admission_enabled,
                "max_inflight_skew": self.cfg.affinity_max_inflight_skew,
            },
            "metrics_upstream": self.cfg.upstream,
            "engine_progress": self.policy.engine_progress_status(),
            "event_endpoints": {
                "host": self.cfg.event_host,
                "event_base_port": self.cfg.event_base_port,
                "replay_base_port": self.cfg.replay_base_port,
            },
            "metrics_fresh": self.policy.metrics_fresh(),
            "metrics_error": self.policy.metrics_error,
            "belief": self.policy.belief,
            "discovery": self.discovery.snapshot(),
            "journal_queued": len(self.rows),
            "last_error": self.last_error,
            "observer_timings": self.timings.snapshot(),
            "closed": self.closed,
        }

    def flush(self):
        started = time.perf_counter_ns()
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        with self.journal.open("a", encoding="utf-8") as stream:
            while self.rows:
                stream.write(json.dumps(self.rows[0]) + "\n")
                self.rows.popleft()
        save_progress(self.status_path, self.snapshot())
        self.timings.record("flush", (time.perf_counter_ns() - started) / 1000)

    def close(self):
        if self.closed:
            return
        self.closed = True
        for rid in list(self.phases.entries):
            self.release(rid, "close")
        for task in self.tasks:
            task.cancel()
        self.emit("close", pending_tracking=len(self.pending))
        self.flush()

    def release(self, request_id, reason):
        if self.policy.inflight_prefixes is not None:
            self.policy.inflight_prefixes.remove(request_id)
        if self.prefix_learning:
            self.prefix_learning.remove(request_id)
        entry = self.phases.release(request_id)
        if entry is not None:
            self.counters["reservation_released"] += 1
            self.emit(
                "release",
                request_id=request_id,
                reason=reason,
                retained_prefill_ms=entry["retained_prefill_ms"],
                release_policy=self.cfg.prefill_reservation_release,
            )

    def poll_control(self):
        if self.recovery_file and self.recovery_file.is_file():
            if self.recovery_file.stat().st_size > 1024:
                raise ValueError("recovery nonce file exceeds 1 KiB")
            nonce = self.recovery_file.read_text(encoding="utf-8").strip()
            if nonce and nonce != self.last_recovery_nonce:
                if not self.cfg.engine_state_enabled:
                    raise ValueError("metadata recovery requires authoritative engine state")
                self.last_recovery_nonce = nonce
                for rank in range(self.cfg.workers):
                    self.discovery.clear_rank(rank, "operator_recovery_probe")
                self.counters["metadata_recovery_requests"] += 1
                self.emit("metadata_recovery_request", nonce=nonce)
        disabled = bool(self.disable_file and self.disable_file.is_file())
        if disabled != self.active_disabled_by_file:
            self.active_disabled_by_file = disabled
            self.emit("control", active_disabled_by_file=disabled)


# Preserve the R2 library import while using the same observer for both modes.
ShadowRuntime = InProcessRuntime


def directory_memory(discovery):
    """Bounded-time sampling; total API RSS is authoritative, not the sum of these estimates."""
    import itertools
    import sys

    now = time.monotonic()
    previous = getattr(discovery, "_memory_sample", None)
    if previous and now - previous[0] < 30:
        return previous[1]
    rows = []
    for state in discovery.ranks:
        sample = list(itertools.islice(state.nodes.values(), 128))
        per_node = sum(
            sys.getsizeof(n) + sys.getsizeof(n.tokens) + sys.getsizeof(n.media) + len(n.tokens) * 28
            for n in sample
        ) / max(1, len(sample))
        rows.append(
            dict(
                nodes=len(state.nodes),
                content_entries=len(state.content),
                published=len(state.published),
                sampled_nodes=len(sample),
                descriptors_estimated_bytes=int(sys.getsizeof(state.nodes) + len(state.nodes) * per_node),
                mappings_shallow_bytes=sum(
                    sys.getsizeof(v)
                    for v in (
                        state.children,
                        state.content,
                        state.published,
                        state.key_depths,
                        state.missing_parents,
                    )
                ),
            )
        )
    result = dict(
        per_rank=rows,
        estimated_at=time.time(),
        scope="128-node sample per rank every 30 s; "
        "tokens use 28 B/int estimate, shared objects may be double counted. Not total RSS; "
        "C++ allocations and EngineCore registry belong to separate processes.",
    )
    discovery._memory_sample = (now, result)
    return result


def process_sample():
    """Background status only; API RSS includes vLLM and excludes its child processes."""
    rss = peak = None
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024  # Target Linux, KiB.
        rss = int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (ImportError, OSError, ValueError, IndexError, AttributeError):
        pass
    return {
        "cpu_s": time.process_time(),
        "rss_bytes": rss,
        "peak_rss_bytes": peak,
        "scope": "API process, including vLLM; excludes EngineCore/NPU workers",
    }
