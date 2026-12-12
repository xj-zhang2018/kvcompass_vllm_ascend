"""Active admission guards and phase-aware work estimates; no engine bookkeeping."""

import math
import time
from collections import Counter

from .inflight_prefix import DEFAULT_MAX_QUERY_CUTS as DEFAULT_MAX_QUERY_CUTS
from .load_model import in_scope, service_ms, v2_scope_reason
from .native_gain import native_gain_evidence
from .store_admission import pressure_guard


def admission_mode(cfg):
    if not cfg.affinity_admission_enabled:
        return "off"
    if cfg.affinity_native_gain_guard:
        return "native_gain"
    if cfg.affinity_native_pressure_guard:
        return "native_pressure"
    return "reuse_only" if cfg.affinity_max_inflight_skew is None else "reuse_and_skew"


def native_inflight_counts(client, vllm_abi):
    # v0.23 keeps only the native request -> EngineIdentity map for aborts.
    counts = Counter(client.reqs_in_flight.values()) if vllm_abi == "0.23.0" else client.engine_inflight
    return [counts[engine] for engine in client.core_engines]


def native_lb_view(client, vllm_abi=None, counts=None):
    """Read-only prediction of the pinned selector, before it mutates counts or rotation."""
    n = len(client.core_engines)
    if len(client.lb_engines) != n or n == 0:
        raise ValueError("native load snapshot shape differs from engines")
    legacy = vllm_abi == "0.23.0"
    inflight = native_inflight_counts(client, vllm_abi) if counts is None else counts
    waiting, running, usage, scores = [], [], [], []
    for row, count in zip(client.lb_engines, inflight):
        if len(row) != (2 if legacy else 3) or any(
            type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in row
        ):
            raise ValueError("invalid native load snapshot")
        w, r = row[:2]
        kv = None if legacy else row[2]
        if (kv is not None and kv > 1) or type(count) is not int or count < 0:
            raise ValueError("invalid native pressure or inflight")
        waiting.append(w)
        running.append(r)
        usage.append(kv)
        score = w * 4 + r if legacy else max(client.client_count * count, w + r)
        if kv is not None and w:
            score += w * 6.0 * max(0.0, kv - 0.5)
        scores.append(score)
    start = client.eng_start_index % n
    rank = min(range(n), key=lambda r: (scores[r], (r - start) % n))
    return dict(rank=rank, scores=scores, waiting=waiting, running=running, kv_usage=usage, inflight=inflight)


def affinity_admission(policy, decision, native_view=None, prompt_tokens=None):
    """Require relative cache gain; optionally bound the override's request occupancy."""
    cfg = policy.cfg
    rank = decision.rank
    if (
        not cfg.affinity_admission_enabled
        and decision.store
        and decision.store.get("mode") == "adaptive"
        and "decode_step_ms" in decision.store
    ):
        if native_view is None:
            return "native_pressure_unavailable", None
        if "kv_usage" in native_view and "waiting" in native_view:
            if time.monotonic() < policy.unhealthy_until[native_view["rank"]]:
                return None, None
            return pressure_guard(cfg, decision, native_view, prompt_tokens)
    if (
        not cfg.affinity_admission_enabled
        and native_view is not None
        and decision.store
        and "decode_ms" in decision.store
        and not any(decision.matches)
    ):
        # With no KV advantage, avoid concentrating cold work on a replica
        # that is already busier and has no compensating decode advantage.
        native = native_view["rank"]
        decode = decision.store["decode_ms"]
        if (
            native_view["scores"][rank] > native_view["scores"][native]
            and decode[rank] >= decode[native]
            and time.monotonic() >= policy.unhealthy_until[native]
        ):
            return "cold_native_pressure", dict(candidate_rank=rank, native_rank=native)
    if not cfg.affinity_admission_enabled:
        return None, None
    effective = [b * m for b, m in zip(decision.effective_belief, decision.matches)]
    if cfg.ssd_enabled:
        # Two replicas can reuse the same prefix but require different I/O for it.
        advantage = [
            cfg.beta_ms_per_token[r] * count - decision.reload_ms[r] for r, count in enumerate(effective)
        ]
    else:
        advantage = effective
    counts = list(policy.native_inflight)
    detail = {
        "mode": admission_mode(cfg),
        "candidate_rank": rank,
        "effective_reuse_tokens": effective,
        "native_inflight": counts,
        "candidate_inflight_skew": counts[rank] - min(counts),
        "max_inflight_skew": cfg.affinity_max_inflight_skew,
    }
    if cfg.ssd_enabled:
        detail["net_reuse_ms"] = advantage
    if cfg.affinity_native_gain_guard:
        try:
            evidence = native_gain_evidence(cfg, decision.to_dict(), native_view, prompt_tokens)
        except (ValueError, TypeError, KeyError):
            return "native_gain_unavailable", detail
        detail.update(evidence, native_lb=native_view)
        return evidence["gate"], detail
    if cfg.affinity_native_pressure_guard:
        detail["native_lb"] = native_view
        if native_view is None or native_view["kv_usage"][rank] is None:
            return "native_pressure_unavailable", detail
        native_rank = native_view["rank"]
        detail["gain_over_native_tokens"] = effective[rank] - effective[native_rank]
        if rank == native_rank:
            return "native_already_best", detail
        if advantage[rank] <= advantage[native_rank]:
            return "no_native_cache_advantage", detail
        if (
            native_view["waiting"][rank] > 0
            and native_view["kv_usage"][rank] > 0.5
            and native_view["scores"][rank] > native_view["scores"][native_rank]
        ):
            return "kv_pressure", detail
        return None, detail
    if advantage[rank] <= min(advantage):
        return "no_cache_advantage", detail
    if (
        cfg.affinity_max_inflight_skew is not None
        and detail["candidate_inflight_skew"] > cfg.affinity_max_inflight_skew
    ):
        return "inflight_skew", detail
    return None, detail


class PhaseReservations:
    def __init__(self, policy):
        self.policy = policy
        self.entries = {}
        policy.phase_entries = self.entries

    def reserve(self, request_id, rank, prompt_tokens, decision=None, *, output_tokens=None):
        if request_id in self.entries:
            raise RuntimeError("duplicate phase reservation")
        reused = 0 if decision is None else decision.matches[rank] * decision.effective_belief[rank]
        cfg = self.policy.cfg
        work = cfg.beta_ms_per_token[rank] * max(0, prompt_tokens - reused)
        if decision is not None and decision.reload_ms is not None:
            work += decision.reload_ms[rank]
        prefill = work + service_ms(cfg, rank)
        # One decode occupancy unit, not max_tokens times an uncalibrated coefficient.
        decode = 0.0 if cfg.load_model == "calibrated_phase" else max(1.0, cfg.running_ms_per_request)
        entry = {
            "rank": rank,
            "prompt_tokens": prompt_tokens,
            "phase": "prefill",
            "prefill_ms": prefill,
            "prefill_work_ms": work,
            "decode_ms": decode,
            "retained_prefill_ms": 0.0,
            "in_scope": in_scope(cfg, prompt_tokens)
            and (
                cfg.load_model != "calibrated_phase"
                or cfg.phase_load_model["schema"] != "phase-load-v2"
                or output_tokens == cfg.phase_load_model["output_tokens"]
            ),
        }
        if decision is not None and decision.store and "pressure" in decision.store:
            entry.update(
                store_reserved_at=time.monotonic(),
                store_tokens=decision.tier_tokens[rank][1:],
                store_pressure=decision.store["pressure"][rank],
                store_reload_ms=decision.reload_ms[rank],
            )
        if getattr(self.policy, "store_confidence", None) is not None:
            state = self.policy.discovery.ranks[rank]
            if "store_reserved_at" not in entry:
                entry["store_reserved_at"] = time.monotonic()
            entry.update(
                store_generation=(state.engine_epoch, state.recovery_generation),
                store_local_tokens=decision.tier_tokens[rank][0] if decision and decision.tier_tokens else 0,
                output_tokens=output_tokens,
            )
        self.entries[request_id] = entry
        self.policy.reservations[request_id] = (rank, prefill + decode)
        return dict(entry)

    def first_token(self, request_id):
        entry = self.entries.get(request_id)
        if entry is None or entry["phase"] != "prefill":
            return None
        before = self.policy.reservations[request_id][1]
        retained = entry["prefill_ms"] if self.policy.cfg.prefill_reservation_release == "completion" else 0.0
        entry.update(phase="decode", prefill_ms=0.0, prefill_work_ms=0.0)
        # Retained work is a routing proxy, not unfinished physical prefill work.
        entry["retained_prefill_ms"] = retained
        after = retained + entry["decode_ms"]
        self.policy.reservations[request_id] = (entry["rank"], after)
        return {
            "before_ms": before,
            "after_ms": after,
            "released_prefill_ms": max(0.0, before - after),
            "release_policy": self.policy.cfg.prefill_reservation_release,
            **entry,
        }

    def release(self, request_id):
        self.policy.reservations.pop(request_id, None)
        return self.entries.pop(request_id, None)

    def snapshot(self):
        workers = self.policy.cfg.workers
        costs, prefills, decodes = [0.0] * workers, [0] * workers, [0] * workers
        work = [0.0] * workers
        retained = [0.0] * workers
        for rid, entry in self.entries.items():
            rank = entry["rank"]
            costs[rank] += self.policy.reservations[rid][1]
            work[rank] += entry["prefill_work_ms"]
            retained[rank] += entry["retained_prefill_ms"]
            (prefills if entry["phase"] == "prefill" else decodes)[rank] += 1
        return {
            "count": len(self.entries),
            "cost_ms": costs,
            "prefill_work_ms": work,
            "retained_prefill_ms": retained,
            "prefill_counts": prefills,
            "decode_counts": decodes,
            "out_of_scope": sum(not e["in_scope"] for e in self.entries.values()),
        }


def validate_options(budget_ms, max_prompt_tokens, max_query_cuts):
    if not math.isfinite(budget_ms) or budget_ms <= 0:
        raise ValueError("selection budget must be positive and finite")
    if max_prompt_tokens <= 0 or max_query_cuts <= 0:
        raise ValueError("prompt and query-cut bounds must be positive")


def active_guard(runtime, client, request, bypass):
    if bypass:
        return bypass
    if runtime.active_disabled_by_file:
        return "manual_disable"
    if runtime.last_error is not None or runtime.closed:
        return "observer_disabled"
    if len(runtime.pending) >= runtime.max_pending or request.request_id in runtime.pending:
        return "tracking_capacity"
    if getattr(client.resources, "engine_dead", False):
        return "engine_dead"
    statuses = getattr(client, "_engine_status", {})
    if statuses and any(s.get("status") != "healthy" for s in statuses.values()):
        return "engine_status"
    if not runtime.cfg.affinity_enabled:
        return "affinity_disabled"
    if not getattr(runtime.discovery.index, "healthy", True):
        return "index_unhealthy"
    if not runtime.policy.metrics_fresh():
        return "stale_metrics"
    if not all(runtime.discovery.fresh(r) for r in range(runtime.cfg.workers)):
        return "stale_events"
    if runtime.cfg.hbm_load_mode == "active":
        from .engine_load import scope_reason

        reason = scope_reason(
            runtime.cfg,
            runtime.policy.engine_feature_snapshot,
            len(request.prompt_token_ids),
            getattr(request.sampling_params, "max_tokens", None),
        )
        if reason:
            return reason
    if len(request.prompt_token_ids) > runtime.max_prompt_tokens:
        return "prompt_budget"
    if runtime.cfg.load_model == "calibrated_phase":
        if not in_scope(runtime.cfg, len(request.prompt_token_ids)):
            return "load_model_context"
        if runtime.policy.phase_load["out_of_scope"]:
            return "load_model_pending_context"
        if runtime.cfg.phase_load_model["schema"] == "phase-load-v2":
            reason = v2_scope_reason(
                runtime.cfg,
                runtime.policy.phase_load,
                runtime.policy.decode_occupancy(),
                sum(runtime.policy.native_inflight),
                getattr(request.sampling_params, "max_tokens", None),
            )
            if reason:
                return reason
        elif max(runtime.policy.decode_occupancy()) > runtime.cfg.phase_load_model["decode_counts"][-1]:
            return "load_model_capacity"
    if len(runtime.discovery.query_cuts(len(request.prompt_token_ids))) > runtime.max_query_cuts:
        return "cut_budget"
    return None


def measured_us(started_ns):
    return (time.perf_counter_ns() - started_ns) / 1000
