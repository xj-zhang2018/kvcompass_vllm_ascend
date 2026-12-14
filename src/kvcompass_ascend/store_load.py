"""API-local estimates for the AscendStore path. No synchronous storage or engine calls."""

import math
import os
import time
from collections import deque
from statistics import median

from .shared_store import verified_observation
from .store_admission import instantaneous_decode_ms
from .store_confidence import verified_local_views

STORE_MODES = ("baseline", "directory", "phases", "adaptive")


def configured_store_mode():
    """Resolve the same default in the API and in spawned EngineCore processes."""
    active = os.getenv("KVCOMPASS_INPROCESS_MODE") == "active" and os.getenv("KVCOMPASS_SSD_ENABLED") == "1"
    return os.getenv("KVCOMPASS_STORE_ROUTING", "adaptive" if active else "baseline")


def _valid_rows(snapshot):
    """Treat a partial or unfamiliar optional progress sample as unavailable."""
    if not snapshot.get("available") or snapshot.get("schema") != "store-progress-v1":
        return None
    rows = {}
    for row in snapshot["requests"]:
        rid = row["request_id"]
        if not isinstance(rid, str) or rid in rows:
            return None
        if row["phase"] not in ("waiting", "loading", "prefill", "decode"):
            return None
        for field in ("prompt_tokens", "remaining_prefill_tokens", "context_tokens", "external_tokens"):
            if type(row[field]) is not int or row[field] < 0:
                return None
        target = row.get("prefill_target", row["prompt_tokens"])
        if type(target) is not int or target < row["prompt_tokens"]:
            return None
        if row["remaining_prefill_tokens"] > target or row["external_tokens"] > row["prompt_tokens"]:
            return None
        rows[rid] = row
    return rows


class StoreLoad:
    """Reconcile a fresh host snapshot with API reservations, keyed by request ID."""

    def __init__(self, cfg, *, adaptive):
        self.cfg = cfg
        self.adaptive = adaptive
        self.samples = [None] * cfg.workers
        self.steps = [None] * cfg.workers
        # Keep only a small window of distinct pure completions per rank.
        # It stores prices, never evidence of a live request or a cache hit.
        self.cadence = [deque(maxlen=8) for _ in range(cfg.workers)]
        self.cadence_after = [0.0] * cfg.workers
        self.generations = [None] * cfg.workers
        # Start at the measured cost. Queue pressure alone is not proof of
        # slowdown on either medium. Learn an excess only from confirmed receipts.
        self.extra = [0.0, 0.0]
        self.feedback = [0, 0]

    def status(self):
        return dict(excess_by_tier=list(self.extra), feedback_by_tier=list(self.feedback))

    def _common_pool(self):
        pool = self.generations[0]
        return pool and pool[2] and all(g and g[2] == pool[2] for g in self.generations)

    def _reset_cadence(self, rank, now):
        self.cadence[rank].clear()
        # A later poll can repeat the last completion even after a reset.
        self.cadence_after[rank] = now

    def _observe_cadence(self, rank, step, observed, now):
        if step is None:
            return
        history = self.cadence[rank]
        completed = step.get("completed_monotonic") if isinstance(step, dict) else None
        if type(completed) not in (int, float) or not 0 < completed <= observed:
            self._reset_cadence(rank, now)
            return
        if not history and completed <= self.cadence_after[rank]:
            return
        ms, n, tokens = step.get("elapsed_ms"), step.get("participants"), step.get("scheduled_tokens")
        limits = (self.cfg.engine_contract or {}).get("runtime_limits") or {}
        if not (
            type(ms) in (int, float)
            and 0 < ms <= self.cfg.metrics_ttl_s * 1000
            and type(n) is int
            and type(tokens) is int
            and 0 < n <= tokens <= (limits.get("max_num_batched_tokens") or tokens)
            and n <= (limits.get("max_num_seqs") or n)
        ):
            self._reset_cadence(rank, now)
            return
        item = (completed, ms, n, tokens)
        if history and completed <= history[-1][0]:
            if history[-1] != item:
                self._reset_cadence(rank, now)
            return
        # Historical prices must have been learned while the step was fresh.
        if now - completed <= self.cfg.metrics_ttl_s:
            history.append(item)

    def observe(self, rank, snapshot, entries, state):
        now = time.monotonic()
        generation = (state.engine_epoch, state.recovery_generation, state.store_identity)
        if generation != self.generations[rank]:
            self.steps[rank] = None
            if self.generations[rank] is not None:
                self._reset_cadence(rank, now)
                self.extra = [0.0, 0.0]
            self.generations[rank] = generation
        self.samples[rank] = None
        try:
            rows = _valid_rows(snapshot)
            observed = snapshot["observed_monotonic"]
            valid = (
                rows is not None
                and snapshot["engine_epoch"] == state.engine_epoch
                and type(observed) in (int, float)
                and 0 <= now - observed <= self.cfg.metrics_ttl_s
            )
        except (KeyError, TypeError, AttributeError, OverflowError):
            valid = False
        if not valid:
            self._reset_cadence(rank, now)
            return
        self.samples[rank] = (observed, rows)
        step = snapshot.get("step_ms")
        count = sum(row["phase"] == "decode" for row in rows.values())
        if self.adaptive and "decode_step" in snapshot:
            self.steps[rank] = None
            if count:
                self._observe_cadence(rank, snapshot["decode_step"], observed, now)
            else:
                self._reset_cadence(rank, now)
        else:
            # Older agents only report step_ms. Retain their pricing and
            # phases-mode behavior without promoting those values to priors.
            self.cadence[rank].clear()
            if count and type(step) in (int, float) and 0 < step <= self.cfg.metrics_ttl_s * 1000:
                self.steps[rank] = (observed, step, count)
        if self.adaptive and self._common_pool():
            for rid, row in rows.items():
                entry = entries.get(rid)
                if (
                    entry
                    and entry["rank"] == rank
                    and observed >= entry.get("store_reserved_at", 0)
                    and not row.get("preemptions")
                    and row.get("load_elapsed_ms") is not None
                ):
                    self._learn(entry, row)

    def _learn(self, entry, row):
        # The receive interval includes host scheduling. Only use it as a bounded
        # congestion signal, never refit gamma or infer physical media from TTFT.
        if entry.get("receive_seen") or not entry.get("store_tokens"):
            return
        entry["receive_seen"] = True
        dram, ssd = entry["store_tokens"]
        elapsed = row["load_elapsed_ms"]
        if (
            bool(dram) == bool(ssd)
            or dram + ssd != row["external_tokens"]
            or entry["prompt_tokens"] != row["prompt_tokens"]
            or type(elapsed) not in (float, int)
            or not math.isfinite(elapsed)
            or elapsed <= 0
        ):
            return
        medium = int(bool(ssd))
        pressure = entry["store_pressure"][medium]
        if pressure <= 0:
            return
        isolated = dram * self.cfg.gamma_ms_per_token + ssd * self.cfg.ssd_gamma_ms_per_token
        observed_extra = min(2.0, max(0.0, elapsed / isolated - 1))
        # Bounded gradient on (measured excess - pressure * coefficient)^2.
        error = observed_extra - pressure * self.extra[medium]
        self.extra[medium] = min(2.0, max(0.0, self.extra[medium] + self.cfg.belief_alpha * pressure * error))
        self.feedback[medium] += 1

    def _decode_rate(self, discovery, fresh, counts, now):
        cfg = self.cfg
        floor = max(1.0, cfg.running_ms_per_request)
        current, prior = [], []
        total = sum(counts)
        states = discovery.ranks
        if (
            self.adaptive
            and total
            and any(self.cadence)
            and (
                verified_local_views(discovery)
                or all(
                    discovery.fresh(r)
                    and verified_observation(s, now)
                    and s.store_identity == states[0].store_identity
                    and s.contract == states[0].contract
                    for r, s in enumerate(states)
                )
            )
        ):
            # Average concurrency seen by a sequence, so a single lightweight
            # probe cannot set the per-sequence price for a much busier fleet.
            target = sum(n * n for n in counts) / total
            lifetime = max(cfg.metrics_ttl_s, cfg.event_ttl_s)
            low, high = target / 1.5, target * 1.5
            for r, history in enumerate(self.cadence):
                if not fresh[r]:
                    continue
                for completed, ms, n, _ in history:
                    age = now - completed
                    if 0 <= age <= lifetime and low <= n <= high:
                        (current if age <= cfg.metrics_ttl_s else prior).append(ms / n)
        if current:
            return max(floor, median(current)), "fresh"
        steps = [
            s for r, s in enumerate(self.steps) if fresh[r] and s and 0 <= now - s[0] <= cfg.metrics_ttl_s
        ]
        if steps:
            return max(floor, sum(s[1] for s in steps) / sum(s[2] for s in steps)), "fresh"
        if prior:
            return max(floor, median(prior)), "prior"
        return floor, "floor"

    def estimate(self, policy, tier_tokens):
        now = time.monotonic()
        cfg = self.cfg
        ranks = range(cfg.workers)
        states = policy.discovery.ranks
        fresh = [
            sample is not None
            and self.generations[r] == (state.engine_epoch, state.recovery_generation, state.store_identity)
            and 0 <= now - sample[0] <= cfg.metrics_ttl_s
            for r, (state, sample) in enumerate(zip(states, self.samples))
        ]
        compute = [0.0] * cfg.workers
        io = [0.0] * cfg.workers
        counts = [0] * cfg.workers
        contexts = [0] * cfg.workers
        pending = [[0, 0] for _ in ranks]
        matched = [0] * cfg.workers
        for rid, entry in policy.phase_entries.items():
            r = entry["rank"]
            row = self.samples[r][1].get(rid) if fresh[r] else None
            if row and (
                row["prompt_tokens"] != entry["prompt_tokens"]
                or self.samples[r][0] < entry.get("store_reserved_at", 0)
            ):
                row = None
            if row:
                matched[r] += 1
            # API first-token feedback can be newer than the last engine poll.
            replay = row and row.get("preemptions")
            if (entry["phase"] == "decode" and not replay) or (row and row["phase"] == "decode"):
                counts[r] += 1
                contexts[r] += max(entry["prompt_tokens"], row["context_tokens"] if row else 0)
                continue
            if row and (row["phase"] != "waiting" or replay):
                compute[r] += cfg.beta_ms_per_token[r] * row["remaining_prefill_tokens"]
                if row["phase"] != "loading":
                    continue
            else:
                compute[r] += entry["prefill_work_ms"] - entry.get("store_reload_ms", 0.0)
            # Reserve once through admission and release on receive, even for
            # a long tail prefill. An unknown medium cannot train either tier.
            dram, ssd = entry.get("store_tokens", (0, 0))
            if row and row["phase"] == "loading" and (replay or row["external_tokens"] != dram + ssd):
                # With an HBM-only pool, the connector may still be copying
                # a remote replica. Reserve equivalent recompute work until it
                # completes, without inventing DRAM bandwidth or training a tier.
                rate = cfg.beta_ms_per_token[r] if policy.local_hbm_only else cfg.gamma_ms_per_token
                io[r] += row["external_tokens"] * rate
                continue
            pending[r][0] += dram
            pending[r][1] += ssd
            io[r] += entry.get("store_reload_ms", 0.0)

        # One decode round interleaves with each batch of queued prefill. Split
        # its cost between per-sequence and context-dependent work. Pool fresh
        # step samples to avoid assigning a cheaper rate to a busier replica.
        per_sequence, rate_source = self._decode_rate(policy.discovery, fresh, counts, now)
        step_ms = instantaneous_decode_ms(counts, contexts, per_sequence)
        budget = (cfg.engine_contract or {}).get("runtime_limits") or {}
        batch_tokens = budget.get("max_num_batched_tokens")
        decode, queues = [], []
        for r in ranks:
            rounds = 1
            if type(batch_tokens) is int and batch_tokens > 0:
                rounds = max(1, math.ceil(compute[r] / (batch_tokens * cfg.beta_ms_per_token[r])))
            decode.append(step_ms[r] * rounds)
            metric_floor = (
                policy.waiting[r] * cfg.queue_ms_per_request + policy.running[r] * cfg.running_ms_per_request
            )
            # Async receives can overlap queued computation. Preserve the
            # native and metrics lower bounds without counting a request twice.
            queues.append(max(max(compute[r], io[r]) + decode[r], policy.inflight_floor_ms[r], metric_floor))

        pressure = []
        shared = states[0].store_identity and all(
            s.store_identity == states[0].store_identity for s in states
        )
        totals = [sum(p[j] for p in pending) for j in range(2)]
        for r, (_, dram, ssd) in enumerate(tier_tokens):
            work = totals if shared else pending[r]
            pressure.append([w / (w + n) if n and self.adaptive else 0.0 for w, n in zip(work, (dram, ssd))])
        return queues, dict(
            prefill_ms=compute,
            decode_ms=decode,
            decode_step_ms=step_ms,
            decode_counts=counts,
            decode_context_tokens=contexts,
            decode_ms_per_sequence=per_sequence,
            **({"decode_rate_source": rate_source} if self.adaptive else {}),
            pending_reload_ms=io,
            progress_ranks=fresh,
            pressure=pressure,
            pending_tier_tokens=pending,
            matched_progress=matched,
            **self.status(),
        )
