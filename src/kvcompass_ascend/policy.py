"""Paper Section 3.4 score, cache-belief feedback, and conservative load estimates."""

import math
import time
from dataclasses import asdict, dataclass

from prometheus_client.parser import text_string_to_metric_families

from .cache_pressure import PRESSURE_METRICS, CachePressure
from .index import DRAM, HBM, NONE, SSD, prefix_keys
from .inflight_prefix import prefix_keys_with_inflight
from .load_model import decode_penalty, phase_v2_queue, service_ms
from .shared_store import extend_shared_prefixes
from .store_confidence import StoreConfidence
from .store_load import STORE_MODES, StoreLoad


def _expected_reload(dram, ssd, dram_belief, ssd_belief):
    if dram_belief == ssd_belief:
        # Preserve the exact legacy ordering, including ties in baseline scoring.
        return dram_belief * (dram + ssd)
    return dram_belief * dram + ssd_belief * ssd


@dataclass
class Decision:
    rank: int | None
    matches: list[int]
    tiers: list[int]
    queue_ms: list[float]
    scores_ms: list[float]
    capacity_price: float
    reason: str
    effective_belief: list[float]
    timing_us: dict | None = None
    first_token_estimates_ms: list[float] | None = None

    # Per DP rank, disjoint token-equivalents in (HBM, DRAM, SSD) in the matched prefix.
    tier_tokens: list[tuple[int, int, int]] | None = None
    reload_ms: list[float] | None = None
    store: dict | None = None

    def to_dict(self):
        result = asdict(self)
        for key in ("tier_tokens", "reload_ms", "store"):
            if result[key] is None:
                result.pop(key)
        return result


def parse_load_metrics(text: str, workers: int, *, pressure=None) -> tuple[list[float], list[float]]:
    names = ("vllm:num_requests_running", "vllm:num_requests_waiting")
    values: dict[str, dict[int, float]] = {name: {} for name in names}
    optional = []
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if pressure is not None and sample.name in PRESSURE_METRICS:
                optional.append(sample)
            if sample.name not in values:
                continue
            # An aggregated metric without engine labels is not per-rank telemetry.
            rank = int(sample.labels["engine"])
            if rank in values[sample.name]:
                raise ValueError("duplicate engine sample; check served model/metrics source")
            if sample.value < 0 or not sample.value < float("inf"):
                raise ValueError("invalid load metric")
            values[sample.name][rank] = sample.value
    if any(set(v) != set(range(workers)) for v in values.values()):
        raise ValueError("metrics must expose running and waiting for every DP engine")
    if pressure is not None:
        pressure.observe(optional)
    return tuple([values[name][i] for i in range(workers)] for name in names)


class RouterPolicy:
    def __init__(self, cfg, discovery, *, store_routing="baseline"):
        self.cfg, self.discovery = cfg, discovery
        self.native_hbm = getattr(discovery, "native_hbm", False)
        if store_routing not in STORE_MODES or (
            store_routing != "baseline" and not (cfg.ssd_enabled or self.native_hbm)
        ):
            raise ValueError("store routing requires calibrated AscendStore tiers and a supported mode")
        self.store_routing = store_routing
        self.local_hbm_only = (
            self.native_hbm or getattr(discovery, "media_scope", {}).get("store_media_mode") == "hbm"
        )
        self.store_load = None
        if store_routing in ("phases", "adaptive"):
            if cfg.load_model != "legacy" or cfg.prefill_reservation_release != "first_token":
                raise ValueError("store phase scoring requires the first-token legacy calibration")
            self.store_load = StoreLoad(cfg, adaptive=store_routing == "adaptive")
        self.running = [0.0] * cfg.workers
        self.waiting = [0.0] * cfg.workers
        self.metrics_at = 0.0
        self.metrics_error: str | None = "not yet scraped"
        self.cache_pressure = CachePressure(cfg.workers)
        self.belief = [1.0] * cfg.workers
        self.store_confidence = StoreConfidence(cfg, self.belief) if store_routing == "adaptive" else None
        self.reservations: dict[str, tuple[int, float]] = {}
        self.inflight_floor_ms = [0.0] * cfg.workers
        self.native_inflight = [0] * cfg.workers
        self.phase_load = {
            "prefill_counts": [0] * cfg.workers,
            "decode_counts": [0] * cfg.workers,
            "prefill_work_ms": [0.0] * cfg.workers,
            "out_of_scope": 0,
        }
        self.unhealthy_until = [0.0] * cfg.workers
        self.idle_since = [time.monotonic()] * cfg.workers
        self.rotation = 0
        self.profile_enabled = False
        self.trusted_token_ids = False
        self.inflight_prefixes = None
        self.hint_deadline_ns = None
        self.inflight_signature = ()
        self.lookup_timing_us = {}
        self.engine_progress = [None] * cfg.workers
        self.phase_entries = {}
        self.engine_feature_snapshot = None
        self.engine_forecast = None

    def update_metrics(self, text: str) -> None:
        self.running, self.waiting = parse_load_metrics(text, self.cfg.workers, pressure=self.cache_pressure)
        self.metrics_at = time.monotonic()
        self.metrics_error = None
        for r in range(self.cfg.workers):
            if self.running[r] or self.waiting[r] or any(x[0] == r for x in self.reservations.values()):
                self.idle_since[r] = self.metrics_at

    def metrics_fresh(self) -> bool:
        return self.metrics_error is None and time.monotonic() - self.metrics_at < self.cfg.metrics_ttl_s

    def queues(self) -> list[float]:
        reserved = [0.0] * self.cfg.workers
        for rank, cost in self.reservations.values():
            reserved[rank] += cost
        if self.cfg.load_model == "calibrated_phase":
            occupancy = self.decode_occupancy()
            if self.cfg.phase_load_model["schema"] == "phase-load-v2":
                return [
                    phase_v2_queue(
                        self.cfg.phase_load_model, r, self.phase_load["prefill_work_ms"][r], occupancy[r]
                    )
                    for r in range(self.cfg.workers)
                ]
            return [
                reserved[r] + decode_penalty(self.cfg.phase_load_model, r, occupancy[r])
                for r in range(self.cfg.workers)
            ]
        reserved = [max(cost, self.inflight_floor_ms[r]) for r, cost in enumerate(reserved)]
        if not self.metrics_fresh():
            return reserved
        return [
            max(
                reserved[r],
                self.waiting[r] * self.cfg.queue_ms_per_request
                + self.running[r] * self.cfg.running_ms_per_request,
            )
            for r in range(self.cfg.workers)
        ]

    def decode_occupancy(self):
        """Charge untracked/native or lagged metric requests once, as unknown competitors."""
        result = []
        for r in range(self.cfg.workers):
            prefills, decodes = self.phase_load["prefill_counts"][r], self.phase_load["decode_counts"][r]
            total = self.native_inflight[r]
            if self.metrics_fresh():
                total = max(total, math.ceil(self.running[r] + self.waiting[r]))
            result.append(decodes + max(0, total - prefills - decodes))
        return result

    def lookup(self, tokens: list[int]) -> tuple[list[int], list[int]]:
        return self._lookup(tokens)

    def _lookup(
        self, tokens: list[int], tier_tokens: list[tuple[int, int, int]] | None = None, store=None
    ) -> tuple[list[int], list[int]]:
        started = time.perf_counter_ns() if self.profile_enabled else 0
        matches, tiers = [0] * self.cfg.workers, [NONE] * self.cfg.workers
        if not self.cfg.affinity_enabled:
            return matches, tiers
        # A generation request needs the final prompt position to produce logits.
        # On an exact aligned hit the modern store can return N-1 even when its
        # only reusable checkpoint is at N. Local HBM lookup stays capped at N-1.
        cuts = self.discovery.query_cuts(len(tokens) + int(self.cfg.ssd_enabled))
        # Native HBM lookup with EAGLE drops the terminal Full Attention
        # block. The store coordinator explicitly disables that drop. Hash
        # the extra prompt positions once so we can price the two separately.
        lookahead = []
        query_lengths = cuts
        if self.cfg.ssd_enabled or self.native_hbm:
            for state in self.discovery.ranks:
                contract = getattr(state, "contract", {})
                flagged = contract.get("eagle_full_group_ids", ())
                alignment = contract.get("geometry", {}).get("hit_alignment_tokens")
                lookahead.append(
                    [
                        (
                            g["group_idx"],
                            min(g["block_size"], alignment or g["block_size"])
                            if self.native_hbm or "store_hbm_prefix_alignment" in contract
                            else g["block_size"],
                        )
                        for g in contract.get("groups", ())
                        if g["group_idx"] in flagged
                    ]
                )
            sizes = {size for groups in lookahead for _, size in groups}
            if sizes:
                query_lengths = sorted(
                    set(cuts) | {cut + size for cut in cuts for size in sizes if cut + size < len(tokens)}
                )
        if self.inflight_prefixes is not None and store is not None:
            keys, self.inflight_signature = prefix_keys_with_inflight(
                tokens,
                query_lengths,
                self.cfg.namespace,
                self.cfg.engine_contract,
                trusted_token_ids=self.trusted_token_ids,
                deadline_ns=self.hint_deadline_ns,
            )
            if (
                not self.inflight_signature
                and self.hint_deadline_ns is not None
                and time.perf_counter_ns() >= self.hint_deadline_ns
            ):
                store["optional_skipped"] = "hash_budget"
        else:
            keys = prefix_keys(
                tokens, query_lengths, self.cfg.namespace, trusted_token_ids=self.trusted_token_ids
            )
        hashed = time.perf_counter_ns() if started else 0
        shared = not self.native_hbm and self.store_routing != "baseline"
        candidates = []
        local_prefixes = [0] * self.cfg.workers if self.cfg.ssd_enabled and not shared else None
        matched_keys = [None] * self.cfg.workers if tier_tokens is not None and local_prefixes else None
        max_tier = HBM if self.native_hbm else (SSD if self.cfg.ssd_enabled else DRAM)
        for cut in cuts:
            key = keys[cut]
            packed = self.discovery.index.lookup(key)
            if shared and packed:
                candidates.append((cut, key, packed))
            for r in range(self.cfg.workers):
                tier = (packed >> (2 * r)) & 3
                if shared and (tier != HBM or cut == len(tokens)):
                    continue
                if HBM <= tier <= max_tier and self.discovery.fresh(r):
                    usable = cut
                    if cut == len(tokens):
                        contract = getattr(self.discovery.ranks[r], "contract", {})
                        if contract.get("store_use_eagle") is not False:
                            # The 0.30 EAGLE connector drops a complete final LCM
                            # page. Only separately verified interior cuts are used.
                            continue
                        usable = cut - 1
                        if usable <= matches[r]:
                            continue
                        tier = NONE  # An exact local HBM hit at N is never queried.
                    elif tier == HBM and (self.cfg.ssd_enabled or self.native_hbm):
                        state = self.discovery.ranks[r]
                        geometry = getattr(state, "contract", {}).get("geometry", {})
                        alignment = geometry.get("hit_alignment_tokens", 1)
                        if cut % alignment or any(
                            HBM not in state.evidence.get((group, keys.get(cut + size)), {}).values()
                            for group, size in lookahead[r]
                        ):
                            tier = NONE
                    if (shared or self.native_hbm) and tier != HBM:
                        continue
                    if self.cfg.ssd_enabled and tier != HBM:
                        tier = self.discovery.external_tier(r, key, local_prefixes[r])
                        if tier == NONE:
                            continue
                    # Each published cut already validates its complete attention chain
                    # and checkpoint endpoint. Sparse Mamba checkpoints need not exist
                    # at all shallower cuts.
                    matches[r], tiers[r] = usable, tier
                    if matched_keys is not None:
                        matched_keys[r] = key
                    if local_prefixes is not None and tier == HBM:
                        local_prefixes[r] = cut
        if self.native_hbm:
            # Reuse evidence is private to the holder. No shared-directory
            # extension, external suffix or transfer alignment is involved.
            if tier_tokens is not None:
                tier_tokens[:] = [(n, 0, 0) for n in matches]
            if store is not None:
                store["external_sources"] = [None] * self.cfg.workers
        elif shared:
            sources = extend_shared_prefixes(
                self.discovery,
                () if self.local_hbm_only else candidates,
                len(tokens),
                matches,
                tiers,
                tier_tokens,
            )
            if store is not None:
                store["external_sources"] = sources
        elif tier_tokens is not None:
            for r, cut in enumerate(matches):
                if cut:
                    counts = self.discovery.tier_tokens(
                        r,
                        matched_keys[r],
                        local_prefixes[r],
                        from_external=tiers[r] != HBM,
                        usable_tokens=cut,
                    )
                    if counts is None or sum(counts) != cut:
                        raise ValueError("published tier evidence differs from the matched prefix")
                    tier_tokens[r] = counts
                    tiers[r] = SSD if counts[2] else DRAM if counts[1] else HBM
        if started:
            self.lookup_timing_us = {
                "identity": (hashed - started) / 1000,
                "index_and_holder_scan": (time.perf_counter_ns() - hashed) / 1000,
                "query_cuts": len(keys),
            }
        return matches, tiers

    def decide(self, tokens: list[int], allow_affinity: bool = True) -> Decision:
        started = time.perf_counter_ns() if self.profile_enabled else 0
        self.lookup_timing_us = {}
        self.inflight_signature = ()
        if self.cfg.policy == "internal":
            zero = [0] * self.cfg.workers
            return Decision(
                None, zero[:], zero[:], zero[:], zero[:], 0.0, "internal", [1.0] * self.cfg.workers
            )
        store = dict(mode=self.store_routing) if self.store_routing != "baseline" else None
        tier_tokens = [(0, 0, 0)] * self.cfg.workers if self.cfg.ssd_enabled or self.native_hbm else None
        if not allow_affinity:
            matches, tiers = [0] * self.cfg.workers, [NONE] * self.cfg.workers
        elif tier_tokens is None:
            matches, tiers = self.lookup(tokens)
        else:
            matches, tiers = self._lookup(tokens, tier_tokens, store)
        if self.store_load:
            q, load = self.store_load.estimate(self, tier_tokens)
            store.update(load)
        else:
            q = self.queues()
        available = [r for r in range(self.cfg.workers) if time.monotonic() >= self.unhealthy_until[r]]
        if not available:
            available = list(range(self.cfg.workers))
        lam = min(self.cfg.lambda_max, min(q[r] for r in available) / self.cfg.tau_ms)
        mode = self.cfg.policy
        reason = mode
        if mode == "kvcompass_no_price":
            lam = 0.0
        beliefs = [1.0] * self.cfg.workers if mode == "kvcompass_no_belief" else self.belief[:]
        if self.store_confidence:
            self.store_confidence.sync_discovery(self.discovery)
            store["confidence"] = self.store_confidence.status()
        if not self.metrics_fresh() and mode.startswith("kvcompass"):
            # Stale load estimates are not evidence of an idle holder.
            mode, reason = "least_load", "stale_metrics_fallback"
        if not mode.startswith("kvcompass"):
            lam = 0.0  # These policies do not apply a capacity multiplier.
        scores = []
        forecasts = []
        reloads = []
        static_reload = []
        for r in range(self.cfg.workers):
            dram_belief = ssd_belief = beliefs[r]
            if self.store_confidence and self.cfg.policy != "kvcompass_no_belief":
                beliefs[r], dram_belief, ssd_belief = self.store_confidence.weights(r, tier_tokens[r])
            effective = beliefs[r] * matches[r]
            residual = self.cfg.beta_ms_per_token[r] * max(0, len(tokens) - effective)
            if tier_tokens is None:
                reload_ms = self.cfg.gamma_ms_per_token * effective if tiers[r] == DRAM else 0.0
            else:
                _, dram_tokens, ssd_tokens = tier_tokens[r]
                dram = self.cfg.gamma_ms_per_token * dram_tokens
                ssd = self.cfg.ssd_gamma_ms_per_token * ssd_tokens
                static_reload.append(_expected_reload(dram, ssd, dram_belief, ssd_belief))
                if self.store_load:
                    dp, sp = store["pressure"][r]
                    dram *= 1 + dp * self.store_load.extra[0]
                    ssd *= 1 + sp * self.store_load.extra[1]
                reload_ms = _expected_reload(dram, ssd, dram_belief, ssd_belief)
            reloads.append(reload_ms)
            forecast = self.cfg.network_ms[r] + q[r] + service_ms(self.cfg, r) + residual + reload_ms
            forecasts.append(forecast)
            score = self.cfg.network_ms[r] + q[r] + service_ms(self.cfg, r) + (1 + lam) * residual + reload_ms
            if mode == "least_load":
                score = q[r]
            elif mode == "prefix_only":
                score = self.cfg.network_ms[r] + residual + reload_ms
            elif mode == "round_robin":
                score = 0.0
            scores.append(score)
        if any(not math.isfinite(v) for v in (*q, *scores, *forecasts, lam)):
            raise ValueError("non-finite routing score; do not dispatch from an invalid estimate")
        start = self.rotation % self.cfg.workers
        self.rotation += 1
        rank = min(available, key=lambda r: (scores[r], (r - start) % self.cfg.workers))
        timing = None
        if started:
            total = (time.perf_counter_ns() - started) / 1000
            timing = {
                **self.lookup_timing_us,
                "total": total,
                "queue_and_score": max(
                    0,
                    total
                    - self.lookup_timing_us.get("identity", 0)
                    - self.lookup_timing_us.get("index_and_holder_scan", 0),
                ),
            }
        if store is not None:
            store["static_reload_ms"] = static_reload
        decision = Decision(
            rank,
            matches,
            tiers,
            q,
            scores,
            lam,
            reason,
            beliefs,
            timing,
            forecasts if self.cfg.load_model == "calibrated_phase" else None,
            tier_tokens=tier_tokens,
            reload_ms=reloads if self.cfg.cpu_enabled or self.native_hbm else None,
            store=store,
        )
        self.engine_forecast = None
        if self.cfg.hbm_load_mode != "off":
            from .engine_load import queues, scope_reason

            reason = scope_reason(
                self.cfg,
                self.engine_feature_snapshot,
                len(tokens),
                getattr(self, "current_output_tokens", None),
            )
            if reason:
                self.engine_forecast = dict(available=False, reason=reason)
            else:
                model = self.cfg.hbm_load_model
                proposed_q = queues(model, self.engine_feature_snapshot)
                proposed_lam = min(
                    self.cfg.lambda_max, min(proposed_q[r] for r in available) / self.cfg.tau_ms
                )
                proposed_scores, proposed_forecast = [], []
                for r in range(self.cfg.workers):
                    reused = beliefs[r] * matches[r]
                    residual = self.cfg.beta_ms_per_token[r] * (len(tokens) - reused)
                    common = self.cfg.network_ms[r] + proposed_q[r] + model["service_ms"][r] + reloads[r]
                    proposed_forecast.append(common + residual)
                    proposed_scores.append(common + (1 + proposed_lam) * residual)
                if any(not math.isfinite(v) for v in (*proposed_q, *proposed_scores, *proposed_forecast)):
                    raise ValueError("non-finite engine-progress estimate")
                proposed_rank = min(
                    available, key=lambda r: (proposed_scores[r], (r - start) % self.cfg.workers)
                )
                self.engine_forecast = dict(
                    available=True,
                    rank=proposed_rank,
                    legacy_rank=rank,
                    queue_ms=proposed_q,
                    scores_ms=proposed_scores,
                    first_token_estimates_ms=proposed_forecast,
                    capacity_price=proposed_lam,
                    mode=self.cfg.hbm_load_mode,
                )
                if self.cfg.hbm_load_mode == "active":
                    decision.rank, decision.queue_ms = proposed_rank, proposed_q
                    decision.scores_ms, decision.capacity_price = proposed_scores, proposed_lam
                    decision.first_token_estimates_ms = proposed_forecast
        if started:
            total = (time.perf_counter_ns() - started) / 1000
            decision.timing_us["total"] = total
            decision.timing_us["queue_and_score"] = max(
                0,
                total
                - self.lookup_timing_us.get("identity", 0)
                - self.lookup_timing_us.get("index_and_holder_scan", 0),
            )
        return decision

    def collect_engine_features(self):
        from .engine_load import build_features

        self.engine_feature_snapshot = build_features(
            self.cfg,
            self.engine_progress,
            self.phase_entries,
            self.native_inflight,
            epochs=[r.engine_epoch for r in self.discovery.ranks],
        )
        return self.engine_feature_snapshot

    def reserve(self, request_id: str, decision: Decision, prompt_len: int, output_len: int) -> None:
        r = decision.rank
        if r is None:
            return
        residual = max(0, prompt_len - decision.effective_belief[r] * decision.matches[r])
        cost = self.cfg.beta_ms_per_token[r] * residual + max(1, output_len) * self.cfg.running_ms_per_request
        if decision.reload_ms is not None:
            cost += decision.reload_ms[r]
        self.reservations[request_id] = (r, max(1.0, cost))
        self.idle_since[r] = time.monotonic()

    def finish(
        self,
        request_id: str,
        decision: Decision,
        actual_cached: int | None,
        failed: bool = False,
        *,
        cache_stats: dict | None = None,
    ) -> None:
        self.reservations.pop(request_id, None)
        rank = decision.rank
        if rank is None:
            return
        self.idle_since[rank] = time.monotonic()
        if failed:
            self.unhealthy_until[rank] = time.monotonic() + self.cfg.metrics_ttl_s
        if self.store_confidence:
            if not failed and decision.store and decision.tier_tokens and cache_stats:
                self.store_confidence.sync_discovery(self.discovery)
                if self.discovery.fresh(rank):
                    self.store_confidence.observe(
                        decision.store.get("confidence"), rank, decision.tier_tokens[rank], cache_stats
                    )
            return
        claimed = decision.matches[rank]
        if actual_cached is not None and claimed > 0 and not failed:
            ratio = min(1.0, max(0.0, actual_cached / claimed))
            alpha = self.cfg.belief_alpha
            self.belief[rank] = (1 - alpha) * self.belief[rank] + alpha * ratio

    def update_engine_progress(self, rank, snapshot):
        if type(rank) is not int or not 0 <= rank < self.cfg.workers:
            raise ValueError("engine progress rank differs")
        self.engine_progress[rank] = snapshot
        if self.store_load:
            self.store_load.observe(rank, snapshot, self.phase_entries, self.discovery.ranks[rank])

    def engine_progress_status(self):
        now = time.monotonic()
        return [
            dict(
                available=bool(value and value.get("available")),
                schema=value.get("schema") if value else None,
                engine_epoch=value.get("engine_epoch") if value else None,
                revision=value.get("revision") if value else None,
                received_age_s=max(0, now - value["received_monotonic"]) if value else None,
                observed_age_s=max(0, now - value["observed_monotonic"])
                if value and value.get("available")
                else None,
                request_count=len(value.get("requests", [])) if value else None,
                registry=value.get("registry") if value else None,
                reason=value.get("reason") if value else "not received",
            )
            for value in self.engine_progress
        ]


class HotReplicaPlanner:
    """Optional idle-only prompt shipping; not a tensor-transfer implementation."""

    def __init__(self, cfg, policy):
        self.cfg, self.policy = cfg, policy
        self.misses: dict[int, list[float]] = {}
        self.cooldown: dict[int, float] = {}
        self.inflight: set[int] = set()

    def consider(self, tokens: list[int], decision: Decision) -> int | None:
        cfg, now = self.cfg, time.monotonic()
        if (
            decision.rank is None
            or not cfg.migration_enabled
            or not self.policy.metrics_fresh()
            or len(tokens) <= cfg.cuts[0]
        ):
            return None
        if max(decision.matches) <= decision.matches[decision.rank]:
            return None
        family = prefix_keys(tokens, cfg.cuts[:1], cfg.namespace)[cfg.cuts[0]]
        # Bound family tracking without retaining prompt contents.
        self.misses = {
            k: [t for t in v if now - t < cfg.migration_window_s]
            for k, v in self.misses.items()
            if v and now - v[-1] < cfg.migration_window_s
        }
        self.cooldown = {k: t for k, t in self.cooldown.items() if now - t < cfg.migration_cooldown_s}
        self.misses.setdefault(family, []).append(now)
        if len(self.misses[family]) < cfg.migration_hot_k or family in self.cooldown:
            return None
        candidates = [
            r
            for r in range(cfg.workers)
            if r not in self.inflight
            and decision.matches[r] == 0
            and decision.queue_ms[r] == 0
            and self.policy.running[r] == self.policy.waiting[r] == 0
            and now - self.policy.idle_since[r] >= cfg.migration_idle_s
            and now >= self.policy.unhealthy_until[r]
        ]
        if not candidates:
            return None
        rank = candidates[0]
        self.cooldown[family] = now
        self.inflight.add(rank)
        return rank
