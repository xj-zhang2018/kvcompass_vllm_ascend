"""Admission for adaptive AscendStore routing. All observations are local to the API."""

import math
import time

from .inflight_prefix import _geometry, progress_depth


def instantaneous_decode_ms(counts, contexts, per_sequence):
    """One round, independent of how many prefill batches are queued on the replica."""
    mean_context = sum(contexts) / max(1, sum(counts))
    return [
        per_sequence * (count + context / max(1, mean_context)) / 2
        for count, context in zip(counts, contexts)
    ]


def free_after_prompt(cfg, usage, prompt_tokens, local):
    """Optimistic spare blocks after adding only the uncached full-attention pages.

    Real allocation stays with vLLM. Loading a pool hit still needs HBM. Do not assume
    a fixed checkpoint count or that every logical group consumes a full prompt.
    """
    contract = cfg.engine_contract or {}
    pool = contract.get("pool_blocks")
    pages = [g["block_size"] for g in contract.get("groups", ()) if g["kind"] == "full_attention"]
    if not pages or not pool or usage is None or prompt_tokens is None:
        return None
    need = sum(math.ceil(prompt_tokens / size) - local // size for size in pages)
    # vLLM 0.30 BlockPool.get_usage excludes the reserved null block.
    return round((1 - usage) * (pool - 1)) - need


def pressure_guard(cfg, decision, view, prompt_tokens):
    """Compare the proposed rank with the native preview at the same dispatch."""
    a, n = decision.rank, view["rank"]
    store = decision.store
    step = store["decode_step_ms"]
    usage, waiting = view["kv_usage"], view["waiting"]
    if a == n or usage[a] is None or usage[n] is None:
        return None, None

    def value(r):
        reuse = decision.effective_belief[r] * decision.matches[r]
        return cfg.beta_ms_per_token[r] * reuse - decision.reload_ms[r]

    def spare(r):
        # Only the physical lower bound may force native fallback. Soft
        # reservations are used when choosing comparable alternatives.
        return free_after_prompt(cfg, usage[r], prompt_tokens, decision.tier_tokens[r][0])

    gain = value(a) - value(n)
    remaining, native_remaining = spare(a), spare(n)
    detail = dict(
        candidate_rank=a,
        native_rank=n,
        net_cache_gain_ms=gain,
        candidate_spare_blocks=remaining,
        native_spare_blocks=native_remaining,
        step_delta_ms=step[a] - step[n],
    )
    if remaining is not None and native_remaining is not None and remaining < 0 <= native_remaining:
        return "store_capacity_pressure", detail
    if gain > 0 or view["scores"][a] <= view["scores"][n]:
        return None, detail
    fresh = store["progress_ranks"]
    # Stale progress must not manufacture a Decode advantage.
    no_step_gain = not (fresh[a] and fresh[n]) or step[a] >= step[n]
    if no_step_gain and usage[a] > usage[n] and waiting[a] > waiting[n]:
        return "store_decode_pressure", detail
    # Keep genuine prefill load balancing. A shorter queue can lower total
    # interference even if the next decode step is more expensive.
    if not any(decision.matches) and no_step_gain and store["decode_ms"][a] >= store["decode_ms"][n]:
        return "cold_native_pressure", detail
    return None, detail


def _producer_window(policy, decision, rank, rid, depth, now):
    """Estimate when a shared cut might become usable, without assuming a cache hit."""
    cfg = policy.cfg
    entry = policy.phase_entries.get(rid)
    sample = policy.store_load.samples[rank]
    state = policy.discovery.ranks[rank]
    if not entry or entry["rank"] != rank or entry["phase"] != "prefill" or not sample:
        return "no_sample", None
    observed, rows = sample
    reserved = entry.get("store_reserved_at", 0)
    if not 0 <= now - observed <= cfg.metrics_ttl_s or entry.get("store_generation") not in (
        None,
        (state.engine_epoch, state.recovery_generation),
    ):
        return "stale_progress", None
    row = rows.get(rid)
    if row and (row["prompt_tokens"] != entry["prompt_tokens"] or row.get("preemptions")):
        return "stale_progress", None
    beta = cfg.beta_ms_per_token[rank]
    if observed < reserved or row is None:
        # No bridge across a missing row in a *newer* snapshot. Only a dispatch
        # newer than a healthy poll has a known explanation for the absence.
        if not (observed < reserved <= now and now - reserved <= cfg.metrics_ttl_s):
            return "no_sample", None
        phase, completed = "awaiting_poll", 0
    elif row["phase"] == "waiting":
        phase, completed = "waiting", 0
    elif row["phase"] == "prefill":
        completed = min(row["context_tokens"], row["prompt_tokens"] - row["remaining_prefill_tokens"])
        progress = min(depth, progress_depth(cfg.engine_contract, completed))
        if progress:
            return "observed", dict(progress_tokens=progress, credit_tokens=progress)
        phase = "unaligned"
    else:
        # Loading includes unconfirmed scheduled tokens. Never extrapolate them.
        return ("loading" if row["phase"] == "loading" else "no_progress"), None

    store = decision.store
    plan = store.get("capacity")
    unavailable = "no_sample" if phase == "awaiting_poll" else phase
    if not plan or plan["spare_blocks"][rank] is None or not reserved:
        return unavailable, None
    # Only predict through a cold producer. A hit/load may itself depend on a
    # different checkpoint, and could be waiting for that other producer.
    if entry.get("store_local_tokens") or any(entry.get("store_tokens", ())):
        return unavailable, None
    geometry = _geometry(cfg.engine_contract)
    if geometry is None:
        return unavailable, None
    _, lookahead = geometry
    length = entry["prompt_tokens"]
    # Price all other queued prefill as preceding this producer. This is
    # deliberately conservative for work submitted after it. Compare against
    # the earlier of dispatching here and starting on the current best DP.
    own = beta * (length - completed)
    before = max(0.0, store["prefill_ms"][rank] - own)
    ready = max(before, store["pending_reload_ms"][rank]) + beta * max(0, depth + lookahead - completed)
    start = min(decision.queue_ms[decision.rank], decision.queue_ms[rank])
    if start <= ready or not math.isfinite(start):
        return "too_late", None
    # Slack is a bounded preference, not a probability or an advance on KV.
    # A small shared stem on a long prompt must not concentrate cold traffic.
    credit = depth * (depth / length) * ((start - ready) / start)
    return "predicted", dict(
        progress_tokens=0,
        credit_tokens=credit,
        predicted_tokens=depth,
        ready_ms=ready,
        start_ms=start,
        source_phase=phase,
    )


def producer_hint(policy, decision, view, signature, prompt_tokens, *, deadline_ns=None):
    """Allow near-tie affinity only when fallback and budget checks remain valid."""
    store = decision.store
    hint = dict(shared_tokens_hint=0, progress_tokens=0, applied=False, candidate_rank=None, reason="none")
    store["inflight_prefix"] = hint

    def expired():
        if deadline_ns is None or time.perf_counter_ns() < deadline_ns:
            return False
        store.setdefault("optional_skipped", "hint_budget")
        hint["reason"] = "budget"
        return True

    if expired():
        return
    n, winner = view["rank"], decision.rank
    cfg, index = policy.cfg, policy.inflight_prefixes
    if not store["confidence"]["pool_verified"]:
        return
    fresh = store["progress_ranks"]
    now = time.monotonic()
    scores = store.get("joint", {}).get("scores_ms", decision.scores_ms)
    usage = view["kv_usage"]
    plan = store.get("capacity")
    best = None
    verified = any(decision.matches)
    protect_decode = store.get("joint", {}).get("reason") == "decode"
    for rank in range(cfg.workers):
        for rid, depth in index.matching(rank, signature):
            if expired():
                return
            hint["shared_tokens_hint"] = max(hint["shared_tokens_hint"], depth)
            if verified:
                hint["reason"] = "verified_prefix"
                continue
            if not (fresh[n] and fresh[winner] and fresh[rank]) or now < policy.unhealthy_until[rank]:
                hint["reason"] = "stale_progress"
                continue
            stage, data = _producer_window(policy, decision, rank, rid, depth, now)
            if data is None:
                if "stage" not in hint:
                    hint["reason"] = stage
                continue
            if stage == "observed" or "stage" not in hint:
                hint["stage"] = stage
            hint["progress_tokens"] = max(hint["progress_tokens"], data["progress_tokens"])
            gap = scores[rank] - scores[winner]
            allowance = min(cfg.gamma_ms_per_token, cfg.beta_ms_per_token[rank]) * data["credit_tokens"]
            if gap > allowance:
                hint["reason"] = "queue_cost"
                continue
            spare = (
                plan["spare_blocks"][rank] if plan else free_after_prompt(cfg, usage[rank], prompt_tokens, 0)
            )
            if (
                usage[rank] is None
                or usage[n] is None
                or (plan and spare is None)
                or (spare is not None and spare < 0)
                or view["scores"][rank] > view["scores"][n]
                or view["waiting"][rank] > view["waiting"][n]
                or store["decode_step_ms"][rank] > store["decode_step_ms"][n]
                or (usage[rank] > usage[n] and view["waiting"][rank])
                or (
                    (stage == "predicted" or protect_decode)
                    and (
                        usage[winner] is None
                        or usage[rank] > usage[winner]
                        or store["decode_step_ms"][rank] > store["decode_step_ms"][winner]
                    )
                )
            ):
                hint["reason"] = "pressure"
                continue
            key = (stage != "observed", gap - allowance, rank != winner, rank != n, rank)
            if best is None or key < best[0]:
                best = key, rank, gap, stage, data
    if best is not None and not expired():
        _, rank, gap, stage, data = best
        hint.update(
            data,
            stage=stage,
            candidate_rank=rank,
            original_rank=winner,
            score_gap_ms=gap,
            reason="already_local" if winner == rank else "producer_locality",
            applied=winner != rank,
        )
        decision.rank = rank
