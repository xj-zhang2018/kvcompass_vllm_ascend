"""Admission for adaptive AscendStore routing. All observations are local to the API."""

import math
import time

from .inflight_prefix import progress_depth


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


def _observed_depth(policy, rank, rid, now):
    entry = policy.phase_entries.get(rid)
    sample = policy.store_load.samples[rank]
    if not entry or entry["rank"] != rank or entry["phase"] != "prefill" or not sample:
        return 0
    observed, rows = sample
    row = rows.get(rid)
    if (
        not row
        or observed < entry.get("store_reserved_at", 0)
        or not 0 <= now - observed <= policy.cfg.metrics_ttl_s
        or row["prompt_tokens"] != entry["prompt_tokens"]
        or row["phase"] != "prefill"
        or row.get("preemptions")
    ):
        return 0
    completed = min(row["context_tokens"], row["prompt_tokens"] - row["remaining_prefill_tokens"])
    # The MTP tail must have been processed as well as shared.
    return progress_depth(policy.cfg.engine_contract, completed)


def producer_hint(policy, decision, view, signature, prompt_tokens):
    """Prefer an already progressing producer only for pressure-safe near ties.

    A shared prefix is a locality hint, never a readable checkpoint. Keep the
    original cache evidence, prices, score and reservations fully intact.
    """
    store = decision.store
    hint = dict(shared_tokens_hint=0, progress_tokens=0, applied=False, candidate_rank=None, reason="none")
    store["inflight_prefix"] = hint
    index = policy.inflight_prefixes
    producers = index.lookup(signature)
    if not any(producers):
        return
    hint["shared_tokens_hint"] = max(p[1] for p in producers if p)
    if any(decision.matches):
        hint["reason"] = "verified_prefix"
        return
    n, winner = view["rank"], decision.rank
    cfg = policy.cfg
    usage = view["kv_usage"]
    if not store["progress_ranks"][n] or not store["progress_ranks"][winner]:
        hint["reason"] = "stale_progress"
        return
    now = time.monotonic()
    hint["reason"] = "no_progress"
    options = []
    for rank, producer in enumerate(producers):
        if not producer or not store["progress_ranks"][rank] or now < policy.unhealthy_until[rank]:
            continue
        progress = index.best_progress(rank, signature, lambda rid: _observed_depth(policy, rank, rid, now))
        if not progress:
            continue
        hint["progress_tokens"] = max(hint["progress_tokens"], progress)
        # Co-location can at most avoid a transfer. It cannot claim a prefill
        # discount while the producer has not published its KV.
        allowance = min(cfg.gamma_ms_per_token, cfg.beta_ms_per_token[rank]) * progress
        gap = decision.scores_ms[rank] - decision.scores_ms[winner]
        if gap > allowance:
            hint["reason"] = "queue_cost"
            continue
        spare = free_after_prompt(cfg, usage[rank], prompt_tokens, 0)
        if (
            usage[rank] is None
            or usage[n] is None
            or (spare is not None and spare < 0)
            or view["scores"][rank] > view["scores"][n]
            or view["waiting"][rank] > view["waiting"][n]
            or store["decode_step_ms"][rank] > store["decode_step_ms"][n]
            or (usage[rank] > usage[n] and view["waiting"][rank])
        ):
            hint["reason"] = "pressure"
            continue
        options.append((gap - allowance, rank != winner, rank != n, rank, progress, gap))
    if options:
        _, _, _, rank, progress, gap = min(options)
        hint.update(
            progress_tokens=progress,
            candidate_rank=rank,
            original_rank=winner,
            score_gap_ms=gap,
            reason="already_local" if winner == rank else "producer_locality",
            applied=winner != rank,
        )
        decision.rank = rank
