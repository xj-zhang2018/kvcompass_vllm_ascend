"""Estimate near-term HBM demand from existing 0.30 API and scheduler observations.

Never reserve real pages. The native usage, dispatch and progress observations
are asynchronous, so this is an admission estimate, not an allocator guarantee.
"""

import time
from math import isfinite


def _positive(n):
    return type(n) is int and n > 0


def _pages(tokens, size):
    return (tokens + size - 1) // size


def _extra_checkpoint(group, start, end, hash_size, drop):
    """Apply the 0.30 Mamba prefill checkpoint predicate only for a configured slot."""
    alignment = group.get("prefill_checkpoint_alignment")
    if not (
        _positive(group.get("num_prefill_checkpoint_blocks"))
        and _positive(alignment)
        and _positive(hash_size)
    ):
        return 0
    size = group["block_size"]
    pos = ((end - 1) // hash_size - drop) * hash_size
    return int(
        start % hash_size == 0
        and _pages(end, size) - 2 > (start - 1) // size
        and start + hash_size <= pos
        and (pos - start) % alignment == 0
    )


def _rank_budget(policy, rank, now, layout, prompt, output, tier_tokens):
    state = policy.discovery.ranks[rank]
    observed, rows = policy.store_load.samples[rank]
    full, recurrent, maximum, hash_size, drop = layout
    execution = getattr(state, "execution", None) or {}
    spec = execution.get("num_speculative_tokens")
    lookahead = spec if _positive(spec) else 0

    def admission(tokens, reused, external, limit):
        # A pool hit needs destination HBM. Only complete local attention
        # pages can lower the estimate. Partial local tails can require CoW.
        ahead = min(lookahead, limit - 1) if _positive(limit) else lookahead
        end = min(maximum, tokens + ahead)
        pages = sum(_pages(end, size) - reused // size for size in full)
        # In align mode only a running state is required per group. Do not
        # translate draft *tokens* into speculative Mamba *blocks*.
        for group in recurrent:
            pages += 1 + _extra_checkpoint(group, reused + external, tokens, hash_size, drop)
            scratch = group.get("num_speculative_blocks")
            if _positive(scratch):
                pages += scratch
        return pages

    pending = growth = 0
    limits = policy.cfg.engine_contract["runtime_limits"]
    budget = limits["max_num_batched_tokens"]
    slots = limits.get("max_num_seqs") or budget
    for rid, entry in policy.phase_entries.items():
        if entry["rank"] != rank:
            continue
        epoch = entry.get("store_generation")
        if epoch is not None and epoch != (state.engine_epoch, state.recovery_generation):
            continue
        length, limit = entry["prompt_tokens"], entry.get("output_tokens")
        reserved = entry.get("store_reserved_at", 0)
        row = rows.get(rid) if observed >= reserved else None
        if reserved > now or (row and row["prompt_tokens"] != length):
            continue
        if row is None and (not reserved or now - reserved > policy.cfg.metrics_ttl_s):
            # An API dispatch can precede the first engine row. Limit this
            # bridge to one freshness window, and never resurrect old work.
            continue
        replay = row and row.get("preemptions")
        if entry["phase"] == "decode" and not replay and (not row or row["phase"] != "decode"):
            # The API has already seen a first token. The previous prefill
            # snapshot no longer describes the outstanding allocation.
            continue
        if not row or row["phase"] == "waiting":
            # A burst can convey many requests between two snapshots.
            # Charge at most a batch of upcoming admissions in API order.
            # One async receive may exceed a compute batch, but its whole
            # destination must fit; do not extrapolate that to the queue.
            if budget > 0 and slots > 0:
                target = row.get("prefill_target", length) if replay else length
                reused = 0 if replay else entry.get("store_local_tokens", 0)
                external = 0 if replay else sum(entry.get("store_tokens") or ())
                frontier = min(target, reused + max(external, budget))
                pending += admission(frontier, reused, external, limit if frontier == target else None)
                budget -= max(1, frontier - reused)
                slots -= 1
            continue
        context = row["context_tokens"]
        scheduled = row.get("scheduled_tokens", context)
        if type(scheduled) is not int or scheduled < context or scheduled > maximum:
            continue
        if row["phase"] == "loading":
            # Async receive allocates destination slots before copying, with
            # lookahead deferred until the next forward.
            scheduled = max(scheduled, row["external_tokens"])
            held = scheduled
        else:
            held = min(maximum, scheduled + lookahead)
        if row["phase"] == "decode":
            # One near-term decode step, including draft candidates, with a
            # hard stop at the last output position needing a forward.
            end = min(maximum, scheduled + 1 + lookahead)
            if _positive(limit):
                end = min(end, length + limit - 1)
            if end <= scheduled:
                continue
            next_slots = min(maximum, end + lookahead)
            growth += sum(_pages(next_slots, size) - _pages(held, size) for size in full)
            growth += sum(
                _pages(end, g["block_size"]) > _pages(scheduled, g["block_size"]) for g in recurrent
            )
            continue

        target = row.get("prefill_target", length)
        if target <= scheduled:
            continue
        end = min(maximum, target + lookahead)
        pending += sum(_pages(end, size) - _pages(held, size) for size in full)
        for group in recurrent:
            size = group["block_size"]
            # Earlier align states are recycled; charge at most one move.
            pending += _pages(target, size) > _pages(scheduled, size)
            pending += _extra_checkpoint(group, scheduled, target, hash_size, drop)
    return pending, growth, admission(prompt, tier_tokens[0], sum(tier_tokens[1:]), output)


def capacity_plan(policy, decision, view, prompt_tokens, output_tokens, now, *, deadline_ns=None):
    """Return per-rank page estimates or None where the legacy check is preferable."""
    cfg = policy.cfg
    contract = cfg.engine_contract or {}
    pool = contract.get("pool_blocks")
    limits = contract.get("runtime_limits") or {}
    maximum = limits.get("max_model_len")
    usage = (view or {}).get("kv_usage")
    load = getattr(policy, "store_load", None)
    if (
        not _positive(pool)
        or pool <= 1
        or not _positive(maximum)
        or not _positive(limits.get("max_num_batched_tokens"))
        or not _positive(prompt_tokens)
        or prompt_tokens > maximum
        or not usage
        or not getattr(decision, "tier_tokens", None)
        or load is None
    ):
        return None
    groups = contract.get("groups") or ()
    full = [g.get("block_size") for g in groups if g.get("kind") == "full_attention"]
    if not full or any(not _positive(g.get("block_size")) for g in groups):
        return None
    recurrent = [g for g in groups if g["kind"] == "mamba" and contract.get("mamba_cache_mode") == "align"]
    hash_size = (contract.get("geometry") or {}).get("hash_block_size")
    layout = full, recurrent, maximum, hash_size, bool(contract.get("eagle_full_group_ids"))
    plan = {
        k: [None] * cfg.workers for k in ("pending_blocks", "growth_blocks", "new_blocks", "spare_blocks")
    }
    for rank, state in enumerate(policy.discovery.ranks):
        if deadline_ns is not None and time.perf_counter_ns() >= deadline_ns:
            # Never use a plan truncated between two ranks.
            return None
        if rank >= len(usage) or rank >= len(decision.tier_tokens) or not decision.tier_tokens[rank]:
            continue
        sample = load.samples[rank]
        used = usage[rank]
        local = decision.tier_tokens[rank][0]
        if (
            type(used) not in (int, float)
            or not isfinite(used)
            or not 0 <= used <= 1
            or type(local) is not int
            or not 0 <= local <= prompt_tokens
            or not sample
            or not state.engine_epoch
            or load.generations[rank] != (state.engine_epoch, state.recovery_generation, state.store_identity)
            or not 0 <= now - sample[0] <= cfg.metrics_ttl_s
            or not policy.discovery.fresh(rank)
        ):
            continue
        pending, growth, new = _rank_budget(
            policy, rank, now, layout, prompt_tokens, output_tokens, decision.tier_tokens[rank]
        )
        plan["pending_blocks"][rank] = pending
        plan["growth_blocks"][rank] = growth
        plan["new_blocks"][rank] = new
        # vLLM 0.30 BlockPool.get_usage excludes the null block.
        plan["spare_blocks"][rank] = round((1 - used) * (pool - 1)) - pending - growth - new
    return plan if any(v is not None for v in plan["spare_blocks"]) else None
