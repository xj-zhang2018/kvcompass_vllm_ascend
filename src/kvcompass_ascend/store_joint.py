"""Additional work caused by admitting one prompt, separate from work already queued."""

import time
from dataclasses import replace

from .store_admission import pressure_guard
from .store_backlog import balance_decode
from .store_capacity import capacity_plan
from .store_confidence import routing_verified


def _incremental_decode(decision, tokens, batch):
    """Charge existing decoders for the *new* prefill's share of batch time.

    The old queue score already accounts for the decode rounds during queued
    prefills. A fractional final batch avoids charging a full round to every
    near-complete hit. Negative/extra reuse cannot generate a credit.
    """
    return [
        step * max(0, tokens - match * weight) / batch
        for step, match, weight in zip(
            decision.store["decode_step_ms"], decision.matches, decision.effective_belief
        )
    ]


def joint_select(policy, decision, view, tokens, output_tokens, deadline_ns=None, *, pending=None):
    """Re-rank healthy candidates before the native guard. Do not rewrite hit evidence."""
    store = decision.store
    base = decision.rank
    info = dict(original_rank=base, rank=base, reason="no_data")
    store["joint"] = info

    def out_of_time():
        if deadline_ns is None or time.perf_counter_ns() < deadline_ns:
            return False
        info["reason"] = "budget"
        store.setdefault("optional_skipped", "selection_budget")
        return True

    if out_of_time():
        return
    cfg = policy.cfg
    limits = (cfg.engine_contract or {}).get("runtime_limits") or {}
    batch = limits.get("max_num_batched_tokens")
    if type(batch) is not int or batch <= 0 or not view or not routing_verified(store["confidence"]):
        return
    now = time.monotonic()
    plan = capacity_plan(policy, decision, view, tokens, output_tokens, now, deadline_ns=deadline_ns)
    if out_of_time():
        return
    store["capacity"] = plan
    # Missing proof of spare capacity must never make an unobserved DP look cheaper.
    fresh = store["progress_ranks"]
    if not fresh[base] or policy.unhealthy_until[base] > now:
        return
    penalty = _incremental_decode(decision, tokens, batch)
    scores = [cost + extra for cost, extra in zip(decision.scores_ms, penalty)]
    info.update(reason="same", decode_cost_ms=penalty, scores_ms=scores)
    spare = plan["spare_blocks"] if plan else [None] * cfg.workers
    comparable = [
        r
        for r in range(cfg.workers)
        if fresh[r]
        and now >= policy.unhealthy_until[r]
        and (plan is None or (spare[base] is not None and spare[r] is not None))
    ]
    if not comparable:
        return
    fitting = [r for r in comparable if spare[r] is None or spare[r] >= 0]
    if not fitting:
        # Keep the original guard when all ranks are under pressure.
        return

    # Compare against where the previous native guard would actually send
    # this request. A conservative page estimate alone must never discard a
    # longer verified prefix or send a request to a much longer queue.
    native = view["rank"]
    protected = now >= policy.unhealthy_until[native]
    old_gate = protected and pressure_guard(cfg, decision, view, tokens)[0]
    reference = native if old_gate else base
    if reference not in comparable:
        return
    at_risk = reference not in fitting
    # Bound the cost of moving by one prefill batch, scaled by the fraction
    # of the new allocation that cannot fit. This is not a hard exclusion.
    risk = 0.0
    if at_risk:
        fraction = min(1.0, -spare[reference] / max(1, plan["new_blocks"][reference]))
        risk = fraction * min(tokens, batch) * cfg.beta_ms_per_token[reference]
    info.update(reference_rank=reference, capacity_risk_ms=risk)
    eligible = []
    for r in fitting:
        if r == reference or r == base:
            continue
        if (
            decision.matches[r] < decision.matches[reference]
            or decision.matches[r] * decision.effective_belief[r]
            < decision.matches[reference] * decision.effective_belief[reference]
        ):
            continue
        if scores[r] >= scores[reference] + risk:
            continue
        if not at_risk and (
            penalty[r] >= penalty[reference] or decision.reload_ms[r] > decision.reload_ms[reference]
        ):
            continue
        if protected and pressure_guard(cfg, replace(decision, rank=r), view, tokens)[0]:
            continue
        eligible.append(r)
    proposed = None
    reason = "same"
    if eligible:
        proposed = min(eligible, key=lambda r: (scores[r], view["scores"][r], r))
        reason = "capacity" if at_risk else "decode"

    # If the old winner would hit a pressure guard, its effective destination
    # is native. Retain the original fallback (and reason) unless we improve it.
    if protected and pending is not None and not out_of_time():
        prior = proposed if proposed is not None else reference
        balanced = balance_decode(policy, decision, pending, view, fitting, prior, tokens, output_tokens)
        if balanced is not None:
            proposed, reason = balanced, "backlog"
    if out_of_time() or proposed is None:
        return
    decision.rank = proposed
    info.update(rank=proposed, reason=reason)
