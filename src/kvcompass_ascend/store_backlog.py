"""Price outstanding Decode work at admission, without modifying engine reservations."""

from dataclasses import replace

from .store_admission import pressure_guard, within_batch


def remaining_work(policy, decision, pending, view, horizon):
    """Return confirmed output budget still outstanding and queued future decode.

    Read the API's existing counters once per dispatch. They count accepted tokens
    (including MTP), unlike scheduled positions. Never extrapolate across recovery,
    preemption or an untracked request. Unknown is not an idle replica.
    """
    n = policy.cfg.workers
    states = policy.discovery.ranks
    maximum = policy.cfg.engine_contract["runtime_limits"]["max_model_len"]
    tracked, decoding = [0] * n, [0] * n
    live, future = [0] * n, [0] * n
    valid = [True] * n
    for rid, entry in policy.phase_entries.items():
        r = entry["rank"]
        tracked[r] += 1
        rec = pending.get(rid)
        limit = entry.get("output_tokens")
        if (
            not valid[r]
            or not rec
            or rec["dispatch_rank"] != r
            or rec.get("preempted")
            or rec.get("abort_requested")
            or rec.get("engine_error")
            or entry.get("store_generation") != (states[r].engine_epoch, states[r].recovery_generation)
            or type(limit) is not int
            or limit <= 0
        ):
            valid[r] = False
            continue
        limit = min(limit, maximum - entry["prompt_tokens"])
        done = rec["generated_tokens"]
        if limit <= 0 or type(done) is not int or not 0 <= done <= limit:
            valid[r] = False
        elif entry["phase"] == "decode" and done:
            decoding[r] += 1
            live[r] += min(horizon, limit - done)
        elif entry["phase"] == "prefill" and not done:
            # The first output is already priced by the prefill score.
            future[r] += min(horizon, limit - 1)
        else:
            valid[r] = False

    inflight = view["inflight"]
    store = decision.store
    return [
        (live[r], future[r])
        if valid[r] and tracked[r] == inflight[r] and decoding[r] == store["decode_counts"][r]
        else None
        for r in range(n)
    ]


def balance_decode(policy, decision, pending, view, fitting, prior, tokens, output_tokens):
    """Break close contests using work beyond the interleaved prefill rounds.

    Compare against the *post-guard* winner. Output limits are upper bounds, so
    never trade more than one calibrated prefill batch, or a verified hit, for
    the estimated improvement. Use the same measured rate for all replicas.
    """
    store = decision.store
    info = store["joint"]
    if (
        pending is None
        or type(output_tokens) is not int
        or output_tokens <= 1
        or prior not in fitting
        or len(fitting) < 2
        or not store.get("capacity")
        or not view.get("inflight")
        or not any(store["decode_counts"])
    ):
        return
    cfg = policy.cfg
    maximum = cfg.engine_contract["runtime_limits"]["max_model_len"]
    horizon = min(output_tokens, maximum - tokens) - 1
    if horizon <= 0:
        return
    work = remaining_work(policy, decision, pending, view, horizon)
    if work[prior] is None:
        return
    specs = {
        (getattr(policy.discovery.ranks[r], "execution", None) or {}).get("num_speculative_tokens")
        for r in fitting
    }
    if len(specs) != 1:
        return
    drafts = specs.pop()
    if type(drafts) is not int or drafts < 0:
        return
    # A step can yield up to 1+drafts accepted tokens. Use the optimistic
    # rate instead of multiplying every requested token by the full step.
    rate = store["decode_ms_per_sequence"] / (1 + drafts)
    penalty = info["decode_cost_ms"]
    extra = [
        None if w is None else rate * w[1] + max(0.0, rate * w[0] - store["decode_ms"][r] - penalty[r])
        for r, w in enumerate(work)
    ]
    info.update(prior_rank=prior, backlog_ms=extra)
    scores = info["scores_ms"]
    winner = prior
    for r in fitting:
        if r == prior or extra[r] is None or extra[r] >= extra[prior]:
            continue
        if (
            decision.matches[r] < decision.matches[prior]
            or decision.matches[r] * decision.effective_belief[r]
            < decision.matches[prior] * decision.effective_belief[prior]
            or decision.reload_ms[r] > decision.reload_ms[prior]
            or not within_batch(cfg, decision, r, tokens)
            or scores[r] + extra[r] >= scores[winner] + extra[winner]
        ):
            continue
        if pressure_guard(cfg, replace(decision, rank=r), view, tokens)[0]:
            continue
        winner = r
    if winner != prior:
        return winner
