"""Single-request estimates relative to the pinned native candidate; no counterfactual actual hit claim."""

import math

from .index import DRAM
from .load_model import service_ms


def native_gain_evidence(cfg, decision, native_view, prompt_tokens):
    if native_view is None or type(prompt_tokens) is not int or prompt_tokens <= 0:
        raise ValueError("native gain needs a native preview and actual prompt length")
    candidate, native = decision["rank"], native_view["rank"]
    if any(type(r) is not int or not 0 <= r < cfg.workers for r in (candidate, native)):
        raise ValueError("candidate/native rank outside configured workers")
    for key in ("matches", "effective_belief", "queue_ms", "tiers"):
        if len(decision[key]) != cfg.workers:
            raise ValueError("decision shape differs from workers")
    reloads = decision.get("reload_ms")
    if reloads is not None and (
        len(reloads) != cfg.workers
        or any(type(ms) not in (int, float) or not math.isfinite(ms) or ms < 0 for ms in reloads)
    ):
        raise ValueError("invalid reload estimate")
    if cfg.ssd_enabled and reloads is None:
        raise ValueError("tier-aware decisions require mixed-tier reload estimates")
    effective, residual, estimates = [], [], []
    for rank in range(cfg.workers):
        match, belief, queue = (decision[k][rank] for k in ("matches", "effective_belief", "queue_ms"))
        if (
            type(match) is not int
            or not 0 <= match <= prompt_tokens
            or not math.isfinite(belief)
            or not 0 <= belief <= 1
            or not math.isfinite(queue)
            or queue < 0
        ):
            raise ValueError("invalid reuse or queue estimate")
        reused = match * belief
        prefill = cfg.beta_ms_per_token[rank] * (prompt_tokens - reused)
        if reloads is not None:
            reload_ms = reloads[rank]
        else:
            # Journals from before tier-aware routing used one medium per prefix.
            reload_ms = cfg.gamma_ms_per_token * reused if decision["tiers"][rank] == DRAM else 0.0
        effective.append(reused)
        residual.append(prefill)
        estimates.append(cfg.network_ms[rank] + queue + service_ms(cfg, rank) + prefill + reload_ms)
    if any(not math.isfinite(value) for value in estimates):
        raise ValueError("unpriced latency estimate is not finite")
    gain_tokens = effective[candidate] - effective[native]
    net_ms = estimates[native] - estimates[candidate]
    if cfg.ssd_enabled:
        advantage = (
            cfg.beta_ms_per_token[candidate] * effective[candidate]
            - reloads[candidate]
            - (cfg.beta_ms_per_token[native] * effective[native] - reloads[native])
        )
    else:
        advantage = gain_tokens
    if candidate == native:
        gate = "native_already_best"
    elif advantage <= 0:
        gate = "no_native_cache_advantage"
    elif net_ms <= 0:
        gate = "no_native_latency_advantage"
    else:
        gate = None
    return dict(
        gate=gate,
        candidate_rank=candidate,
        native_rank=native,
        effective_gain_over_native_tokens=gain_tokens,
        estimated_prefill_saving_ms=residual[native] - residual[candidate],
        estimated_extra_queue_ms=decision["queue_ms"][candidate] - decision["queue_ms"][native],
        estimated_net_saving_ms=net_ms,
        unpriced_estimates_ms=estimates,
        capacity_price_used_for_admission=False,
    )
