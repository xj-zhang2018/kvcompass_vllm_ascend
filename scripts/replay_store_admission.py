"""Single-epoch, pre-upgrade adaptive journal screening. No inference or future cache simulation."""

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from audit_store_routing import aisbench_evidence, assess

from kvcompass_ascend.active import affinity_admission
from kvcompass_ascend.config import Config
from kvcompass_ascend.policy import RouterPolicy
from kvcompass_ascend.store_admission import instantaneous_decode_ms


class FrozenPolicy(RouterPolicy):
    """Use the production scorer with the recorded, pre-dispatch tier and queue observations."""

    def __init__(self, cfg, status):
        ranks = status["discovery"]["ranks"]
        if not status["shared_store_verified"] or len(ranks) != cfg.workers:
            raise ValueError("one verified shared pool is required")
        # The private physical pool ID is not logged. Only equality matters here.
        states = [
            SimpleNamespace(
                engine_epoch=r["engine_epoch"],
                recovery_generation=r["recovery_generation"],
                store_identity="0" * 64,
                contract=cfg.engine_contract,
                layout_verified=r["layout_verified"],
                coverage=r["coverage"],
                tier_observed_at=time.monotonic(),
                tier_valid_until=math.inf,
            )
            for r in ranks
        ]
        super().__init__(cfg, SimpleNamespace(ranks=states, fresh=lambda r: True), store_routing="adaptive")
        self.store_load.estimate = self.estimate

    def _lookup(self, tokens, tier_tokens, store):
        tier_tokens[:] = self.original["tier_tokens"]
        return self.original["matches"], self.original["tiers"]

    def estimate(self, policy, tier_tokens):
        store = self.original["store"].copy()
        store["decode_step_ms"] = instantaneous_decode_ms(
            store["decode_counts"], store["decode_context_tokens"], store["decode_ms_per_sequence"]
        )
        return self.original["queue_ms"], store

    def replay(self, dispatch):
        self.original = original = dispatch["decision"]
        if "confidence" in original["store"] or original["reason"] != "kvcompass":
            raise ValueError("expected pre-upgrade adaptive scores")
        if not dispatch["load_snapshot"]["metrics_fresh"]:
            raise ValueError("missing fresh measurements")
        self.metrics_at = time.monotonic()
        self.metrics_error = None
        self.store_load.extra = original["store"]["excess_by_tier"]
        prompt = dispatch["prompt_tokens"]
        start = self.rotation
        # The old journal must reproduce *before* any decision differences are counted.
        self.store_confidence.sync_discovery(self.discovery)
        if not self.store_confidence.pool_verified:
            raise ValueError("unverified pool generation")
        saved, previous = self.store_confidence, self.belief
        self.store_confidence, self.belief = None, original["effective_belief"]
        try:
            control = self.decide(range(prompt))
        finally:
            self.store_confidence, self.belief, self.rotation = saved, previous, start
        if control.rank != original["rank"] or not all(
            math.isclose(a, b, abs_tol=1e-7)
            for a, b in zip(control.scores_ms, original["scores_ms"], strict=True)
        ):
            raise ValueError("old scores or rotation did not reproduce")
        return self.decide(range(prompt))


def screen(cfg, rows, status, window):
    audit = assess(rows, status, expected_requests=window["business_count"], aisbench=window)
    if (
        not audit["integrity"]["passed"]
        or audit["config_sha256"] != cfg.fingerprint()
        or audit["store_routing"] != "adaptive"
        or cfg.policy != "kvcompass"
        or cfg.affinity_admission_enabled
        or any(k != "engine_state_bootstrap" for k in audit["epoch_invalidations"])
    ):
        raise ValueError("need a complete, matching single-generation adaptive run")
    warmup = set(audit["excluded_aisbench_warmup_ids"])
    policy = FrozenPolicy(cfg, status)
    pending, changed, reviewed, gates = {}, [], [], Counter()
    ordinal = scored = previous_changes = new_changes = 0
    for event in rows:
        rid = event.get("request_id")
        if event["type"] == "engine_preemption" and rid in pending:
            pending[rid]["preempted"] = True
        if event["type"] == "finish" and rid in pending:
            entry = pending.pop(rid)
            # Only actual historical feedback, never invent a hit for an unselected candidate.
            policy.store_confidence.observe(
                entry["confidence"],
                entry["rank"],
                entry["tiers"],
                dict(event, prompt_tokens=entry["prompt"], preempted=entry.get("preempted", False)),
            )
        if event["type"] != "dispatch":
            continue
        business = rid not in warmup
        ordinal += business
        if event["decision"] is None:
            if event["routing_mode"] != "native":
                raise ValueError("unexplained dispatch without decision")
            continue
        new = policy.replay(event)
        old = event["dispatch_rank"]
        pending[rid] = dict(
            confidence=new.store["confidence"],
            rank=old,
            tiers=new.tier_tokens[old],
            prompt=event["prompt_tokens"],
        )
        if not business:
            continue
        view = event["load_snapshot"]["native_lb"]
        native = view["rank"]
        scored += 1
        previous_changes += old != native
        gate, _ = affinity_admission(policy, new, view, event["prompt_tokens"])
        if event.get("fallback_reason") not in (None, "cold_native_pressure"):
            gate = event["fallback_reason"]
        gates[gate or "active"] += 1
        rank = native if gate else new.rank
        new_changes += rank != native
        if rank != old:
            changed.append(dict(ordinal=ordinal, old=old, proposed=rank, reason=gate or "tier_confidence"))
        if event["decision"]["rank"] != new.rank:
            reviewed.append(ordinal)
    if ordinal != window["business_count"] or pending:
        raise ValueError("incomplete journal")
    return dict(
        requests=ordinal,
        scored=scored,
        old_overrides=previous_changes,
        proposed_overrides=new_changes,
        gates=dict(gates),
        confidence_reranks=reviewed,
        differences=changed,
        confidence=policy.store_confidence.status(),
        scope="Frozen historical dispatches. No prefix digests or P1 counterfactual. No speedup claim.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in (args.run / "journal.jsonl").read_text().splitlines() if line]
    result = screen(
        Config.load(args.config),
        rows,
        json.loads((args.run / "status.json").read_text()),
        aisbench_evidence((args.run / "aisbench.stdout.log").read_text()),
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
