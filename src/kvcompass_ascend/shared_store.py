"""A shared view of verified pool chains. Local HBM never leaves its DP slot."""

import math
import re
import time
from collections import OrderedDict

from .index import DRAM, SSD


class StoreWithdrawals:
    """Fence older positive reads from another observer until its next pool scan.

    A removed claim can also mean that a key fell out of a rank's polling window.
    It is therefore a reason to require fresher evidence, not a permanent eviction.
    Keep this fence across an individual subscriber's reconnect or snapshot swap.
    """

    def __init__(self, limit):
        self.limit = limit
        self.removed = OrderedDict()
        self.latest = self.floor = 0.0

    def record(self, rank, state, ident):
        if not verified_observation(state, time.monotonic()):
            return
        self._remember((state.store_identity, ident), state.tier_observed_at, rank)

    def merge(self, staging):
        """Commit withdrawals received while a new snapshot was catching up."""
        self.floor = max(self.floor, staging.floor)
        self.latest = max(self.latest, staging.latest)
        for key, (observed, rank) in staging.removed.items():
            self._remember(key, observed, rank)

    def discard_before(self, oldest_scan):
        """Once every observer has rechecked its window, the fence is redundant."""
        while self.removed and next(iter(self.removed.values()))[0] < oldest_scan:
            self.removed.popitem(last=False)

    def _remember(self, key, observed, rank):
        if key not in self.removed and len(self.removed) >= self.limit:
            # Bound memory even with continual turnover. A subsequent, complete
            # refresh is sufficient to re-certify all earlier observations.
            self.floor = self.latest
            self.removed.clear()
        if observed >= self.removed.get(key, (0.0, None))[0]:
            self.removed[key] = (observed, rank)
            self.removed.move_to_end(key)
        self.latest = max(self.latest, observed)

    def blocked(self, rank, state, key, local, modes, rejected):
        observed = state.tier_observed_at
        if observed > self.latest:
            return False
        if observed <= self.floor:
            return True
        # Only on overlapping scans. Check the same complete chain chosen in
        # Discovery.tier_tokens, including interior pages, not just its endpoint.
        invalid = rejected.setdefault((rank, local), set())
        for group, mode in modes.items():
            _, name = min(
                (node.external_tier, name)
                for name in state.evidence[(group, key)]
                if (node := state.nodes[(group, name)]).external_tier and node.required_hbm_prefix <= local
            )
            suffix = []
            while name is not None and state.content[name][1] > local:
                ident = (group, name)
                removed, reporter = self.removed.get((state.store_identity, ident), (0.0, None))
                if ident in invalid or removed > observed or (removed == observed and reporter != rank):
                    # One missing root can invalidate every deeper cut. Avoid
                    # traversing the same chain once per shorter candidate.
                    invalid.update(suffix)
                    return True
                if mode == "checkpoint":
                    break
                suffix.append(ident)
                name = state.nodes[ident].parent
        return False


def verified_observation(state, now):
    stamp = state.tier_observed_at
    return (
        state.layout_verified
        and state.coverage == "complete"
        and getattr(state, "contract", None)
        and bool(state.engine_epoch)
        and isinstance(state.store_identity, str)
        and re.fullmatch("[0-9a-f]{64}", state.store_identity)
        and type(stamp) in (int, float)
        and math.isfinite(stamp)
        and 0 < stamp <= now < state.tier_valid_until
    )


def extend_shared_prefixes(discovery, candidates, prompt_tokens, matches, tiers, tier_tokens):
    """Extend each verified local cut from a single independently verified pool chain.

    Candidates are (depth, content key, packed rank slots) in ascending order.
    A source's GPU-only pages cannot bridge holes for another rank. The target's
    own MTP-checked local prefix is the only input to the native alignment rule.
    """
    sources = [None] * len(matches)
    states = discovery.ranks
    now = time.monotonic()
    fresh = {rank for rank in range(len(states)) if discovery.fresh(rank)}
    verified = {rank for rank in fresh if verified_observation(states[rank], now)}
    # All destinations with the same local cut can reuse a complete proof.
    resolved, rejected = {}, {}
    for target, state in enumerate(states):
        if target not in fresh:
            matches[target] = tiers[target] = 0
            continue
        local = matches[target]
        if tier_tokens is not None:
            tier_tokens[target] = (local, 0, 0)
        contract = getattr(state, "contract", {})
        alignment = contract.get("store_hbm_prefix_alignment", 1)
        aligned = local - local % alignment
        peers = [target]
        if target in verified:
            peers.extend(
                rank
                for rank in verified
                if rank != target
                and states[rank].store_identity == state.store_identity
                and states[rank].contract == contract
            )
            # A promotion/eviction may arrive at different times on different
            # engines. Prefer the latest scan, retaining local evidence on ties.
            peers.sort(key=lambda rank: states[rank].tier_observed_at, reverse=True)
        for cut, key, packed in reversed(candidates):
            usable = cut
            if cut == prompt_tokens:
                if contract.get("store_use_eagle") is not False:
                    continue
                usable -= 1
            if usable <= local:
                break
            for source in peers:
                if not (packed >> (2 * source)) & 3:
                    continue
                cache_key = (source, key, aligned)
                if cache_key not in resolved:
                    counts = discovery.tier_tokens(
                        source, key, aligned, from_external=True, usable_tokens=usable
                    )
                    if (
                        counts
                        and source in verified
                        and discovery.store_withdrawals.blocked(
                            source, states[source], key, aligned, discovery.cfg.group_modes, rejected
                        )
                    ):
                        discovery.counters["shared_store_withdrawal_fences"] += 1
                        counts = None
                    resolved[cache_key] = counts
                counts = resolved[cache_key]
                if counts is None:
                    continue
                if counts[0] != aligned or sum(counts) != usable or not (counts[1] or counts[2]):
                    raise ValueError("shared pool evidence differs from verified target prefix")
                matches[target] = usable
                tiers[target] = SSD if counts[2] else DRAM
                if tier_tokens is not None:
                    tier_tokens[target] = counts
                sources[target] = source
                if source != target:
                    discovery.counters["shared_store_peer_matches"] += 1
                break
            if sources[target] is not None:
                break
    return sources
