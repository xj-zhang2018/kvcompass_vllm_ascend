"""Adaptive confidence for verified DP-local HBM and shared AscendStore suffixes."""

import re
import time

from .shared_store import verified_observation


def verified_local_views(discovery):
    """Verify all private engine directories without manufacturing a shared pool."""
    return getattr(discovery, "native_hbm", False) and all(
        discovery.fresh(rank)
        and state.engine_epoch
        and state.store_identity is None
        and getattr(state, "contract", None) == discovery.cfg.engine_contract
        for rank, state in enumerate(discovery.ranks)
    )


def routing_verified(confidence):
    """Admission can use either homogeneous local views or verified shared-pool evidence."""
    return confidence["pool_verified"] or confidence.get("local_views_verified", False)


class StoreConfidence:
    """A replica only owns its HBM estimate. The common pool owns DRAM and SSD.

    External completion stats report a single suffix length. They cannot resolve
    individual pages of a mixed DRAM/SSD suffix or identify its physical source.
    Never interpret extra external tokens as a successful local prediction.
    """

    def __init__(self, cfg, hbm=None):
        self.alpha = cfg.belief_alpha
        self.hbm = hbm if hbm is not None else [1.0] * cfg.workers
        self.samples_hbm = [0] * cfg.workers
        self.external = [1.0, 1.0]
        self.samples_external = [0, 0]
        self.generations = None
        self.generation = 0
        self.pool_verified = False
        self.local_views_verified = None

    def sync(self, generations, *, verified=True):
        """Fence late completions on engine restart, directory reset or pool change."""
        current = tuple(generations)
        if current != self.generations:
            for r, identity in enumerate(current):
                if self.generations is not None and identity != self.generations[r]:
                    self.hbm[r] = 1.0
                    self.samples_hbm[r] = 0
            self.external = [1.0, 1.0]
            self.samples_external = [0, 0]
            self.generation += 1
            self.generations = current
        pool = current[0][2]
        self.pool_verified = (
            verified
            and isinstance(pool, str)
            and re.fullmatch("[0-9a-f]{64}", pool) is not None
            and all(epoch and identity == pool for epoch, _, identity in current)
        )

    def sync_discovery(self, discovery):
        now = time.monotonic()
        states = discovery.ranks
        self.sync(
            [(s.engine_epoch, s.recovery_generation, s.store_identity) for s in states],
            verified=all(
                discovery.fresh(r) and verified_observation(s, now) and s.contract == states[0].contract
                for r, s in enumerate(states)
            ),
        )
        if getattr(discovery, "native_hbm", False):
            self.local_views_verified = verified_local_views(discovery)

    def status(self):
        # A numeric generation can be journalled without exposing pool identifiers.
        return dict(
            generation=self.generation,
            pool_verified=self.pool_verified,
            **(
                {"local_views_verified": self.local_views_verified}
                if self.local_views_verified is not None
                else {}
            ),
            hbm=self.hbm[:],
            dram=self.external[0],
            ssd=self.external[1],
            samples_hbm=self.samples_hbm[:],
            samples_dram=self.samples_external[0],
            samples_ssd=self.samples_external[1],
        )

    def weights(self, rank, tier_tokens):
        """The combined confidence prices residual compute, each suffix prices its own I/O."""
        local, dram, ssd = tier_tokens
        d, s = self.external if self.pool_verified else (1.0, 1.0)
        count = local + dram + ssd
        effective = (local * self.hbm[rank] + dram * d + ssd * s) / count if count else 1.0
        return effective, d, s

    def observe(self, snapshot, rank, tier_tokens, record):
        """Use only complete, non-replayed receipts from the same dispatch generation."""
        if (
            not snapshot
            or not record
            or self.generations is None
            or snapshot.get("generation") != self.generation
            or not self.generations[rank][0]
            or record.get("first_token_seen", True) is not True
            or record.get("preempted")
            or record.get("abort_requested")
            or record.get("engine_error")
            or record.get("dispatch_rank", rank) != rank
            or record.get("engine_index", rank) != rank
        ):
            return
        local = record.get("actual_local_cached_tokens")
        external = record.get("actual_external_cached_tokens")
        total = record.get("actual_cached_tokens")
        prompt = record.get("prompt_tokens")
        if (
            any(type(n) is not int or n < 0 for n in (local, external, total, prompt))
            or local + external != total
            or total > prompt
            or sum(tier_tokens) > prompt
        ):
            return
        hbm, dram, ssd = tier_tokens
        if hbm:
            self.hbm[rank] = self._update(self.hbm[rank], local, hbm)
            self.samples_hbm[rank] += 1
        # An unexpected local hit can mask a missing pool key. A local miss can
        # extend the observed suffix. Neither is a clean measurement of the pool.
        if local == hbm and bool(dram) != bool(ssd) and snapshot.get("pool_verified") and self.pool_verified:
            medium = int(bool(ssd))
            self.external[medium] = self._update(self.external[medium], external, dram + ssd)
            self.samples_external[medium] += 1

    def _update(self, previous, actual, claimed):
        return (1 - self.alpha) * previous + self.alpha * min(1.0, actual / claimed)
