"""Restore an authoritative engine-epoch snapshot, then consume contiguous revisions to a watermark."""

import asyncio
import logging
import math
import time
from itertools import islice

import msgpack
import zmq
import zmq.asyncio

from .engine_state import (
    ANCESTOR_BATCH,
    MAX_MESSAGE,
    SCHEMA,
    LayoutContractMismatch,
    contract_difference,
    contract_digest,
    validate_contract,
)
from .events import Discovery, Node, hash_id
from .index import NONE, ExactIndex, token_bytes

LOG = logging.getLogger(__name__)


class TierUnavailable(ValueError):
    """The external directory is temporarily unavailable. No updates were applied."""


def failure_kind(exc):
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, zmq.ZMQError):
        return "transport"
    for needle, label in (
        ("tier_evidence_stale", "tier_evidence_stale"),
        ("invalid blocks during KV receive", "connector_invalid_blocks"),
        ("revision_gap", "revision_gap"),
        ("revision is not contiguous", "revision_gap"),
        ("epoch_changed", "epoch_changed"),
        ("engine epoch changed", "epoch_changed"),
        ("snapshot lacks a resident prefix's ancestor descriptors", "snapshot_missing_ancestor"),
        ("snapshot_expired_or_invalid", "snapshot_expired"),
        ("cache state invalidated; restore a new snapshot", "snapshot_invalidation"),
        ("snapshot descriptor cycle", "snapshot_cycle"),
        ("snapshot", "snapshot_error"),
        ("capacity exceeded", "capacity"),
        ("token budget exceeded", "capacity"),
    ):
        if needle in str(exc):
            return label
    return type(exc).__name__


class StateClient:
    def __init__(self, cfg, rank):
        self.cfg, self.rank = cfg, rank
        self.context = zmq.asyncio.Context()
        self.socket = None

    def reset(self):
        if self.socket is not None:
            self.socket.close(linger=0)
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.MAXMSGSIZE, MAX_MESSAGE)
        self.socket.connect(
            f"tcp://{self.cfg.engine_state_host}:{self.cfg.engine_state_base_port + self.rank}"
        )

    async def call(self, body):
        if self.socket is None:
            self.reset()
        try:
            await asyncio.wait_for(
                self.socket.send(msgpack.packb(body, use_bin_type=True)), self.cfg.engine_state_timeout_s
            )
            payload = await asyncio.wait_for(self.socket.recv(), self.cfg.engine_state_timeout_s)
            response = msgpack.unpackb(payload, raw=False)
            if (
                isinstance(response, dict)
                and response.get("schema") == SCHEMA
                and response.get("rank") == self.rank
                and response.get("engine_epoch") == body.get("epoch")
                and response.get("error") == "tier_evidence_stale"
                and body.get("op") == "poll"
            ):
                raise TierUnavailable("tier_evidence_stale")
            if (
                not isinstance(response, dict)
                or response.get("schema") != SCHEMA
                or response.get("rank") != self.rank
                or response.get("error")
                or response.get("coverage") != "complete"
                or not isinstance(response.get("engine_epoch"), str)
                or type(response.get("revision")) is not int
                or response["revision"] < 0
            ):
                raise ValueError(
                    "unusable engine state: "
                    + str(response.get("error") if isinstance(response, dict) else None)
                )
            if body.get("epoch") not in (None, response["engine_epoch"]):
                raise ValueError("engine epoch changed")
            return response
        except TierUnavailable:
            # The REQ/REP exchange completed. The connection is still usable.
            raise
        except BaseException:
            self.reset()
            raise

    def close(self):
        if self.socket is not None:
            self.socket.close(linger=0)
        self.context.destroy(linger=0)


def add_descriptor(discovery, rank, record):
    group, name, parent = record["group"], hash_id(record["hash"]), hash_id(record["parent"])
    tokens, media = record["tokens"], record["media"]
    if group not in discovery.cfg.group_modes or name is None or name == parent:
        raise ValueError("invalid snapshot descriptor")
    allowed = discovery.allowed_media if discovery.cfg.ssd_enabled else {"GPU"}
    if not isinstance(media, list) or set(media) - allowed or not tokens:
        raise ValueError("snapshot contains unsupported state")
    token_bytes(tokens)
    state = discovery.ranks[rank]
    key = (group, name)
    if key in state.nodes or len(state.nodes) >= discovery.cfg.max_nodes_per_rank:
        raise ValueError("snapshot descriptors duplicate or exceed API capacity")
    discovery.attach_descriptor(rank, key, Node(parent, tuple(tokens), set(media)))
    discovery._propagate(rank, [key])


def commit_snapshot(discovery, staging, rank):
    target = staging.ranks[rank]
    # A sparse Store checkpoint can outlive the engine's copy of a
    # nonresident parent. Keep its removal/re-admission history, but it
    # cannot enter evidence or the index before _propagate gets real tokens.
    for (_, name), node in target.nodes.items():
        if name in target.content:
            continue
        if not discovery.recover_ancestors and node.media:
            raise ValueError("snapshot lacks a resident prefix's ancestor descriptors")
        if node.parent is None or node.parent in target.content or node.effective_tier or node.external_tier:
            raise ValueError("inconsistent snapshot ancestor evidence")
    previous = discovery.ranks[rank]
    previous.recovering = True
    for key in previous.published:
        discovery.index.set(key, rank, NONE)
        discovery._remove_depth(previous.key_depths[key])
    for key, tier in target.published.items():
        discovery.index.set(key, rank, tier)
        discovery.depth_holders[target.key_depths[key]] += 1
    target.recovery_generation = previous.recovery_generation
    discovery.store_withdrawals.merge(staging.store_withdrawals)
    discovery.ranks[rank] = target
    discovery.counters["snapshot_restored"] += 1


class EngineStateSubscriber:
    def __init__(self, cfg, discovery, rank, *, on_progress=None, client=None):
        self.cfg, self.discovery, self.rank = cfg, discovery, rank
        self.client = client or StateClient(cfg, rank)
        self.on_progress = on_progress
        self.epoch, self.revision = None, -1
        self.contract = self.layout_sha256 = self.execution = None

    def verify(self, response):
        scope = self.discovery.media_scope
        if any(response.get(k) != scope.get(k) for k in ("store_media_mode", "store_media_config_sha256")):
            raise LayoutContractMismatch(f"rank {self.rank} differs from configured Store media")
        contract = response["contract"]
        if response.get("contract_sha256") != contract_digest(contract):
            raise ValueError("layout contract digest differs")
        expected = self.cfg.engine_contract
        if expected is not None and contract != expected:
            raise LayoutContractMismatch(
                f"rank {self.rank} differs from configured contract: "
                f"{contract_difference(expected, contract)}"
            )
        try:
            validate_contract(contract, self.cfg)
        except ValueError as exc:
            raise LayoutContractMismatch(f"rank {self.rank}: {exc}") from exc
        for peer, state in enumerate(self.discovery.ranks):
            if state.layout_verified and getattr(state, "contract", contract) != contract:
                raise LayoutContractMismatch(
                    f"ranks {peer} and {self.rank} expose different actual layouts: "
                    f"{contract_difference(state.contract, contract)}"
                )
        self.contract, self.epoch = contract, response["engine_epoch"]
        self.layout_sha256 = response["contract_sha256"]
        self.execution = response.get("execution")

    def bind(self, state):
        state.layout_verified = True
        state.engine_epoch = self.epoch
        state.execution = self.execution
        state.contract = self.contract
        state.coverage = "complete"
        state.recovering = True

    def apply_updates(self, discovery, response):
        if self.cfg.ssd_enabled:
            deadline = response.get("tier_valid_until")
            if (
                type(deadline) not in (int, float)
                or not math.isfinite(deadline)
                or deadline <= time.monotonic()
            ):
                raise ValueError("expired or missing MemCache observation deadline")
            state = discovery.ranks[self.rank]
            state.tier_valid_until = deadline
            identity = response.get("store_identity")
            observed = response.get("tier_observed_at")
            state.store_identity = identity if isinstance(identity, str) else None
            state.tier_observed_at = (
                observed if type(observed) in (int, float) and 0 < observed <= time.monotonic() else 0.0
            )
        for sequence, events in response["updates"]:
            if type(sequence) is not int or sequence != self.revision + 1:
                raise ValueError("engine revision is not contiguous")
            for event in events:
                discovery.apply(self.rank, event)
            if not discovery.ranks[self.rank].layout_verified:
                raise ValueError("cache state invalidated; restore a new snapshot")
            self.revision = sequence
        if response["caught_up"] and self.revision != response["revision"]:
            raise ValueError("engine watermark not reached")
        if not response["caught_up"] and not response["updates"]:
            raise ValueError("empty nonterminal engine update page")

    async def restore(self):
        state = self.discovery.ranks[self.rank]
        if not state.recovering or state.layout_verified or state.nodes:
            self.discovery.clear_rank(self.rank, "engine_state_bootstrap")
        hello = await self.client.call({"op": "hello"})
        self.verify(hello)
        snapshot = await self.client.call(dict(op="snapshot", epoch=self.epoch))
        self.revision = snapshot["revision"]
        staging = Discovery(self.cfg, ExactIndex(self.cfg.workers), require_layout=True)
        self.bind(staging.ranks[self.rank])
        offset = 0
        while True:
            page = await self.client.call(
                dict(op="page", epoch=self.epoch, snapshot_id=snapshot["snapshot_id"], offset=offset)
            )
            if page["snapshot_revision"] != self.revision or page["next_offset"] != offset + len(
                page["nodes"]
            ):
                raise ValueError("snapshot pagination changed revision")
            for node in page["nodes"]:
                add_descriptor(staging, self.rank, node)
            offset = page["next_offset"]
            if page["done"]:
                break
            if not page["nodes"]:
                raise ValueError("empty nonterminal snapshot page")
            await asyncio.sleep(0)
        if offset != snapshot["nodes"]:
            raise ValueError("incomplete snapshot")
        while True:
            response = await self.client.call(dict(op="poll", epoch=self.epoch, after=self.revision))
            self.apply_updates(staging, response)
            if response["caught_up"]:
                break
            await asyncio.sleep(0)
        # No awaits while replacing rank slots: CP/DP and metadata become visible together.
        commit_snapshot(self.discovery, staging, self.rank)
        self.discovery.heartbeat(self.rank)
        self.progress(response)

    def progress(self, response):
        if self.on_progress:
            self.on_progress(
                self.rank,
                dict(
                    response.get("progress") or {"available": False, "reason": "no progress sample"},
                    engine_epoch=self.epoch,
                    layout_sha256=self.layout_sha256,
                    registry=response.get("registry"),
                    received_monotonic=time.monotonic(),
                    revision=self.revision,
                ),
            )

    def needs_ancestor_snapshot(self):
        state = self.discovery.ranks[self.rank]
        # The engine may still hold a descriptor reclaimed earlier at the API's local limit.
        return any(
            node.media
            for name in state.unresolved_after_compaction
            for group in self.cfg.group_modes
            if (node := state.nodes.get((group, name))) is not None
        )

    def recover_ancestors(self, requested, records):
        state = self.discovery.ranks[self.rank]
        expected = set(requested).intersection(state.missing_parents)
        if not isinstance(records, list) or len(records) > len(requested) * len(self.cfg.group_modes):
            raise ValueError("invalid ancestor reply")
        seen = set()
        for record in records:
            name = hash_id(record["hash"])
            key = (record["group"], name)
            if (
                name not in requested
                or record["media"] != []
                or type(key[0]) is not int
                or key[0] not in self.cfg.group_modes
                or key in seen
            ):
                raise ValueError("invalid ancestor reply")
            seen.add(key)
            # A parent can be re-admitted or its entire subtree evicted
            # by intervening deltas. Their newer state takes precedence.
            if name not in expected:
                continue
            if len(state.nodes) >= self.cfg.max_nodes_per_rank and state.removals_since_compaction:
                self.discovery._compact(self.rank)
            if name not in state.children:
                continue
            add_descriptor(self.discovery, self.rank, record)
            self.discovery.counters["ancestor_descriptors_recovered"] += 1
        for name in expected:
            state.missing_parents.pop(name, None)
            if name in state.children and not any((g, name) in seen for g in self.cfg.group_modes):
                self.discovery.counters["ancestor_descriptors_absent"] += 1

    async def poll(self):
        # Do one bounded repair immediately when a delta introduces a
        # missing root. A healthy, caught-up view stays usable between calls.
        pending = await self._poll_page()
        if pending and self.discovery.fresh(self.rank):
            return await self._poll_page()
        return pending

    async def _poll_page(self):
        state = self.discovery.ranks[self.rank]
        requested = list(islice(state.missing_parents, ANCESTOR_BATCH))
        query = dict(op="poll", epoch=self.epoch, after=self.revision)
        if requested:
            query["ancestor_hashes"] = requested
        try:
            response = await self.client.call(query)
            if response["engine_epoch"] != self.epoch:
                raise ValueError("engine epoch changed")
            deadline = response.get("tier_valid_until")
            if (
                self.cfg.ssd_enabled
                and type(deadline) in (int, float)
                and math.isfinite(deadline)
                and 0 < deadline <= time.monotonic()
            ):
                raise TierUnavailable("tier_evidence_stale")
        except (TierUnavailable, TimeoutError) as exc:
            state = self.discovery.ranks[self.rank]
            if not (self.cfg.ssd_enabled and state.layout_verified and state.engine_epoch == self.epoch):
                raise
            # Safe only before applying any updates. Stay unavailable until a fresh
            # lease, the same epoch and every intervening revision are verified.
            kind = failure_kind(exc)
            self.discovery.state_failures[self.rank][kind] += 1
            if state.error_kind != kind:
                self.discovery.suspend_rank(self.rank, kind)
                LOG.warning("KVCompass state rank %s: paused (%s)", self.rank, kind)
            state.error, state.error_kind = type(exc).__name__ + ": " + str(exc), kind
            return
        if response["updates"] or requested:
            self.discovery.ranks[self.rank].recovering = True
        self.apply_updates(self.discovery, response)
        if response["caught_up"]:
            if requested:
                self.recover_ancestors(requested, response["ancestors"])
            if self.needs_ancestor_snapshot():
                await self.restore()
            else:
                state = self.discovery.ranks[self.rank]
                if state.error_kind:
                    self.discovery.counters["engine_state_resumed"] += 1
                    state.error = state.error_kind = None
                self.discovery.heartbeat(self.rank)
                self.progress(response)
        return not response["caught_up"] or bool(self.discovery.ranks[self.rank].missing_parents)

    async def run(self):
        try:
            while True:
                try:
                    if self.revision < 0 or not self.discovery.ranks[self.rank].layout_verified:
                        await self.restore()
                        pending = False
                    else:
                        pending = await self.poll()
                    # Drain contiguous pages without an extra poll period per
                    # page. Paused clients still use the regular retry cadence.
                    await asyncio.sleep(0 if pending else self.cfg.engine_state_period_s)
                except LayoutContractMismatch as exc:
                    # restore() has already invalidated this rank. Keep its reason visible and retry
                    # hello at a low rate so an EngineCore restart with a matching layout can recover.
                    state = self.discovery.ranks[self.rank]
                    if state.error != str(exc):
                        LOG.error("KVCompass incompatible engine layout: %s", exc)
                    state.error, state.error_kind = str(exc), "contract_mismatch"
                    self.revision = -1
                    await asyncio.sleep(5)
                except (ValueError, KeyError, TypeError, RuntimeError, TimeoutError, zmq.ZMQError) as exc:
                    state = self.discovery.ranks[self.rank]
                    kind = failure_kind(exc)
                    self.discovery.state_failures[self.rank][kind] += 1
                    # A sticky EngineCore failure must stay closed. Count every
                    # failed attempt, but only invalidate the same directory once.
                    if state.layout_verified or state.error_kind != kind or state.nodes:
                        self.discovery.clear_rank(self.rank, "engine_state_error", error_kind=kind)
                        LOG.warning("KVCompass state rank %s: %s", self.rank, exc)
                    state = self.discovery.ranks[self.rank]
                    state.error, state.error_kind = type(exc).__name__ + ": " + str(exc), kind
                    self.revision = -1
                    await asyncio.sleep(0.5)
        finally:
            self.client.close()
