"""Adapt real block events to complete, group-aware prefix evidence.

No request completion is treated as a cache admission. Removed attention ancestors
invalidate descendants; a Mamba checkpoint needs only its endpoint state, plus
the independently validated full-attention groups at that exact prefix length.
"""

import asyncio
import logging
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

import msgpack
import zmq
import zmq.asyncio
from zmq.utils.monitor import recv_monitor_message

from .index import DRAM, HBM, NONE, SSD, digest_key, new_digest, token_bytes
from .shared_store import StoreWithdrawals
from .store_media import LOCAL, allowed_media, media_scope

LOG = logging.getLogger(__name__)
END_SEQ = b"\xff" * 8


def hash_id(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        return "b:" + value.hex()
    if type(value) is int:
        return "i:" + str(value)
    raise ValueError("unsupported external block hash")


@dataclass
class Node:
    parent: str | None
    tokens: tuple[int, ...]
    media: set[str] = field(default_factory=set)
    effective_tier: int = NONE
    external_tier: int = NONE  # Slowest medium on the verified external suffix.
    required_hbm_prefix: int = 0  # Aligned local prefix needed before this suffix can load.
    external_run_parent: str | None = None  # Node just before the last run on the same external tier.


class RankEvidence:
    def __init__(self):
        self.nodes: dict[tuple[int, str], Node] = {}
        # SHA state and depth identify content, even after its tensor was evicted.
        self.content: dict[str, tuple[Any, int]] = {}
        self.children: dict[str, set[tuple[int, str]]] = defaultdict(set)
        self.evidence: dict[tuple[int, int], dict[str, int]] = defaultdict(dict)
        self.published: dict[int, int] = {}
        self.key_depths: dict[int, int] = {}
        self.tier_valid_until = 0.0
        self.tier_observed_at = 0.0
        self.store_identity = None
        self.last_sync = 0.0
        self.reset_at = time.monotonic()
        self.unknown_groups: set[int] = set()
        self.recovering = False
        self.recovery_generation = 0
        self.layout_verified = False
        self.engine_epoch = self.execution = None
        self.coverage = "legacy-event-suffix"
        self.error = None
        self.error_kind = None
        self.removals_since_compaction = 0
        self.compacted = False
        self.unresolved_after_compaction: set[str] = set()
        # Only absent descriptor roots get a one-shot lookup. Children remain
        # in the normal graph (including removals), without a digest or tier.
        self.missing_parents: dict[str, None] = {}

    @property
    def quarantined_nodes(self):
        return sum(1 for (_, name), node in self.nodes.items() if node.media and name not in self.content)


class Discovery:
    def __init__(self, cfg, index, *, on_invalidate=None, require_layout=False):
        self.cfg = cfg
        self.index = index
        self.ranks = [RankEvidence() for _ in range(cfg.workers)]
        self.counters = Counter()
        self.observed_groups: dict[int, dict] = {}
        self.depth_holders: Counter[int] = Counter()
        self.on_invalidate = on_invalidate
        self.require_layout = require_layout
        self.native_hbm = require_layout and (cfg.engine_contract or {}).get("native_hbm", False)
        self.media_scope = media_scope() if require_layout and (cfg.ssd_enabled or self.native_hbm) else {}
        if (self.media_scope.get("store_media_mode") == LOCAL) != self.native_hbm:
            raise ValueError("local HBM configuration receipt differs from the engine contract")
        self.recover_ancestors = require_layout and (cfg.ssd_enabled or self.native_hbm)
        self.allowed_media = allowed_media(self.media_scope)
        self.invalidations = [Counter() for _ in range(cfg.workers)]
        self.last_invalidations = [None] * cfg.workers
        self.state_failures = [Counter() for _ in range(cfg.workers)]
        self.event_hash_observations = [defaultdict(Counter) for _ in range(cfg.workers)]
        self.store_withdrawals = StoreWithdrawals(cfg.max_nodes_per_rank)

    def clear_rank(self, rank: int, reason: str = "clear", *, error_kind=None) -> None:
        state = self.ranks[rank]
        detail = {
            "rank": rank,
            "reason": reason,
            "time": time.time(),
            "forgotten_prefixes": len(state.published),
            "forgotten_nodes": len(state.nodes),
            "last_sync_age_s": max(0, time.monotonic() - state.last_sync) if state.last_sync else None,
        }
        if error_kind:
            detail["error_kind"] = error_kind
        for key in state.published:
            self.index.set(key, rank, NONE)
            self._remove_depth(state.key_depths[key])
        self.ranks[rank] = RankEvidence()
        self.ranks[rank].recovery_generation = state.recovery_generation + 1
        self.ranks[rank].recovering = True
        self.counters[reason] += 1
        self.invalidations[rank][reason] += 1
        self.last_invalidations[rank] = detail
        if self.on_invalidate is not None:
            self.on_invalidate(detail)

    def suspend_rank(self, rank, error_kind):
        """Fence all lookups without throwing away a resumable revision cursor."""
        state = self.ranks[rank]
        state.recovering = True
        state.tier_valid_until = 0.0
        detail = dict(
            rank=rank,
            reason="engine_state_suspended",
            error_kind=error_kind,
            time=time.time(),
            forgotten_nodes=0,
            forgotten_prefixes=0,
            last_sync_age_s=max(0, time.monotonic() - state.last_sync) if state.last_sync else None,
        )
        self.counters["engine_state_suspended"] += 1
        self.invalidations[rank]["engine_state_suspended"] += 1
        self.last_invalidations[rank] = detail
        if self.on_invalidate is not None:
            self.on_invalidate(detail)

    def heartbeat(self, rank: int) -> None:
        self.ranks[rank].last_sync = time.monotonic()
        self.ranks[rank].recovering = False
        if self.store_withdrawals.removed:
            self.store_withdrawals.discard_before(min(r.tier_observed_at for r in self.ranks))

    def _remove_depth(self, depth: int) -> None:
        self.depth_holders[depth] -= 1
        if self.depth_holders[depth] <= 0:
            del self.depth_holders[depth]

    def query_cuts(self, prompt_len: int) -> list[int]:
        cuts = self.cfg.cuts if self.cfg.cut_mode == "fixed" else self.depth_holders
        return sorted(c for c in cuts if c < prompt_len)

    def fresh(self, rank: int) -> bool:
        return self.freshness_issue(rank) is None

    def freshness_issue(self, rank: int) -> str | None:
        """Same fence for admission and attribution. Never infer a cause from error timing."""
        state = self.ranks[rank]
        if state.recovering:
            if state.error_kind:
                return "suspended" if state.layout_verified else "invalidated"
            return "catch_up" if state.layout_verified else "bootstrap"
        if state.unknown_groups:
            return "unknown_groups"
        if self.require_layout and not (state.layout_verified and state.coverage == "complete"):
            return "layout"
        now = time.monotonic()
        if self.cfg.ssd_enabled and self.require_layout and not now < state.tier_valid_until:
            return "tier_lease"
        if not now - state.last_sync <= self.cfg.event_ttl_s:
            return "event_ttl"
        return None

    def expire(self) -> None:
        now = time.monotonic()
        for rank, state in enumerate(self.ranks):
            # Ordered events/replay END verify that the stream has no unobserved
            # removals. Age alone is not evidence of tensor eviction. Reclaim an
            # inactive view, while capacity, disconnect and gap invalidations
            # continue to bound memory and fail closed independently.
            # A rejected contract already has no usable state. Retain the mismatch for operators
            # until the subscriber verifies a matching EngineCore.
            if (
                state.error_kind != "contract_mismatch"
                and now - max(state.reset_at, state.last_sync) > self.cfg.metadata_ttl_s
            ):
                self.clear_rank(rank, "metadata_ttl_clear")

    def attach_descriptor(self, rank, ident, node):
        """Insert a new edge. A late parent can join a branch, never close a cycle."""
        state = self.ranks[rank]
        name, parent = ident[1], node.parent
        if self.recover_ancestors and parent is not None:
            if name in state.children and not any(
                (group, name) in state.children.get(parent, ()) for group in self.cfg.group_modes
            ):
                # Only the newly inserted edge can introduce a cycle. Check
                # across groups, as they may describe different intervals.
                pending, seen = [parent], set()
                while pending:
                    cursor = pending.pop()
                    if cursor == name:
                        raise ValueError("snapshot descriptor cycle")
                    if cursor in seen:
                        continue
                    seen.add(cursor)
                    for group in self.cfg.group_modes:
                        ancestor = state.nodes.get((group, cursor))
                        if ancestor is not None and ancestor.parent is not None:
                            pending.append(ancestor.parent)
            if (
                state.compacted
                and parent not in state.children
                and not any((group, parent) in state.nodes for group in self.cfg.group_modes)
            ):
                state.missing_parents[parent] = None
        state.missing_parents.pop(name, None)
        state.nodes[ident] = node
        if parent is not None:
            state.children[parent].add(ident)

    def apply(self, rank: int, event: dict) -> None:
        if not 0 <= rank < self.cfg.workers:
            raise ValueError("DP rank outside configured pool")
        kind = event.get("type")
        self.counters[str(kind)] += 1
        if kind == "AllBlocksCleared":
            self.clear_rank(rank)
            return
        if kind not in ("BlockStored", "BlockRemoved"):
            raise ValueError(f"unsupported event {kind!r}")
        # The publisher can merge connector events into this batch. Their group metadata
        # need not follow the local HBM schema.
        medium = event.get("medium")
        if self.media_scope and medium in ("CPU", "SSD") and medium not in self.allowed_media:
            raise ValueError("engine event outside configured Store media")
        if (
            medium not in ("GPU", "CPU", "SSD")
            or (medium == "SSD" and not self.cfg.ssd_enabled)
            or event.get("locality") == "REMOTE"
            or event.get("ownership")
            or (medium == "CPU" and not self.cfg.cpu_enabled)
        ):
            self.counters["unsupported_medium"] += 1
            return
        group = event.get("group_idx")
        if type(group) is not int:
            raise ValueError("event lacks group_idx; do not merge hybrid cache groups")
        if kind == "BlockStored":
            self.observed_groups[group] = {
                "kind": event.get("kv_cache_spec_kind"),
                "block_size": event.get("block_size"),
                "medium": medium,
                "locality": event.get("locality"),
            }
        state = self.ranks[rank]
        if group not in self.cfg.group_modes:
            state.unknown_groups.add(group)
            self.counters["unknown_group"] += 1
            return
        if kind == "BlockRemoved":
            self.event_hash_observations[rank][group]["removed_hashes"] += len(event["block_hashes"])
            for raw_hash in event["block_hashes"]:
                ident = (group, hash_id(raw_hash))
                node = state.nodes.get(ident)
                if node is not None and medium in node.media:
                    node.media.remove(medium)
                    if medium in ("CPU", "SSD") and state.store_identity:
                        self.store_withdrawals.record(rank, state, ident)
                    self._propagate(rank, [ident])
                    if not node.media:
                        state.removals_since_compaction += 1
            if self.require_layout and state.removals_since_compaction >= max(256, len(state.nodes) // 4):
                self._compact(rank)
            return
        # This implementation intentionally indexes only unsalted, plain text base-model KV.
        if (
            event.get("lora_id") not in (None, 0)
            or event.get("lora_name")
            or any(event.get("extra_keys") or [])
        ):
            self.counters["non_text_namespace"] += 1
            return
        hashes = event["block_hashes"]
        tokens = event["token_ids"]
        size = event["block_size"]
        if type(size) is not int or size <= 0 or len(tokens) != len(hashes) * size:
            raise ValueError("BlockStored token count does not match its blocks")
        token_bytes(tokens)  # Validate before mutating any evidence.
        self.event_hash_observations[rank][group]["stored_hashes"] += len(hashes)
        parent = hash_id(event.get("parent_block_hash"))
        for i, raw_hash in enumerate(hashes):
            name = hash_id(raw_hash)
            if name is None or name == parent:
                raise ValueError("invalid/cyclic block hash")
            ident = (group, name)
            chunk = tuple(tokens[i * size : (i + 1) * size])
            node = state.nodes.get(ident)
            if node is None:
                node = Node(parent, chunk)
                self.attach_descriptor(rank, ident, node)
            elif node.parent != parent or node.tokens != chunk:
                # Cache groups can describe the same endpoint with different intervals.
                # Within one group an ambiguous description cannot be trusted.
                raise ValueError("conflicting block descriptor; recapture runtime event schema")
            node.media.add(medium)
            self._propagate(rank, [ident])
            if (
                self.require_layout
                and not self.recover_ancestors
                and state.compacted
                and name not in state.content
            ):
                state.unresolved_after_compaction.add(name)
            parent = name
            if len(state.nodes) > self.cfg.max_nodes_per_rank:
                if state.removals_since_compaction:
                    self._compact(rank)
                if len(state.nodes) > self.cfg.max_nodes_per_rank:
                    self.clear_rank(rank, "metadata_capacity_clear")
                    return

    def _compact(self, rank: int) -> None:
        state = self.ranks[rank]
        # Hashes can be shared across groups, with different parent intervals.
        needed = {name for (_, name), node in state.nodes.items() if node.media}
        pending = list(needed)
        while pending:
            name = pending.pop()
            for group in self.cfg.group_modes:
                node = state.nodes.get((group, name))
                if node is not None and node.parent is not None and node.parent not in needed:
                    needed.add(node.parent)
                    pending.append(node.parent)

        obsolete = [ident for ident in state.nodes if ident[1] not in needed]
        for ident in obsolete:
            node = state.nodes.pop(ident)
            state.content.pop(ident[1], None)
            if node.parent is not None:
                children = state.children[node.parent]
                children.remove(ident)
                if not children:
                    del state.children[node.parent]
                    state.missing_parents.pop(node.parent, None)
        state.unresolved_after_compaction.intersection_update(needed)
        state.removals_since_compaction = 0
        if obsolete:
            state.compacted = True
            self.counters["metadata_descriptors_reclaimed"] += len(obsolete)

    def _propagate(self, rank: int, initial) -> None:
        state = self.ranks[rank]
        pending = deque(initial)
        visited = set()
        while pending:
            ident = pending.popleft()
            if ident in visited:
                continue
            group, name = ident
            node = state.nodes[ident]
            content_added = False
            if name not in state.content:
                if node.parent is None:
                    digest, depth = new_digest(self.cfg.namespace), 0
                elif node.parent in state.content:
                    parent_digest, depth = state.content[node.parent]
                    digest = parent_digest.copy()
                else:
                    continue  # Missing root/parent: never invent the preceding tokens.
                digest.update(token_bytes(node.tokens))
                state.content[name] = (digest, depth + len(node.tokens))
                state.unresolved_after_compaction.discard(name)
                content_added = True
            visited.add(ident)
            digest, depth = state.content[name]
            external = DRAM if "CPU" in node.media else SSD if "SSD" in node.media else NONE
            tier = HBM if "GPU" in node.media else external
            run_parent = node.parent
            required_hbm = 0
            if tier and self.cfg.group_modes[group] == "full" and node.parent is not None:
                ancestor = state.nodes.get((group, node.parent))
                if self.cfg.ssd_enabled:
                    if external and ancestor and ancestor.external_tier:
                        required_hbm = ancestor.required_hbm_prefix
                        if ("CPU" in node.media) == ("CPU" in ancestor.media):
                            run_parent = ancestor.external_run_parent
                        external = max(external, ancestor.external_tier)
                    elif (
                        external
                        and ancestor
                        and ancestor.effective_tier == HBM
                        and ("store_hbm_prefix_alignment" in getattr(state, "contract", {}))
                    ):
                        # 0.30 treats hash units inside the confirmed local hit as present
                        # in its external lookup. Check the common aligned hit per request.
                        required_hbm = depth - len(node.tokens)
                    else:
                        external = NONE
                    if not ancestor or ancestor.effective_tier != HBM or tier != HBM:
                        tier = external
                elif ancestor is None or not ancestor.effective_tier:
                    tier = NONE
                else:
                    tier = max(tier, ancestor.effective_tier)
            changed = node.effective_tier != tier or (
                self.cfg.ssd_enabled
                and (
                    node.external_tier != external
                    or node.external_run_parent != run_parent
                    or node.required_hbm_prefix != required_hbm
                )
            )
            if changed:
                node.effective_tier = tier
                node.external_tier = external
                node.external_run_parent = run_parent
                node.required_hbm_prefix = required_hbm
                published_cut = self.cfg.cut_mode == "observed" or depth in self.cfg.cuts
                # Fixed-cut tables still need evidence for the one block just
                # beyond a published MTP endpoint, independently of checkpoints.
                lookahead_cut = (
                    not published_cut
                    and (self.cfg.ssd_enabled or self.native_hbm)
                    and group in getattr(state, "contract", {}).get("eagle_full_group_ids", ())
                    and (
                        depth - len(node.tokens) in self.cfg.cuts
                        or depth - state.contract.get("geometry", {}).get("hit_alignment_tokens", 0)
                        in self.cfg.cuts
                    )
                )
                if published_cut or lookahead_cut:
                    key = digest_key(digest)
                    if tier:
                        if published_cut:
                            state.key_depths[key] = depth
                        state.evidence[(group, key)][name] = tier
                    else:
                        evidence = state.evidence[(group, key)]
                        evidence.pop(name, None)
                        if not evidence:
                            del state.evidence[(group, key)]
                    if published_cut:
                        self._publish(rank, key)
            if changed or content_added:
                # Another cache group can already hold the same endpoint.
                # Resolve these before descendants: a checkpoint can supply
                # the digest while its full group's tier is still pending.
                pending.extendleft(
                    (g, name) for g in self.cfg.group_modes if (g, name) in state.nodes and (g, name) != ident
                )
                pending.extend(state.children.get(name, ()))

    def _publish(self, rank: int, key: int) -> None:
        state = self.ranks[rank]
        previous = state.published.get(key, NONE)
        tiers = []
        for group in self.cfg.group_modes:
            values = state.evidence.get((group, key), {})
            if not values:
                tier = NONE
                break
            tiers.append(min(values.values()))
        else:
            tier = max(tiers) if tiers else NONE
            if tier > HBM and self.cfg.ssd_enabled:
                # Keep a conditional candidate in the index. The request's verified
                # common HBM cut decides whether its suffix is actually reachable.
                tier = self.external_tier(rank, key, state.key_depths[key])
        if self.require_layout and not state.layout_verified:
            tier = NONE
        if tier:
            state.published[key] = tier
            if not previous:
                self.depth_holders[state.key_depths[key]] += 1
        else:
            state.published.pop(key, None)
            if previous:
                self._remove_depth(state.key_depths[key])
            if not any((group, key) in state.evidence for group in self.cfg.group_modes):
                state.key_depths.pop(key, None)
        if tier != previous:
            self.index.set(key, rank, tier)

    def external_tier(self, rank: int, key: int, local_prefix_tokens: int = 0) -> int:
        state = self.ranks[rank]
        alignment = getattr(state, "contract", {}).get("store_hbm_prefix_alignment", 1)
        local_prefix_tokens -= local_prefix_tokens % alignment
        if self.require_layout:
            granularity = getattr(state, "contract", {}).get("cache_transfer_granularity")
            if type(granularity) is not int or granularity <= 0 or state.key_depths[key] % granularity:
                return NONE
        tier = NONE
        for group in self.cfg.group_modes:
            nodes = (state.nodes[(group, n)] for n in state.evidence.get((group, key), {}))
            usable = (n for n in nodes if n.external_tier and n.required_hbm_prefix <= local_prefix_tokens)
            best = min((n.external_tier for n in usable), default=NONE)
            if not best:
                return NONE
            tier = max(tier, best)
        return tier

    def tier_tokens(
        self,
        rank: int,
        key: int,
        local_prefix_tokens: int = 0,
        *,
        from_external: bool = False,
        usable_tokens: int | None = None,
    ) -> tuple[int, int, int] | None:
        """Token equivalents (HBM, DRAM, SSD) for a verified directory hit.

        local_prefix_tokens is the longest verified HBM cut on the same request.
        AscendStore loads the external suffix even when isolated HBM blocks
        survive past that local cut. For hybrid groups charge a token once at
        the slowest required tier. An aligned state contributes its endpoint
        block only. Coefficients must be calibrated for this model and layout.
        """
        state = self.ranks[rank]
        tier = state.published.get(key, NONE)
        if tier and (from_external or tier != HBM) and self.cfg.ssd_enabled:
            tier = self.external_tier(rank, key, local_prefix_tokens)
        if tier == NONE:
            return None
        source_depth = state.key_depths[key]
        depth = source_depth if usable_tokens is None else usable_tokens
        if not 0 < depth <= source_depth:
            return None
        if tier == HBM:
            return depth, 0, 0
        if not self.cfg.ssd_enabled:
            # Legacy CPU event stream used a worst-tier price for the whole prefix.
            return 0, depth, 0
        # Native 0.30 drops the sub-block local tail when an external hit extends it.
        alignment = getattr(state, "contract", {}).get("store_hbm_prefix_alignment", 1)
        local_prefix_tokens -= local_prefix_tokens % alignment
        if not 0 <= local_prefix_tokens < depth:
            return None
        external_tokens = depth - local_prefix_tokens
        if tier == DRAM:
            return local_prefix_tokens, external_tokens, 0
        group_sizes = {
            g["group_idx"]: g["block_size"] for g in getattr(state, "contract", {}).get("groups", ())
        }
        ssd_spans = []
        for group, mode in self.cfg.group_modes.items():
            names = state.evidence[(group, key)]
            # Distinct block identifiers can cover the same token prefix. Pick
            # one complete chain; never splice unrelated aliases.
            candidates = (
                (state.nodes[(group, name)].external_tier, name)
                for name in names
                if state.nodes[(group, name)].external_tier
                and state.nodes[(group, name)].required_hbm_prefix <= local_prefix_tokens
            )
            best_tier, name = min(candidates)
            if best_tier != SSD:
                continue
            end = source_depth
            while end > local_prefix_tokens:
                node = state.nodes[(group, name)]
                if node.external_tier != SSD:
                    break  # All remaining external ancestors fit in DRAM.
                parent = node.external_run_parent
                if mode == "checkpoint":
                    # The canonical checkpoint event describes a hash unit. The
                    # stored page can span more tokens than its wire descriptor.
                    start = end - group_sizes.get(group, len(node.tokens))
                else:
                    start = state.content[parent][1] if parent is not None else 0
                start = max(start, local_prefix_tokens)
                if "CPU" not in node.media and start < depth:
                    ssd_spans.append((start, min(depth, end)))
                if mode == "checkpoint" or parent is None:
                    break
                name, end = parent, start
        # Group block boundaries can differ. Merge overlapping SSD intervals
        # so token-equivalent reload work is independent of group count.
        ssd_tokens = 0
        previous_end = local_prefix_tokens
        for start, end in sorted(ssd_spans):
            ssd_tokens += max(0, end - max(start, previous_end))
            previous_end = max(previous_end, end)
        return local_prefix_tokens, external_tokens - ssd_tokens, ssd_tokens

    def explain_rank(self, rank: int) -> dict:
        """Evidence diagnostics without exposing hashes or token IDs."""
        state = self.ranks[rank]
        groups = {
            g: {
                "resident_nodes": 0,
                "effective_nodes": 0,
                "unresolved_nodes": 0,
                "invalid_chain_nodes": 0,
                "depths": set(),
            }
            for g in self.cfg.group_modes
        }
        if self.cfg.ssd_enabled:
            for detail in groups.values():
                detail["block_tier_claims"] = {"HBM": 0, "DRAM": 0, "SSD": 0}
        keys = {g: {} for g in groups}
        for (group, name), node in state.nodes.items():
            detail = groups[group]
            detail["resident_nodes"] += bool(node.media)
            if self.cfg.ssd_enabled:
                copies = detail["block_tier_claims"]
                copies["HBM"] += "GPU" in node.media
                copies["DRAM"] += "CPU" in node.media
                copies["SSD"] += "SSD" in node.media
            if name not in state.content:
                detail["unresolved_nodes"] += 1
                continue
            digest, depth = state.content[name]
            if node.effective_tier:
                detail["effective_nodes"] += 1
                detail["depths"].add(depth)
                keys[group][digest_key(digest)] = depth
            elif node.media:
                detail["invalid_chain_nodes"] += 1
        common = set.intersection(*(set(k) for k in keys.values())) if keys else set()
        common_depths = sorted({next(iter(keys.values()))[key] for key in common})
        return {
            "groups": {g: {**value, "depths": sorted(value["depths"])} for g, value in groups.items()},
            "common_prefixes": len(common),
            "common_endpoint_depths": common_depths,
            "common_depths_outside_configured_cuts": [d for d in common_depths if d not in self.cfg.cuts],
            "published_depths": sorted({state.key_depths[k] for k in state.published}),
        }

    def snapshot(self) -> dict:
        now = time.monotonic()
        return {
            "metadata_expiration": "verified_stream_inactivity",
            "metadata_ttl_s": self.cfg.metadata_ttl_s,
            "cut_mode": self.cfg.cut_mode,
            "configured_cuts": self.cfg.cuts,
            "indexed_depths": sorted(self.depth_holders),
            "counters": dict(self.counters),
            "event_hash_observations": [
                {str(group): dict(counts) for group, counts in groups.items()}
                for groups in self.event_hash_observations
            ],
            "event_count_scope": "Observed hashes are not unique physical allocations or an eviction rate. "
            "stored events may batch hashes or re-advertise an existing prefix.",
            "observed_groups": self.observed_groups,
            "ranks": [
                {
                    "rank": r,
                    "fresh": self.fresh(r),
                    "nodes": len(s.nodes),
                    "prefixes": len(s.published),
                    "quarantined_nodes": s.quarantined_nodes,
                    "pending_ancestor_lookups": len(s.missing_parents),
                    "tier_lease_valid": now < s.tier_valid_until if self.cfg.ssd_enabled else None,
                    "unknown_groups": sorted(s.unknown_groups),
                    "last_sync_age_s": max(0, now - s.last_sync) if s.last_sync else None,
                    "metadata_lease_age_s": max(0, now - max(s.reset_at, s.last_sync)),
                    "time_since_reset_s": max(0, now - s.reset_at),
                    "invalidations": dict(self.invalidations[r]),
                    "state_failures": dict(self.state_failures[r]),
                    "last_invalidation": self.last_invalidations[r],
                    "recovering": s.recovering,
                    "recovery_generation": s.recovery_generation,
                    "layout_verified": s.layout_verified,
                    "engine_epoch": s.engine_epoch,
                    "execution": s.execution,
                    "coverage": s.coverage,
                    "state_error": s.error,
                    "state_error_kind": s.error_kind,
                    **self.explain_rank(r),
                }
                for r, s in enumerate(self.ranks)
            ],
        }


# vLLM v0.23.0 tags positional structs in the first slot, before the declared fields.
V023_EVENT_FIELDS = {
    "BlockStored": (
        7,
        (
            "block_hashes",
            "parent_block_hash",
            "token_ids",
            "block_size",
            "lora_id",
            "medium",
            "lora_name",
            "extra_keys",
            "group_idx",
            "kv_cache_spec_kind",
            "kv_cache_spec_sliding_window",
        ),
    ),
    "BlockRemoved": (2, ("block_hashes", "medium", "group_idx")),
    "AllBlocksCleared": (0, ()),
}


def decode_event(event) -> dict:
    if isinstance(event, dict):
        return event
    if not isinstance(event, list) or not event or not isinstance(event[0], str):
        raise ValueError("expected a tagged cache event")
    tag, *values = event
    if tag not in V023_EVENT_FIELDS:
        raise ValueError(f"unsupported positional cache event {tag!r}")
    required, fields = V023_EVENT_FIELDS[tag]
    if not required <= len(values) <= len(fields):
        raise ValueError(f"invalid v0.23 cache event length for {tag}")
    return {"type": tag, **dict(zip(fields, values))}


def decode_batch(payload: bytes, expected_rank: int) -> list[dict]:
    batch = msgpack.unpackb(payload, raw=False, strict_map_key=False)
    if not isinstance(batch, list) or len(batch) < 2:
        raise ValueError("expected msgspec array-like KVEventBatch")
    rank = batch[2] if len(batch) > 2 else None
    if type(rank) is not int or rank != expected_rank:
        raise ValueError(f"event rank {rank!r} differs from endpoint rank {expected_rank}")
    if not isinstance(batch[1], list):
        raise ValueError("expected a list of tagged cache events")
    return [decode_event(event) for event in batch[1]]


class EventSubscriber:
    """One ordered stream per DP rank. Replay also supplies an idle heartbeat."""

    def __init__(self, cfg, discovery: Discovery, rank: int):
        self.cfg, self.discovery, self.rank = cfg, discovery, rank
        self.sequence = -1
        self.last_timestamp = 0.0
        self.context = zmq.asyncio.Context()
        self.sub = self.context.socket(zmq.SUB)
        self.sub.setsockopt(zmq.LINGER, 0)
        self.sub.setsockopt(zmq.SUBSCRIBE, cfg.topic.encode())
        self.monitor = self.sub.get_monitor_socket(events=zmq.EVENT_CONNECTED | zmq.EVENT_DISCONNECTED)
        self.sub.connect(f"tcp://{cfg.event_host}:{cfg.event_base_port + rank}")

    def _accept(self, sequence: int, payload: bytes, *, verified=True) -> None:
        if sequence <= self.sequence:
            return
        events = decode_batch(payload, self.rank)
        for event in events:
            self.discovery.apply(self.rank, event)
        self.sequence = sequence
        self.last_timestamp = float(msgpack.unpackb(payload, raw=False)[0])
        if verified:
            self.discovery.heartbeat(self.rank)

    async def replay(self) -> None:
        if self.sequence < 0 or not self.discovery.ranks[self.rank].last_sync:
            self.discovery.ranks[self.rank].recovering = True
        socket = self.context.socket(zmq.DEALER)
        socket.setsockopt(zmq.LINGER, 0)
        socket.connect(f"tcp://{self.cfg.event_host}:{self.cfg.replay_base_port + self.rank}")
        try:
            await socket.send_multipart([b"", (self.sequence + 1).to_bytes(8, "big")])
            while True:
                frames = await asyncio.wait_for(socket.recv_multipart(), timeout=1.5)
                if len(frames) not in (3, 4) or frames[0] != b"":
                    raise ValueError("invalid replay envelope")
                # v0.23 has no replay topic. A per-rank endpoint and the batch rank
                # identify the stream; live PUB still carries a topic in both versions.
                topic = frames[1] if len(frames) == 4 else None
                seq_bytes, payload = frames[-2:]
                if len(seq_bytes) != 8:
                    raise ValueError("invalid replay sequence")
                if seq_bytes == END_SEQ:
                    if topic not in (None, b"") or payload != b"":
                        raise ValueError("invalid replay END marker")
                    self.discovery.heartbeat(self.rank)
                    return
                if topic is not None and topic != self.cfg.topic.encode():
                    raise ValueError("invalid replay topic")
                sequence = int.from_bytes(seq_bytes, "big")
                self.discovery.ranks[self.rank].recovering = True
                if sequence > self.sequence + 1:
                    # Replay buffer no longer contains the gap. Forget old claims,
                    # then learn only complete chains available in the retained suffix.
                    self.discovery.clear_rank(self.rank, "unrecoverable_gap")
                self._accept(sequence, payload, verified=False)
        finally:
            socket.close()

    async def run(self) -> None:
        next_replay = 0.0
        try:
            while True:
                try:
                    while await self.monitor.poll(timeout=0):
                        transition = await recv_monitor_message(self.monitor)
                        if transition["event"] in (zmq.EVENT_CONNECTED, zmq.EVENT_DISCONNECTED):
                            # A replay END marker has no publisher epoch. Invalidate on
                            # transport reconnect as well, including an idle engine restart.
                            self.discovery.clear_rank(self.rank, "publisher_connection_change")
                            self.sequence, self.last_timestamp = -1, 0.0
                            next_replay = 0.0
                    if time.monotonic() >= next_replay:
                        await self.replay()
                        next_replay = time.monotonic() + 1.0
                    if not await self.sub.poll(timeout=100):
                        continue
                    frames = await self.sub.recv_multipart()
                    if len(frames) != 3 or len(frames[1]) != 8:
                        raise ValueError("invalid PUB envelope")
                    topic, seq_bytes, payload = frames
                    if topic != self.cfg.topic.encode():
                        continue
                    sequence = int.from_bytes(seq_bytes, "big")
                    timestamp = float(msgpack.unpackb(payload, raw=False)[0])
                    if sequence <= self.sequence and timestamp > self.last_timestamp:
                        self.discovery.clear_rank(self.rank, "publisher_restart")
                        self.sequence = -1
                        self.last_timestamp = 0.0
                    if sequence > self.sequence + 1:
                        self.discovery.ranks[self.rank].recovering = True
                        await self.replay()
                    if sequence > self.sequence + 1:
                        self.discovery.clear_rank(self.rank, "unrecoverable_gap")
                    self._accept(sequence, payload)
                except (ValueError, KeyError, TypeError, RuntimeError, TimeoutError, zmq.ZMQError) as exc:
                    self.discovery.clear_rank(self.rank, "subscriber_error")
                    LOG.warning("KV event rank %s: %s", self.rank, exc)
                    next_replay = time.monotonic() + 1.0
                    await asyncio.sleep(0.2)
        finally:
            self.sub.close()
            self.monitor.close()
            # The context is private to this subscriber. Close any async shadow
            # sockets as well; term() can otherwise wait forever during shutdown.
            self.context.destroy(linger=0)
