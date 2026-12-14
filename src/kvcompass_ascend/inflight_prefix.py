"""API-local common-prefix hints for unfinished prefills. Never publish these as KV hits."""

import math
import time
from collections import OrderedDict

from .index import KEY_MASK, new_digest, packed_prefix, prefix_keys, update_prefix

DEFAULT_MAX_QUERY_CUTS = 512
Signature = tuple[tuple[int, bytes], ...]


def _geometry(contract):
    if not isinstance(contract, dict) or not isinstance(contract.get("geometry"), dict):
        return None
    hit = contract["geometry"].get("hit_alignment_tokens")
    local = contract.get("native_hbm") is True
    limits = (
        (hit,)
        if local
        else (hit, contract.get("store_hbm_prefix_alignment"), contract.get("cache_transfer_granularity"))
    )
    if any(type(n) is not int or n <= 0 for n in limits):
        return None
    eagle = contract.get("eagle_full_group_ids")
    if (not local and type(contract.get("store_use_eagle")) is not bool) or not isinstance(eagle, list):
        return None
    if any(type(g) is not int or g < 0 for g in eagle):
        return None
    lookahead = 0
    if eagle:
        # Match the additional full-attention page, not just the nominal
        # endpoint. The longest lookahead proves equality for shorter groups.
        groups = contract.get("groups")
        if not isinstance(groups, list):
            return None
        sizes = {
            g.get("group_idx"): g.get("block_size")
            for g in groups
            if isinstance(g, dict) and g.get("group_idx") in eagle and g.get("kind") == "full_attention"
        }
        if sizes.keys() != set(eagle) or any(type(n) is not int or n <= 0 for n in sizes.values()):
            return None
        lookahead = min(hit, max(sizes.values()))
    return math.lcm(*limits), lookahead


def progress_depth(contract, completed):
    """Conservative progress ceiling for a hint, never a cache lookup result."""
    geometry = _geometry(contract)
    if geometry is None or type(completed) is not int or completed <= 0:
        return 0
    limits = contract.get("runtime_limits")
    if limits is None:
        limits = {}
    maximum = limits.get("max_model_len", completed) if isinstance(limits, dict) else None
    if type(maximum) is not int or completed > maximum:
        return 0
    alignment, lookahead = geometry
    return max(0, completed - lookahead) // alignment * alignment


def _hint_cuts(contract, length):
    """Map digest positions to conservative, aligned candidate depths."""
    geometry = _geometry(contract)
    if geometry is None:
        return {}
    alignment, lookahead = geometry
    # Leave a logit position in both producer and consumer. Never let an
    # optional hint allocate unbounded signatures on a fine-grained layout.
    blocks = (length - 1 - lookahead) // alignment
    return {
        n * alignment + lookahead: n * alignment for n in range(1, min(blocks, DEFAULT_MAX_QUERY_CUTS) + 1)
    }


def prefix_keys_with_inflight(
    tokens, cuts, namespace, contract, *, trusted_token_ids=False, deadline_ns=None
):
    """Build the usual directory keys and private full SHA-256 hints in one pass.

    Observed directory depths can be empty at cold start. The hint cuts come
    entirely from the engine contract and stay outside the directory lookup.
    """
    optional = deadline_ns is None or time.perf_counter_ns() < deadline_ns
    hints = _hint_cuts(contract, len(tokens)) if optional else {}
    if not hints:
        return prefix_keys(tokens, cuts, namespace, trusted_token_ids=trusted_token_ids), ()
    requested = {cut for cut in cuts if cut <= len(tokens)}
    positions = sorted(requested.union(hints))
    limit = positions[-1]
    packed = packed_prefix(tokens, limit, trusted_token_ids=trusted_token_ids)
    state = new_digest(namespace)
    previous, keys, signature = 0, {}, []
    for cut in positions:
        # Never return a partial private signature. Directory cuts remain
        # mandatory even if the optional deadline passes during packing/hash.
        if hints and deadline_ns is not None and time.perf_counter_ns() >= deadline_ns:
            hints.clear()
            signature.clear()
        if not hints and cut not in requested:
            continue
        update_prefix(state, packed, previous, cut)
        digest = state.digest()
        if cut in requested:
            keys[cut] = int.from_bytes(digest[:8], "little") & KEY_MASK
        if cut in hints:
            signature.append((hints[cut], digest))
        previous = cut
    if signature and deadline_ns is not None and time.perf_counter_ns() >= deadline_ns:
        return keys, ()
    return keys, tuple(signature)


class InflightPrefixes:
    """Single API loop. Bound total producer/block memberships, including duplicates."""

    def __init__(self, workers, *, max_keys, ttl_s):
        if (
            type(workers) is not int
            or workers <= 0
            or type(max_keys) is not int
            or max_keys <= 0
            or type(ttl_s) not in (int, float)
            or not math.isfinite(ttl_s)
            or ttl_s <= 0
        ):
            raise ValueError("invalid in-flight prefix bounds")
        self.max_keys, self.ttl_s = max_keys, ttl_s
        self._generation = None
        self._requests = OrderedDict()
        self._by_rank = [{} for _ in range(workers)]
        self._size = 0

    def __len__(self):
        return len(self._requests)

    def reset(self, generation):
        """Forget producers whenever pool identity or any engine generation changes."""
        if generation != self._generation:
            self._generation = generation
            self._requests.clear()
            for index in self._by_rank:
                index.clear()
            self._size = 0

    def remove(self, request_id):
        entry = self._requests.pop(request_id, None)
        if entry is None:
            return
        _, rank, signature = entry
        index = self._by_rank[rank]
        owners = index[signature[0]]
        del owners[request_id]
        if not owners:
            del index[signature[0]]
        self._size -= len(signature)

    def _expire(self, now):
        while self._requests:
            rid, (until, _, _) = next(iter(self._requests.items()))
            if now < until:
                break
            self.remove(rid)

    def add(self, request_id, rank, signature: Signature):
        if type(rank) is not int or not 0 <= rank < len(self._by_rank):
            raise ValueError("invalid producer rank")
        now = time.monotonic()
        self._expire(now)
        self.remove(request_id)
        if self._generation is None or not signature or len(signature) > self.max_keys:
            return
        while self._size + len(signature) > self.max_keys:
            self.remove(next(iter(self._requests)))
        self._requests[request_id] = now + self.ttl_s, rank, signature
        # The full signature is already retained once. Index its first
        # cumulative digest only, avoiding a separate owner map at every cut.
        self._by_rank[rank].setdefault(signature[0], {})[request_id] = None
        self._size += len(signature)

    def _matches(self, rank, signature, *, improving=False, observed_depth=None):
        """Search common depths by monotone equality of the cumulative digests.

        Within one generation every signature starts at the same aligned cut
        and has the same stride. For a maximum, don't recheck a prefix which
        cannot improve on a previously returned owner (ties keep the oldest).
        """
        if not signature:
            return
        floor = 0
        for rid in self._by_rank[rank].get(signature[0], ()):
            source = self._requests[rid][2]
            hi = min(len(source), len(signature))
            if hi <= floor or (floor and signature[floor] != source[floor]):
                continue
            limit = signature[hi - 1][0] if observed_depth is None else observed_depth(rid)
            if limit < signature[floor][0]:
                continue
            lo = floor + 1
            while lo < hi:
                mid = (lo + hi) // 2
                if signature[mid][0] <= limit and source[mid] == signature[mid]:
                    lo = mid + 1
                else:
                    hi = mid
            yield rid, signature[lo - 1][0]
            if improving:
                floor = lo
                if floor == len(signature):
                    break

    def matching(self, rank, signature: Signature):
        """Yield each matching producer once, with its deepest aligned common cut."""
        self._expire(time.monotonic())
        yield from self._matches(rank, signature)

    def best_progress(self, rank, signature: Signature, observed_depth):
        """Maximum completed common depth, including shorter matches."""
        self._expire(time.monotonic())
        best = 0
        for _, depth in self._matches(rank, signature, improving=True, observed_depth=observed_depth):
            best = depth
        return best

    def lookup(self, signature: Signature) -> list[tuple[str, int] | None]:
        """Return each rank's deepest producer, preferring earlier dispatch on ties."""
        self._expire(time.monotonic())
        result = [None] * len(self._by_rank)
        if signature:
            for rank, index in enumerate(self._by_rank):
                if signature[0] in index:
                    for match in self._matches(rank, signature, improving=True):
                        result[rank] = match
        return result
