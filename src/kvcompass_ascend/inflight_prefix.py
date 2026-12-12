"""API-local common-prefix hints for unfinished prefills. Never publish these as KV hits."""

import math
import struct
import time
from collections import OrderedDict

from .index import KEY_MASK, new_digest, prefix_keys, token_bytes

DEFAULT_MAX_QUERY_CUTS = 512
Signature = tuple[tuple[int, bytes], ...]


def _geometry(contract):
    if not isinstance(contract, dict) or not isinstance(contract.get("geometry"), dict):
        return None
    hit = contract["geometry"].get("hit_alignment_tokens")
    limits = hit, contract.get("store_hbm_prefix_alignment"), contract.get("cache_transfer_granularity")
    if any(type(n) is not int or n <= 0 for n in limits):
        return None
    eagle = contract.get("eagle_full_group_ids")
    if type(contract.get("store_use_eagle")) is not bool or not isinstance(eagle, list):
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


def prefix_keys_with_inflight(tokens, cuts, namespace, contract, *, trusted_token_ids=False):
    """Build the usual directory keys and private full SHA-256 hints in one pass.

    Observed directory depths can be empty at cold start. The hint cuts come
    entirely from the engine contract and stay outside the directory lookup.
    """
    hints = _hint_cuts(contract, len(tokens))
    if not hints:
        return prefix_keys(tokens, cuts, namespace, trusted_token_ids=trusted_token_ids), ()
    requested = {cut for cut in cuts if cut <= len(tokens)}
    positions = sorted(requested.union(hints))
    limit = positions[-1]
    packed = memoryview(
        struct.pack(f"<{limit}I", *tokens[:limit]) if trusted_token_ids else token_bytes(tokens[:limit])
    )
    state = new_digest(namespace)
    previous, keys, signature = 0, {}, []
    for cut in positions:
        state.update(packed[previous * 4 : cut * 4])
        digest = state.digest()
        if cut in requested:
            keys[cut] = int.from_bytes(digest[:8], "little") & KEY_MASK
        if cut in hints:
            signature.append((hints[cut], digest))
        previous = cut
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
        for key in signature:
            owners = index[key]
            del owners[request_id]
            if not owners:
                del index[key]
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
        index = self._by_rank[rank]
        for key in signature:
            index.setdefault(key, OrderedDict())[request_id] = None
        self._size += len(signature)

    def best_progress(self, rank, signature: Signature, observed_depth):
        """Maximum *completed* common depth across producers, including shorter matches.

        All signatures in one generation use the same ordered cuts. Inspect each
        owner of the first cut once. Cumulative digests make equality monotone.
        """
        if not signature:
            return 0
        best = 0
        for rid in self._by_rank[rank].get(signature[0], ()):
            source = self._requests[rid][2]
            lo, hi = 0, min(len(source), len(signature))
            if source[hi - 1][0] <= best:
                continue
            limit = observed_depth(rid)
            if limit <= best:
                continue
            while lo < hi:
                mid = (lo + hi) // 2
                if signature[mid][0] <= limit and source[mid] == signature[mid]:
                    lo = mid + 1
                else:
                    hi = mid
            if lo:
                best = max(best, signature[lo - 1][0])
                if best == signature[-1][0]:
                    break
        return best

    def lookup(self, signature: Signature) -> list[tuple[str, int] | None]:
        """Return each rank's deepest producer, preferring earlier dispatch on ties."""
        self._expire(time.monotonic())
        result = [None] * len(self._by_rank)
        for rank, index in enumerate(self._by_rank):
            if index:
                for key in reversed(signature):
                    if owners := index.get(key):
                        result[rank] = next(iter(owners)), key[0]
                        break
        return result
