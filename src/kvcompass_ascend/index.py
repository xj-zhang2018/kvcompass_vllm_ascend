"""2-bit holder slots, with an exact reference backend or the author's Ludo CP/DP."""

import hashlib
import importlib
import struct
import sys
import time
from array import array
from collections import Counter
from pathlib import Path

from .membership import MembershipFilter
from .native_build import binding_portability, bundled_root

NONE, HBM, DRAM, SSD = 0, 1, 2, 3
KEY_MASK = (1 << 63) - 1


def new_digest(namespace: str):
    return hashlib.sha256(namespace.encode("utf-8") + b"\x00")


def token_bytes(tokens) -> bytes:
    if any(type(t) is not int or not 0 <= t < 2**32 for t in tokens):
        raise ValueError("token IDs must be uint32 integers")
    return struct.pack(f"<{len(tokens)}I", *tokens)


def digest_key(digest) -> int:
    return int.from_bytes(digest.digest()[:8], "little") & KEY_MASK


def packed_prefix(tokens, limit, *, trusted_token_ids):
    """Short-lived little-endian uint32 view over exactly the requested prefix."""
    parts = tokens if limit == len(tokens) else tokens[:limit]
    if not trusted_token_ids:
        return memoryview(token_bytes(parts))
    # vLLM supplies a list of rendered uint32 IDs. Native array conversion
    # checks their range/type without building a positional argument tuple.
    if isinstance(parts, list) and array("I").itemsize == 4:
        packed = array("I", parts)
        if sys.byteorder != "little":
            packed.byteswap()
        return memoryview(packed).cast("B")
    return memoryview(struct.pack(f"<{limit}I", *parts))


# CPython's hashlib can release the GIL on each update of >= 2048 bytes.
# Keep API-loop handoffs bounded on long prompts. Chunk boundaries do not
# affect SHA-256, and memoryview slices never copy the packed token buffer.
_HASH_CHUNK_BYTES = 31 * 64


def update_prefix(state, packed, previous, cut):
    start, end = previous * 4, cut * 4
    while end - start > _HASH_CHUNK_BYTES:
        state.update(packed[start : start + _HASH_CHUNK_BYTES])
        start += _HASH_CHUNK_BYTES
    state.update(packed[start:end])


def prefix_keys(
    tokens: list[int], cuts: list[int], namespace: str, *, trusted_token_ids: bool = False
) -> dict[int, int]:
    state = new_digest(namespace)
    keys = {}
    previous = 0
    packed = None
    if trusted_token_ids:
        limit = 0
        for cut in cuts:
            if cut > len(tokens):
                break
            limit = max(limit, cut)
        packed = packed_prefix(tokens, limit, trusted_token_ids=True)
    for cut in cuts:
        if cut > len(tokens):
            break
        if packed is not None:
            update_prefix(state, packed, previous, cut)
        else:
            state.update(token_bytes(tokens[previous:cut]))
        keys[cut] = digest_key(state)
        previous = cut
    return keys


class ExactIndex:
    name = "exact-reference"

    def __init__(self, workers: int):
        self.workers = workers
        self.values: dict[int, int] = {}

    def set(self, key: int, rank: int, tier: int) -> None:
        if not 0 <= rank < self.workers or tier not in (NONE, HBM, DRAM, SSD):
            raise ValueError("invalid slot")
        value = (self.values.get(key, 0) & ~(3 << (2 * rank))) | (tier << (2 * rank))
        if value:
            self.values[key] = value
        else:
            self.values.pop(key, None)

    def lookup(self, key: int) -> int:
        return self.values.get(key, 0)

    def stats(self) -> dict:
        return {
            "backend": self.name,
            "live_entries": len(self.values),
            "python_mapping_bytes_shallow": sys.getsizeof(self.values),
            "key_value_bytes_estimate": 64 * len(self.values),
            "memory_scope": "Shallow mapping plus 64 B/entry estimate; total API RSS includes all components",
        }


class NativeIndex:
    """No silent fallback: lookup reads the author's keyless DataPlaneLudoTable."""

    name = "native-ludo"

    def __init__(self, cfg):
        root = Path(cfg.original_root).resolve() if cfg.original_root else bundled_root()
        if not (root / "realmachine/src/ludo/authority_table.py").is_file():
            raise RuntimeError(
                "native Ludo source missing; set original_root or use the bundled source checkout"
            )
        sys.path.insert(0, str(root / "realmachine"))
        build_dir = Path(cfg.native_build_dir or ".build/native").resolve()
        sys.path.insert(0, str(build_dir))
        authority = importlib.import_module("src.ludo.authority_table")
        dataplane = importlib.import_module("src.ludo.dataplane_table")
        if any(
            not Path(module.__file__).resolve().is_relative_to(root.resolve())
            for module in (authority, dataplane)
        ):
            raise RuntimeError("another src.ludo package is already imported; start a fresh router process")
        if not authority._HAS_NATIVE or not dataplane._HAS_NATIVE:
            raise RuntimeError(
                "native Ludo requested but ludo_binding is unavailable; run scripts/build_ludo.py"
            )
        # Check before CP construction: the previous aarch64 binary can segfault on first insert.
        self.portability = binding_portability(authority._ext)
        binding_path = Path(authority._ext.__file__).resolve()
        if not binding_path.is_relative_to(build_dir):
            raise RuntimeError("loaded native binding is outside native_build_dir; start a fresh API process")
        self.binding = {
            "path": str(binding_path),
            "sha256": hashlib.sha256(binding_path.read_bytes()).hexdigest(),
        }
        names = [str(i) for i in range(cfg.workers)]
        self.cp = authority.AuthorityLudoTable(names, expected_entries=cfg.index_capacity)
        self.workers = cfg.workers
        self.dp = dataplane.DataPlaneLudoTable(names)
        self.delta_cls = authority.Delta
        self.counters = Counter()
        self.healthy, self.error = True, None
        self.rebuild_total_ms = self.rebuild_max_ms = self.set_total_ms = self.set_max_ms = 0.0
        self.snapshot_bytes = 0
        bits = getattr(cfg, "native_filter_bits", 0)
        self.membership = MembershipFilter(cfg.index_capacity, bits) if bits else None
        self.membership_dirty = 0
        if self.membership:
            self.name = "native-ludo+membership"
        self._apply(self.delta_cls(kind="snapshot", snapshot=self.cp.serialize_dp()))

    def _apply(self, delta) -> None:
        if not self.dp.apply_delta(delta):
            self.healthy, self.error = False, "Ludo delta rejected; affinity disabled until restart"
            raise RuntimeError("Ludo delta rejected; stop rather than route with a corrupt view")
        self.counters["delta_" + delta.kind] += 1
        if delta.kind == "snapshot":
            self.snapshot_bytes = len(delta.snapshot)
            if self.membership:
                self.membership.rebuild(k for k, v in self.cp._live_state.items() if v)
                self.membership_dirty = 0

    def rebuild(self, target_capacity=None) -> None:
        """Synchronous CP resize + atomic DP snapshot apply; measure the whole pause."""
        if not self.healthy:
            raise RuntimeError(self.error)
        started = time.perf_counter()
        try:
            self.cp.begin_rebuild()
            self._apply(self.cp.merge_fallback_and_snapshot(target_capacity))
        except Exception as exc:
            self.healthy, self.error = False, type(exc).__name__ + ": " + str(exc)
            raise
        elapsed = (time.perf_counter() - started) * 1000
        self.counters["rebuilds"] += 1
        self.rebuild_total_ms += elapsed
        self.rebuild_max_ms = max(self.rebuild_max_ms, elapsed)

    def set(self, key: int, rank: int, tier: int) -> None:
        if not 0 <= rank < self.workers or tier not in (NONE, HBM, DRAM):
            raise ValueError("invalid slot")
        if type(key) is not int or not 0 <= key <= KEY_MASK:
            raise ValueError("native key must be an unsigned 63-bit integer")
        if not self.healthy:
            self.counters["disabled_writes"] += 1
            return
        started = time.perf_counter()
        try:
            previous = self.cp._live_state.get(key, 0) if self.membership else 0
            result = self.cp.apply_slot_change(key, rank, tier)
            if result.delta:
                self._apply(result.delta)
            if result.triggered_rebuild:
                # Single CPU event loop, synchronous rebuild; profile before scale-up.
                self.counters["automatic_rebuilds"] += 1
                self.rebuild()
            if self.membership:
                current = self.cp._live_state.get(key, 0)
                if current and not previous:
                    self.membership.add(key)
                elif previous and not current:
                    self.membership_dirty += 1
                    if not self.cp._live_state or self.membership_dirty >= max(
                        1024, self.membership.capacity // 4
                    ):
                        self.membership.rebuild(k for k, v in self.cp._live_state.items() if v)
                        self.membership_dirty = 0
        except Exception as exc:
            self.healthy, self.error = False, type(exc).__name__ + ": " + str(exc)
            raise
        elapsed = (time.perf_counter() - started) * 1000
        self.counters["sets"] += 1
        self.set_total_ms += elapsed
        self.set_max_ms = max(self.set_max_ms, elapsed)

    def lookup(self, key: int) -> int:
        if not self.healthy:
            return 0
        if self.membership is not None and not self.membership.contains(key):
            return 0
        return self.dp.lookup_packed(key)

    def stats(self) -> dict:
        shadow = self.cp._live_state
        return {
            "backend": self.name,
            "healthy": self.healthy,
            "portability": self.portability,
            "binding": getattr(self, "binding", None),
            "error": self.error,
            "authority": self.cp.stats(),
            "dataplane": self.dp.stats(),
            "operations": dict(self.counters),
            "dp_snapshot_bytes": self.snapshot_bytes,
            "membership_filter": self.membership.stats() if self.membership else {"enabled": False},
            "dp_fallback_python_bytes_estimate": sys.getsizeof(getattr(self.dp, "fallback", {}))
            + 64 * len(getattr(self.dp, "fallback", {})),
            "cp_shadow_bytes_estimate": sys.getsizeof(shadow) + 64 * len(shadow),
            "set_total_ms": self.set_total_ms,
            "set_max_ms": self.set_max_ms,
            "rebuild_total_ms": self.rebuild_total_ms,
            "rebuild_max_ms": self.rebuild_max_ms,
            "memory_scope": "DP serialized bytes, filter vector and Python mapping estimates (64 B/entry); "
            "excludes C++ CP allocations. API RSS includes C++ CP and the full Discovery/HTTP process.",
        }


def make_index(cfg):
    return NativeIndex(cfg) if cfg.index_backend == "native" else ExactIndex(cfg.workers)
