"""Unconfirmed prefix hints must remain separate from all cache-hit evidence."""

import hashlib
import random
import struct
from types import SimpleNamespace

import pytest

from kvcompass_ascend import inflight_prefix
from kvcompass_ascend.active import DEFAULT_MAX_QUERY_CUTS
from kvcompass_ascend.index import prefix_keys
from kvcompass_ascend.inflight_prefix import InflightPrefixes, prefix_keys_with_inflight, progress_depth


def layout(size=4, eagle=False):
    return {
        "geometry": {"hit_alignment_tokens": size},
        "cache_transfer_granularity": size,
        "store_hbm_prefix_alignment": size,
        "store_use_eagle": eagle,
        "eagle_full_group_ids": [0] if eagle else [],
        "groups": [{"group_idx": 0, "kind": "full_attention", "block_size": size}],
    }


def hints(tokens, namespace="weights", contract=None):
    keys, value = prefix_keys_with_inflight(tokens, [], namespace, layout() if contract is None else contract)
    assert keys == {}
    return value


@pytest.mark.parametrize("trusted", [True, False])
@pytest.mark.parametrize("eagle", [True, False])
@pytest.mark.parametrize("size", [2, 7, 640])
def test_fused_hash_equivalence_arbitrary_lengths(trusted, eagle, size):
    rng = random.Random(897)
    contract = layout(size, eagle)
    for n in (size - 1, size, size + 1, 2 * size, 2 * size + 1, size * 29 + 1):
        tokens = [rng.randrange(2**32) for _ in range(n)]
        cuts = sorted({1, size, n - 1, n, n + 1})
        normal, signatures = prefix_keys_with_inflight(
            tokens, cuts, "namespace", contract, trusted_token_ids=trusted
        )
        assert normal == prefix_keys(tokens, cuts, "namespace", trusted_token_ids=trusted)
        assert [d for d, _ in signatures] == list(range(size, n - size * int(eagle), size))
        for depth, digest in signatures:
            limit = depth + size * int(eagle)
            packed = struct.pack(f"<{limit}I", *tokens[:limit])
            assert digest == hashlib.sha256(b"namespace\0" + packed).digest()


def test_partial_contract_falls_back_to_regular_lookup():
    tokens = list(range(48))
    for contract in (None, {}, {**layout(), "geometry": {}}, {**layout(), "cache_transfer_granularity": 0}):
        assert prefix_keys_with_inflight(tokens, [4, 16], "model", contract) == (
            prefix_keys(tokens, [4, 16], "model"),
            (),
        )
    with pytest.raises(ValueError, match="uint32"):
        hints([True, 2, 3, 4, 5])


def test_hybrid_alignment_and_mtp_do_not_match_an_unshared_lookahead():
    index = InflightPrefixes(2, max_keys=100, ttl_s=5)
    index.reset(("pool", 1))
    contract = layout(6, eagle=True)
    contract.update(cache_transfer_granularity=4, store_hbm_prefix_alignment=2)
    contract["groups"][0]["block_size"] = 3
    tokens = list(range(29))
    signature = hints(tokens, contract=contract)
    assert [d for d, _ in signature] == [12, 24]
    index.add("source", 1, signature)
    tokens[26] += 1
    assert index.lookup(hints(tokens, contract=contract)) == [None, ("source", 12)]
    tokens[14] += 1
    assert index.lookup(hints(tokens, contract=contract)) == [None, None]


def test_earliest_deepest_producer_by_rank_namespace_and_cleanup():
    idx = InflightPrefixes(3, max_keys=100, ttl_s=10)
    tokens = list(range(19))
    full = hints(tokens)
    idx.add("unverified", 1, full)
    assert idx.lookup(full) == [None] * 3
    idx.reset(("pool", 1))
    idx.add("r0", 0, hints(tokens[:12]))
    idx.add("r0-long", 0, full)
    idx.add("r0-next", 0, full)
    idx.add("r2", 2, hints(tokens[:16]))
    assert idx.lookup(full) == [("r0-long", 16), None, ("r2", 12)]
    assert idx.lookup(hints(tokens[:10])) == [("r0", 8), None, ("r2", 8)]
    assert idx.lookup(hints(tokens, namespace="other")) == [None] * 3
    assert idx.lookup(hints([10, *tokens[1:]])) == [None] * 3
    idx.remove("r0-long")
    idx.remove("r0-long")
    assert idx.lookup(full)[0] == ("r0-next", 16)
    idx.add("r0-next", 1, full)
    assert idx.lookup(full) == [("r0", 8), ("r0-next", 16), ("r2", 12)]
    idx.reset(("pool", 1))
    assert len(idx) == 3
    idx.reset(("pool", 2))
    assert len(idx) == 0 and idx.lookup(full) == [None] * 3
    idx.add("new", 0, full)
    idx.reset(None)
    assert len(idx) == 0


def test_expiration_and_capacity_count_repeated_memberships(monkeypatch):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(inflight_prefix, "time", SimpleNamespace(monotonic=lambda: clock.now))
    idx = InflightPrefixes(2, max_keys=6, ttl_s=5)
    idx.reset("pool")
    value = hints(list(range(13)))
    idx.add("a", 0, value)
    idx.add("b", 1, value)
    idx.add("too-big", 0, hints(list(range(100))))
    assert len(idx) == 2
    clock.now = 1
    idx.add("c", 1, value)
    assert idx.lookup(value) == [None, ("b", 12)]
    clock.now = 5
    assert idx.lookup(value) == [None, ("c", 12)]
    clock.now = 6
    assert idx.lookup(value) == [None] * 2 and len(idx) == 0
    assert idx._size == 0 and not any(idx._by_rank)


def test_optional_signatures_never_limit_verified_cuts():
    tokens = list(range(DEFAULT_MAX_QUERY_CUTS * 3))
    cuts = [1, len(tokens) - 1]
    verified, private = prefix_keys_with_inflight(tokens, cuts, "model", layout(1))
    assert len(private) == DEFAULT_MAX_QUERY_CUTS
    assert verified == prefix_keys(tokens, cuts, "model")


def test_completed_progress_uses_same_alignment_and_lookahead_as_signature():
    for eagle in (True, False):
        contract = layout(6, eagle)
        contract.update(cache_transfer_granularity=4, store_hbm_prefix_alignment=2)
        contract["groups"][0]["block_size"] = 3
        contract["runtime_limits"] = {"max_model_len": 90}
        for n in range(90):
            sig = hints(list(range(n + 1)), contract=contract)
            assert progress_depth(contract, n) == (sig[-1][0] if sig else 0)
        for invalid in (None, True, 91, -1, 1.5, "768"):
            assert not progress_depth(contract, invalid)


def test_incomplete_eagle_contract_cannot_generate_hints_or_eligible_progress():
    contract = layout(4, True)
    for groups in (None, [], [{}], [{"group_idx": 0, "block_size": 4, "kind": "mamba"}]):
        contract["groups"] = groups
        assert progress_depth(contract, 64) == 0
        assert hints(list(range(64)), contract=contract) == ()
    assert progress_depth(None, 64) == 0


def test_best_progress_uses_actual_common_depth_not_longest_waiting_owner():
    idx = InflightPrefixes(2, max_keys=100, ttl_s=10)
    idx.reset(("pool", 1))
    tokens = list(range(35))
    query = hints(tokens)
    idx.add("waiting", 0, query)
    idx.add("shallow", 0, query)
    idx.add("partial", 0, hints(tokens[:19] + [99] * 16))
    idx.add("short", 0, hints(tokens[:11]))
    idx.add("other", 1, query)
    idx.add("different", 0, hints([99] + tokens[1:]))
    limits = {"waiting": 0, "shallow": 4, "partial": 32, "short": 8}
    assert idx.best_progress(0, query, limits.__getitem__) == 16
    assert idx.best_progress(0, (), limits.__getitem__) == 0
    limits["partial"] = 4
    assert idx.best_progress(0, query, limits.__getitem__) == 8
    limits["shallow"] = 32
    assert idx.best_progress(0, query, limits.__getitem__) == 32
