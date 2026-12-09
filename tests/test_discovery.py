import random
import time

import pytest
from conftest import remove, store

from kvcompass_ascend.config import Config, latency_cuts
from kvcompass_ascend.index import DRAM, ExactIndex, prefix_keys
from kvcompass_ascend.policy import RouterPolicy, parse_load_metrics


def cached(discovery, cfg, tokens=(1, 2, 3, 4)):
    key = prefix_keys(list(tokens), [len(tokens)], cfg.namespace)[len(tokens)]
    return discovery.index.lookup(key)


def test_all_groups_required_and_sparse_checkpoint(discovery, cfg):
    discovery.apply(0, store())
    assert cached(discovery, cfg) == 0
    # Only the state at token 4 exists. No state at token 2 is required.
    discovery.apply(0, store(hashes=(20,), tokens=(3, 4), parent=10, group=1))
    assert cached(discovery, cfg) == 1
    discovery.heartbeat(0)
    assert RouterPolicy(cfg, discovery).lookup([1, 2, 3, 4, 9])[0] == [4, 0]


def test_missing_parent_never_invents_prefix(discovery, cfg):
    discovery.apply(0, store(hashes=(20,), tokens=(3, 4), parent=10))
    discovery.apply(0, store(hashes=(20,), tokens=(3, 4), parent=10, group=1))
    assert cached(discovery, cfg) == 0
    discovery.apply(0, store(hashes=(10,), tokens=(1, 2)))
    assert cached(discovery, cfg) == 1


def test_ancestor_eviction_invalidates_descendants_and_can_recover(discovery, cfg):
    discovery.apply(0, store())
    discovery.apply(0, store(group=1))
    assert cached(discovery, cfg) == 1
    discovery.apply(0, remove([10]))
    assert cached(discovery, cfg) == 0
    discovery.apply(0, store(hashes=(10,), tokens=(1, 2)))
    assert cached(discovery, cfg) == 1


def test_checkpoint_ancestor_eviction_preserves_later_state(discovery, cfg):
    discovery.apply(0, store())
    discovery.apply(0, store(group=1))
    discovery.apply(0, remove([10], group=1))
    assert cached(discovery, cfg) == 1
    discovery.apply(0, remove([20], group=1))
    assert cached(discovery, cfg) == 0


def test_multiple_holders_clear_independently(discovery, cfg):
    for rank in (0, 1):
        discovery.apply(rank, store())
        discovery.apply(rank, store(group=1))
    assert cached(discovery, cfg) == 5
    discovery.clear_rank(0)
    assert cached(discovery, cfg) == 4
    discovery.clear_rank(1)
    assert cached(discovery, cfg) == 0


def test_cpu_copy_is_not_exclusive_demotion(discovery, cfg):
    cfg.cpu_enabled = True
    for group in (0, 1):
        discovery.apply(0, store(group=group))
        discovery.apply(0, store(group=group, medium="CPU"))
    assert cached(discovery, cfg) == 1
    discovery.apply(0, remove([10], medium="GPU"))
    assert cached(discovery, cfg) == DRAM
    discovery.apply(0, remove([10], medium="CPU"))
    assert cached(discovery, cfg) == 0


@pytest.mark.parametrize(
    "extra",
    [{"extra_keys": [["salt"]]}, {"lora_name": "adapter"}, {"locality": "REMOTE"}, {"medium": "STORAGE"}],
)
def test_incompatible_cache_not_indexed(discovery, cfg, extra):
    event = store()
    event.update(extra)
    discovery.apply(0, event)
    discovery.apply(0, store(group=1))
    assert cached(discovery, cfg) == 0


def test_unknown_group_disables_affinity_for_rank(discovery, cfg):
    discovery.apply(0, store())
    discovery.apply(0, store(group=1))
    discovery.heartbeat(0)
    discovery.apply(0, store(group=7))
    assert not discovery.fresh(0)
    assert RouterPolicy(cfg, discovery).lookup([1, 2, 3, 4, 9])[0] == [0, 0]


def test_stale_event_stream_and_ttl(discovery, cfg):
    discovery.apply(0, store())
    discovery.apply(0, store(group=1))
    discovery.ranks[0].last_sync = time.monotonic() - cfg.event_ttl_s - 1
    assert RouterPolicy(cfg, discovery).lookup([1, 2, 3, 4, 9])[0] == [0, 0]
    discovery.ranks[0].reset_at -= cfg.metadata_ttl_s + 1
    discovery.ranks[0].last_sync = time.monotonic() - cfg.metadata_ttl_s - 1
    discovery.expire()
    assert cached(discovery, cfg) == 0


def test_bad_event_shape_rejected(discovery):
    with pytest.raises(ValueError):
        discovery.apply(0, store(tokens=(1,)))
    with pytest.raises(ValueError):
        discovery.apply(0, store(tokens=(-1, 2, 3, 4)))
    with pytest.raises(ValueError):
        discovery.apply(0, {"type": "BlockRemoved", "block_hashes": [10], "medium": "GPU"})


def test_random_eviction_matches_independent_residency_oracle(discovery, cfg):
    rng = random.Random(20261119)
    present = {g: set() for g in (0, 1)}
    # Descriptors are learned and retained, but tensor residency changes independently.
    for g in (0, 1):
        discovery.apply(0, store(group=g))
        present[g].update([10, 20])
    for _ in range(500):
        group, hash_value = rng.randrange(2), rng.choice([10, 20])
        if rng.randrange(2):
            present[group].add(hash_value)
            discovery.apply(
                0,
                store(
                    hashes=(hash_value,),
                    tokens=(1, 2) if hash_value == 10 else (3, 4),
                    parent=None if hash_value == 10 else 10,
                    group=group,
                ),
            )
        else:
            present[group].discard(hash_value)
            discovery.apply(0, remove([hash_value], group=group))
        expected = int({10, 20} <= present[0] and 20 in present[1])
        assert cached(discovery, cfg) == expected


def test_keys_are_incremental_and_namespaced():
    one = prefix_keys([1, 2, 3, 4], [4], "a")[4]
    two = prefix_keys([1, 2, 3, 4], [2, 4], "a")[4]
    assert one == two
    assert one != prefix_keys([1, 2, 3, 4], [4], "b")[4]
    assert one != prefix_keys([1, 2, 3, 5], [4], "a")[4]


def test_distance_levels_are_aligned():
    assert latency_cuts(100, 0.1, 64, 3) == [1024, 1536, 2048]
    assert latency_cuts(0, 0.1, 64, 3) == [256, 512, 1024]


def test_config_requires_runtime_groups():
    cfg = Config(affinity_enabled=True)
    with pytest.raises(ValueError):
        cfg.validate()


def test_exact_index_slots():
    index = ExactIndex(4)
    index.set(100, 0, 1)
    index.set(100, 3, 2)
    assert index.lookup(100) == 129
    index.set(100, 0, 0)
    assert index.lookup(100) == 128


def metrics(workers=2):
    return "\n".join(
        f'{name}{{model_name="qwen3.8",engine="{r}"}} 0'
        for name in ("vllm:num_requests_running", "vllm:num_requests_waiting")
        for r in range(workers)
    )


def test_loaded_holder_can_lose_to_idle_nonholder(discovery, cfg):
    discovery.apply(0, store())
    discovery.apply(0, store(group=1))
    discovery.heartbeat(0)
    policy = RouterPolicy(cfg, discovery)
    policy.update_metrics(metrics())
    assert policy.decide([1, 2, 3, 4, 9]).rank == 0
    policy.waiting[0] = 10
    assert policy.decide([1, 2, 3, 4, 9]).rank == 1


def test_capacity_price_belief_and_reservation_cleanup(discovery, cfg):
    policy = RouterPolicy(cfg, discovery)
    policy.update_metrics(metrics())
    policy.waiting = [100, 100]
    decision = policy.decide([1, 2, 3, 4, 9])
    assert decision.capacity_price == cfg.lambda_max
    decision.matches[decision.rank] = 4
    policy.reserve("req", decision, 5, 10)
    policy.finish("req", decision, 0)
    assert policy.belief[decision.rank] == 0.8
    assert not policy.reservations


def test_stale_metrics_fallback_and_fair_ties(discovery, cfg):
    policy = RouterPolicy(cfg, discovery)
    choices = [policy.decide([1, 2]) for _ in range(4)]
    assert [c.rank for c in choices] == [0, 1, 0, 1]
    assert all(c.reason == "stale_metrics_fallback" for c in choices)
    with pytest.raises((ValueError, KeyError)):
        parse_load_metrics("vllm:num_requests_running 0", 2)


def test_tiered_directory_requires_independent_connector_chain(discovery, cfg):
    cfg.cpu_enabled = cfg.ssd_enabled = True
    # A local HBM root followed by an SSD suffix cannot satisfy AscendStore.lookup().
    discovery.apply(0, store(hashes=(10,), tokens=(1, 2)))
    discovery.apply(0, store(hashes=(20,), tokens=(3, 4), parent=10, medium="SSD"))
    discovery.apply(0, store(group=1))
    assert cached(discovery, cfg) == 0
    discovery.apply(0, store(hashes=(10,), tokens=(1, 2), medium="CPU"))
    # The checkpoint group is still only on the NPU.
    assert cached(discovery, cfg) == 0
    discovery.apply(0, store(hashes=(20,), tokens=(3, 4), parent=10, group=1, medium="CPU"))
    key = prefix_keys([1, 2, 3, 4], [4], cfg.namespace)[4]
    assert cached(discovery, cfg) == 3
    assert discovery.tier_tokens(0, key, 2) == (2, 0, 2)
    discovery.apply(0, remove([10], medium="CPU"))
    assert discovery.tier_tokens(0, key) is None


def test_tiered_directory_multicopy_and_hbm_islands(discovery, cfg):
    cfg.cpu_enabled = cfg.ssd_enabled = True
    cfg.group_modes = {0: "full"}
    cfg.cuts = [2, 4, 6]
    tokens = [1, 2, 3, 4, 5, 6]
    key = prefix_keys(tokens, [6], cfg.namespace)[6]
    for medium in ("GPU", "CPU", "SSD"):
        discovery.apply(0, store(hashes=(10, 20, 30), tokens=tokens, medium=medium))
    assert discovery.tier_tokens(0, key) == (6, 0, 0)
    discovery.apply(0, remove([20], medium="GPU"))
    discovery.apply(0, remove([20], medium="CPU"))
    # Local lookup stops at 2. The HBM island at token 6 still reloads from CPU.
    assert discovery.tier_tokens(0, key, 2) == (2, 2, 2)
    assert discovery.explain_rank(0)["groups"][0]["block_tier_claims"] == {"HBM": 2, "DRAM": 2, "SSD": 3}
    discovery.apply(0, remove([20], medium="SSD"))
    assert discovery.tier_tokens(0, key) is None
    discovery.clear_rank(0)
    assert cached(discovery, cfg, tokens) == 0


def test_tiered_directory_hybrid_overlapping_ssd_ranges(discovery, cfg):
    cfg.cpu_enabled = cfg.ssd_enabled = True
    cfg.group_modes = {0: "full", 1: "full", 2: "checkpoint"}
    cfg.cuts = [8]
    tokens = list(range(8))
    key = prefix_keys(tokens, [8], cfg.namespace)[8]
    discovery.apply(0, store(hashes=(10, 20, 30, 40), tokens=tokens, medium="CPU"))
    discovery.apply(0, store(hashes=(12, 42), tokens=tokens, size=4, group=1, medium="CPU"))
    discovery.apply(0, store(hashes=(40,), tokens=tokens[6:], parent=30, group=2, medium="SSD"))
    # Distinct extents on SSD: group 0 [2,4), group 1 [0,4), GDN [6,8).
    discovery.apply(0, store(hashes=(20,), tokens=tokens[2:4], parent=10, medium="SSD"))
    discovery.apply(0, remove([20], medium="CPU"))
    discovery.apply(0, store(hashes=(12,), tokens=tokens[:4], size=4, group=1, medium="SSD"))
    discovery.apply(0, remove([12], group=1, medium="CPU"))
    assert discovery.tier_tokens(0, key) == (0, 2, 6)
    # Add a faster copy while another group still determines the bottleneck tier.
    discovery.apply(0, store(hashes=(12,), tokens=tokens[:4], size=4, group=1, medium="CPU"))
    assert discovery.tier_tokens(0, key) == (0, 4, 4)


def test_ssd_tags_are_opt_in_and_unknown_storage_is_ignored(discovery, cfg):
    for group in cfg.group_modes:
        discovery.apply(0, store(group=group, medium="SSD"))
    assert cached(discovery, cfg) == 0
    assert discovery.counters["unsupported_medium"] == 2
    cfg.cpu_enabled = cfg.ssd_enabled = True
    for group in cfg.group_modes:
        discovery.apply(0, store(group=group, medium="STORAGE"))
    assert cached(discovery, cfg) == 0


def test_tiered_random_changes_match_independent_connector_and_local_oracle(discovery, cfg):
    cfg.cpu_enabled = cfg.ssd_enabled = True
    cfg.cuts = [2, 4, 6]
    media = ("GPU", "CPU", "SSD")
    tokens = list(range(6))
    keys = prefix_keys(tokens, cfg.cuts, cfg.namespace)
    present = {(group, i): set() for group in cfg.group_modes for i in range(3)}
    rng = random.Random(2644)
    for _ in range(450):
        group, i, medium = rng.randrange(2), rng.randrange(3), rng.choice(media)
        if rng.randrange(2):
            present[group, i].add(medium)
            event = store(
                group=group, hashes=(i + 1,), parent=i or None,
                tokens=tokens[2 * i : 2 * i + 2], medium=medium,
            )
        else:
            present[group, i].discard(medium)
            event = remove([i + 1], group=group, medium=medium)
        discovery.apply(0, event)
        local = 0
        for end in range(1, 4):
            cut = 2 * end
            required = [(0, j) for j in range(end)] + [(1, end - 1)]
            if all("GPU" in present[k] for k in required):
                expected = (cut, 0, 0)
                local = cut
            elif all(present[k] & {"CPU", "SSD"} for k in required):
                # Only full group 0 spans all tokens; group 1 contributes the end state.
                ssd = sum(
                    2 for j in range(local // 2, end)
                    if "CPU" not in present[0, j] or (j == end - 1 and "CPU" not in present[1, j])
                )
                expected = (local, cut - local - ssd, ssd)
            else:
                expected = None
            assert discovery.tier_tokens(0, keys[cut], local) == expected


def test_connector_cuts_align_to_transfer_granularity_but_hbm_keeps_local_cuts(discovery, cfg):
    cfg.cpu_enabled = cfg.ssd_enabled = True
    cfg.group_modes = {0: "full"}
    discovery.require_layout = True
    state = discovery.ranks[0]
    state.layout_verified = True
    state.contract = {"cache_transfer_granularity": 4}
    discovery.apply(0, store(medium="SSD"))
    assert cached(discovery, cfg, (1, 2)) == 0
    assert cached(discovery, cfg) == 3
    discovery.apply(0, store(hashes=(10,), tokens=(1, 2)))
    assert cached(discovery, cfg, (1, 2)) == 1
    key = prefix_keys([1, 2, 3, 4], [4], cfg.namespace)[4]
    assert discovery.tier_tokens(0, key, 2) == (2, 0, 2)


def test_ssd_checkpoint_does_not_need_its_own_parent_descriptor(discovery, cfg):
    cfg.cpu_enabled = cfg.ssd_enabled = True
    discovery.apply(0, store(hashes=(20,), tokens=(1, 2, 3, 4), medium="CPU", size=4))
    discovery.apply(0, store(hashes=(20,), parent=10, tokens=(3, 4), medium="SSD", group=1))
    key = prefix_keys([1, 2, 3, 4], [4], cfg.namespace)[4]
    assert discovery.tier_tokens(0, key) == (0, 2, 2)
