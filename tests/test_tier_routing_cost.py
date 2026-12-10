import json

import pytest
from conftest import remove, store
from test_discovery import metrics

from kvcompass_ascend.active import PhaseReservations, affinity_admission
from kvcompass_ascend.config import Config
from kvcompass_ascend.native_gain import native_gain_evidence
from kvcompass_ascend.policy import RouterPolicy


def enable_tiers(cfg):
    cfg.engine_state_enabled = cfg.engine_state_offload = True
    cfg.cpu_enabled = cfg.ssd_enabled = True
    cfg.gamma_ms_per_token = 0.25
    cfg.ssd_gamma_ms_per_token = 1.5


def test_tier_config_roundtrip_preserves_old_defaults(cfg, tmp_path):
    assert "ssd_enabled" not in cfg.to_dict() and "ssd_gamma_ms_per_token" not in cfg.to_dict()
    enable_tiers(cfg)
    target = tmp_path / "tiers.json"
    target.write_text(json.dumps(cfg.to_dict()))
    assert Config.load(target) == cfg


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("index_backend", "native"),
        ("engine_state_enabled", False),
        ("engine_state_offload", False),
        ("cpu_enabled", False),
        ("ssd_enabled", 1),
        ("gamma_ms_per_token", 0),
        ("ssd_gamma_ms_per_token", 0),
        ("ssd_gamma_ms_per_token", float("nan")),
        ("ssd_gamma_ms_per_token", float("inf")),
    ],
)
def test_tier_config_contract(cfg, field, value):
    enable_tiers(cfg)
    setattr(cfg, field, value)
    with pytest.raises(ValueError):
        cfg.validate()


def test_mixed_prefix_charged_once_for_ranking_admission_and_reservation(cfg, discovery):
    enable_tiers(cfg)
    cfg.group_modes = {0: "full"}
    cfg.cuts = [2, 4, 6]
    tokens = [1, 2, 3, 4, 5, 6, 7]
    for rank, media in enumerate([("CPU", "SSD", "CPU"), ("CPU", "CPU", "CPU")]):
        for i, medium in enumerate(media):
            discovery.apply(
                rank,
                store(
                    hashes=(i + 1,),
                    tokens=tokens[2 * i : 2 * i + 2],
                    parent=i or None,
                    medium=medium,
                ),
            )
        discovery.heartbeat(rank)
    discovery.apply(0, store(hashes=(1,), tokens=tokens[:2], medium="GPU"))

    router = RouterPolicy(cfg, discovery)
    router.update_metrics(metrics())
    result = router.decide(tokens)
    # The connector attempts its full matching prefix, even if a shorter HBM cut would score better.
    assert result.matches == [6, 6]
    assert result.tier_tokens == [(2, 2, 2), (0, 6, 0)]
    assert result.reload_ms == [3.5, 1.5]
    assert result.scores_ms == [4.5, 2.5] and result.rank == 1
    evidence = native_gain_evidence(cfg, result.to_dict(), {"rank": 0}, len(tokens))
    assert evidence["unpriced_estimates_ms"] == [4.5, 2.5] and evidence["gate"] is None
    cfg.affinity_admission_enabled = True
    assert affinity_admission(router, result, prompt_tokens=len(tokens))[0] is None
    router.reserve("proxy", result, len(tokens), 1)
    assert router.reservations["proxy"] == (1, 3.5)
    phases = PhaseReservations(router)
    entry = phases.reserve("api", 1, len(tokens), result)
    assert entry["prefill_ms"] == 2.5

    router.belief = [0.5, 0.5]
    assert router.decide(tokens).reload_ms == [1.75, 0.75]


def test_ssd_holder_can_lose_to_cold_rank(cfg, discovery):
    enable_tiers(cfg)
    cfg.group_modes = {0: "full"}
    cfg.ssd_gamma_ms_per_token = 3
    discovery.apply(0, store(medium="SSD"))
    discovery.heartbeat(0)
    router = RouterPolicy(cfg, discovery)
    router.update_metrics(metrics())
    result = router.decide([1, 2, 3, 4, 5])
    assert result.tier_tokens == [(0, 0, 4), (0, 0, 0)]
    assert result.scores_ms == [13, 5] and result.rank == 1


def test_eagle_hbm_requires_matching_full_block_after_endpoint(discovery, cfg):
    enable_tiers(cfg)
    cfg.cuts = [2, 4]  # The lookahead at depth 6 is outside the fixed-cut table.
    state = discovery.ranks[0]
    state.contract = dict(
        eagle_full_group_ids=[0],
        groups=[dict(group_idx=0, block_size=2)],
        cache_transfer_granularity=2,
        geometry={"hit_alignment_tokens": 2},
    )
    router = RouterPolicy(cfg, discovery)
    router.update_metrics(metrics())
    discovery.heartbeat(0)
    for source in ("GPU", "SSD"):
        discovery.apply(0, store(medium=source))
        discovery.apply(0, store(group=1, medium=source))
    # Full group's terminal block is dropped; the GDN endpoint itself needs no lookahead.
    tokens = [1, 2, 3, 4, 5]
    decision = router.decide(tokens)
    assert decision.matches == [4, 0]
    assert decision.tier_tokens[0] == (2, 0, 2)
    # A different continuation at the next block cannot certify a deeper local hit.
    discovery.apply(0, store(hashes=(30,), tokens=(5, 6), parent=20))
    assert router.decide(tokens + [7, 8]).tier_tokens[0] == (2, 0, 2)
    # Match at the final prompt token is unavailable to the native max_length=n-1 lookup.
    assert router.decide(tokens + [6]).tier_tokens[0] == (2, 0, 2)
    assert router.decide(tokens + [6, 7]).tier_tokens[0] == (4, 0, 0)


def test_eagle_hbm_only_can_drop_to_cold(discovery, cfg):
    enable_tiers(cfg)
    cfg.group_modes = {0: "full"}
    state = discovery.ranks[0]
    state.contract = dict(eagle_full_group_ids=[0], groups=[dict(group_idx=0, block_size=2)])
    discovery.apply(0, store(hashes=(10,), tokens=(1, 2)))
    discovery.heartbeat(0)
    assert RouterPolicy(cfg, discovery).lookup([1, 2, 3]) == ([0, 0], [0, 0])


def test_modern_store_accepts_only_suffixes_reachable_from_the_common_local_hit(discovery, cfg):
    enable_tiers(cfg)
    cfg.cuts = [2, 4, 6]
    state = discovery.ranks[0]
    state.contract = dict(store_hbm_prefix_alignment=2, cache_transfer_granularity=2)
    tokens = [1, 2, 3, 4, 5, 6, 7]
    discovery.heartbeat(0)
    router = RouterPolicy(cfg, discovery)
    router.update_metrics(metrics())
    # Only the first two tokens live in HBM. All groups must agree before
    # the external lookup treats those local hashes as present.
    for group in (0, 1):
        discovery.apply(0, store(hashes=(10,), tokens=tokens[:2], group=group))
    discovery.apply(0, store(hashes=(20,), parent=10, tokens=tokens[2:4], medium="CPU"))
    discovery.apply(0, store(hashes=(30,), parent=20, tokens=tokens[4:6], medium="SSD"))
    discovery.apply(0, store(hashes=(30,), parent=20, tokens=tokens[4:6], medium="CPU", group=1))
    assert router.decide(tokens).tier_tokens[0] == (2, 2, 2)
    discovery.apply(0, remove([10], group=1))
    assert router.decide(tokens).matches[0] == 0
    discovery.apply(0, store(hashes=(10,), tokens=tokens[:2], group=1))
    # At scheduler alignment 4 the sub-block local hit cannot fill the external root.
    state.contract["store_hbm_prefix_alignment"] = 4
    assert router.decide(tokens).tier_tokens[0] == (2, 0, 0)
    discovery.apply(0, store(hashes=(10,), tokens=tokens[:2], medium="SSD"))
    assert router.decide(tokens).tier_tokens[0] == (0, 2, 4)


def test_modern_eagle_peeks_one_hash_unit_in_fine_grained_mode(discovery, cfg):
    enable_tiers(cfg)
    cfg.group_modes = {0: "full"}
    cfg.cuts = [2]
    state = discovery.ranks[0]
    state.contract = dict(
        eagle_full_group_ids=[0],
        groups=[dict(group_idx=0, block_size=4)],
        cache_transfer_granularity=4,
        store_hbm_prefix_alignment=4,
        geometry={"hit_alignment_tokens": 2},
    )
    discovery.apply(0, store(hashes=(10,), tokens=(1, 2)))
    discovery.apply(0, store(hashes=(20,), tokens=(1, 2, 3, 4), size=4))
    discovery.heartbeat(0)
    router = RouterPolicy(cfg, discovery)
    assert router.lookup([1, 2, 3, 4, 5])[0][0] == 2
    assert router.lookup([1, 2, 3, 4])[0][0] == 0


def test_exact_modern_external_hit_obeys_final_logit_and_mtp_limits(discovery, cfg):
    enable_tiers(cfg)
    cfg.cuts = [4, 8]
    state = discovery.ranks[0]
    state.contract = dict(
        store_use_eagle=False,
        store_hbm_prefix_alignment=4,
        cache_transfer_granularity=4,
        groups=[dict(group_idx=0, block_size=2), dict(group_idx=1, block_size=4)],
    )
    tokens = list(range(1, 9))
    discovery.apply(0, store(hashes=(10, 20, 30, 40), tokens=tokens, medium="CPU"))
    # Each checkpoint descriptor is one hash unit; its actual state page spans four tokens.
    for h, parent, pair in [(20, 10, tokens[2:4]), (40, 30, tokens[6:8])]:
        discovery.apply(0, store(hashes=(h,), tokens=pair, parent=parent, group=1, medium="SSD"))
    discovery.heartbeat(0)
    router = RouterPolicy(cfg, discovery)
    router.update_metrics(metrics())
    assert router.decide(tokens).tier_tokens[0] == (0, 4, 3)  # Exact external N returns N-1.
    state.contract["store_use_eagle"] = True
    assert router.decide(tokens).tier_tokens[0] == (0, 0, 4)  # MTP drops the final LCM page.
    assert router.decide(tokens + [9]).tier_tokens[0] == (0, 4, 4)  # Interior boundary remains usable.
