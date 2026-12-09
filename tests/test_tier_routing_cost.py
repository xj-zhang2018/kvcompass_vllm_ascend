import json

import pytest
from conftest import store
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
        eagle_full_group_ids=[0], groups=[dict(group_idx=0, block_size=2)], cache_transfer_granularity=2,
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
