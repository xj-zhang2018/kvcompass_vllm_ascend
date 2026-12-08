"""Model/topology retargeting uses observed layouts and never inherits a measured 9B beta vector."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest
from test_engine_state import layout

from kvcompass_ascend.config import Config
from kvcompass_ascend.engine_state import contract_digest, layout_contract, validate_contract


def generator():
    path = Path(__file__).resolve().parents[1] / "scripts/configure_from_log.py"
    spec = importlib.util.spec_from_file_location("configure_model_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("workers,tp", [(2, 4), (4, 2)])
@pytest.mark.parametrize("hybrid", [False, True])
def test_retarget_reads_all_actual_groups_for_dense_or_hybrid_models_and_dp_sizes(workers, tp, hybrid):
    source = Config()
    source.beta_ms_per_token = [0.07, 0.071, 0.072, 0.073]
    original = copy.deepcopy(source.to_dict())
    tool = generator()
    namespace = f"27b:weights-test:tp{tp}:bf16:template-test"
    target = tool.retarget_base(source, workers=workers, served_model="model27b", namespace=namespace)
    groups = [{"group_idx": 0, "kind": "full_attention", "block_size": 4}]
    if hybrid:
        groups += [
            {"group_idx": 1, "kind": "mamba", "block_size": 8},
            {"group_idx": 2, "kind": "mamba", "block_size": 8},
        ]
    lines = [
        "KVCOMPASS_LAYOUT "
        + json.dumps(
            dict(
                rank=r,
                rank_source="parallel_config.data_parallel_index",
                groups=groups,
                enable_prefix_caching=True,
                mamba_cache_mode="align",
                sparse_event_adapter=True,
            )
        )
        for r in range(workers)
    ]
    result = tool.generate_config(target, "\n".join(lines))
    assert source.to_dict() == original
    assert result.workers == workers and result.served_model == "model27b" and result.namespace == namespace
    assert result.beta_ms_per_token == [0.1] * workers and result.network_ms == [0.0] * workers
    assert result.affinity_enabled
    assert result.group_modes == ({0: "full", 1: "checkpoint", 2: "checkpoint"} if hybrid else {0: "full"})
    assert result.cut_mode == ("observed" if hybrid else "fixed")
    with pytest.raises(ValueError, match="every DP rank"):
        tool.generate_config(copy.deepcopy(target), "\n".join(lines[:-1]))


@pytest.mark.parametrize("fault", ["bound", "namespace", "workers", "admission"])
def test_retarget_rejects_reusing_bound_state_or_identity(cfg, fault):
    source = Config() if fault != "bound" else cfg
    workers, namespace = 2, "27b:tp4:weights-test"
    if fault == "namespace":
        namespace = source.namespace
    elif fault == "workers":
        workers = 0
    elif fault == "admission":
        source.affinity_admission_enabled = True
    original = copy.deepcopy(source.to_dict())
    with pytest.raises(ValueError):
        generator().retarget_base(source, workers=workers, served_model="model27b", namespace=namespace)
    assert source.to_dict() == original


@pytest.mark.parametrize("flags", [(False, False), (False, True), (False, None), (0, 0)])
def test_config_generation_preserves_explicit_pub_replay_mode(cfg, tmp_path, flags):
    cfg.engine_state_enabled = True
    lines = []
    for rank, flag in enumerate(flags):
        layout = dict(
            rank=rank,
            groups=[{"group_idx": 0, "kind": "full_attention", "block_size": 4}],
            enable_prefix_caching=True,
        )
        if flag is not None:
            layout["engine_state_enabled"] = flag
        lines.append("KVCOMPASS_LAYOUT " + json.dumps(layout))

    if flags[0] is False and flags[1] is False:
        candidate = generator().generate_config(cfg, "\n".join(lines))
        path = tmp_path / "pub.json"
        path.write_text(json.dumps(candidate.to_dict()), encoding="utf-8")
        assert candidate.engine_contract is None
        assert Config.load(path).engine_state_enabled is False
    else:
        with pytest.raises(ValueError, match="must agree on engine_state_enabled"):
            generator().generate_config(cfg, "\n".join(lines))


def test_config_generation_binds_offload_engine_state_scope(cfg, tmp_path):
    records = [
        dict(layout(rank), engine_state_enabled=True, engine_state_offload=True, sparse_event_adapter=True)
        for rank in range(cfg.workers)
    ]
    def log_text():
        return "\n".join("KVCOMPASS_LAYOUT " + json.dumps(record) for record in records)

    candidate = generator().generate_config(cfg, log_text())
    path = tmp_path / "engine-state-offload.json"
    path.write_text(json.dumps(candidate.to_dict()), encoding="utf-8")
    actual = Config.load(path)
    assert actual.engine_state_enabled and actual.engine_state_offload
    standalone = layout_contract(layout())
    assert standalone == layout_contract(dict(layout(), engine_state_offload=False))
    assert contract_digest(actual.engine_contract) != contract_digest(standalone)
    with pytest.raises(ValueError, match="engine_state_offload contract differs"):
        validate_contract(standalone, actual)
    records[-1].pop("engine_state_offload")
    with pytest.raises(ValueError, match="must agree on engine_state_offload"):
        generator().generate_config(cfg, log_text())


@pytest.mark.parametrize(
    "field,value", [("hbm_load_mode", "observe"), ("cpu_enabled", True), ("migration_enabled", True)]
)
def test_offload_engine_state_accepts_local_hbm_directory_only(cfg, field, value):
    cfg.engine_state_offload = True
    with pytest.raises(ValueError, match="offload EngineState requires engine_state_enabled"):
        cfg.validate()
    cfg.engine_state_enabled = True
    cfg.validate()
    setattr(cfg, field, value)
    with pytest.raises(ValueError, match="requires engine_state_enabled and HBM progress"):
        cfg.validate()
