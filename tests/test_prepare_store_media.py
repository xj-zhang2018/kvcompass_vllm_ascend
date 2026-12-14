"""Capacity-only reference adaptation and actual MemCache allocation evidence."""

import hashlib
import json
from pathlib import Path

import pytest
from test_engine_state import layout
from test_store_reference import make_log

from kvcompass_ascend.engine_state import layout_contract


@pytest.fixture
def tool(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import prepare_store_media

    return prepare_store_media


@pytest.fixture
def original(tool, cfg, tmp_path):
    work = tmp_path / "original"
    work.mkdir()
    profile = tool.read_profile(make_log(work / "bootstrap"))
    cfg.served_model = profile["served_model"]
    cfg.engine_state_enabled = cfg.engine_state_offload = True
    cfg.cpu_enabled = cfg.ssd_enabled = True
    cfg.gamma_ms_per_token, cfg.ssd_gamma_ms_per_token = 0.011, 0.038
    cfg.engine_contract = layout_contract(
        dict(
            layout(),
            tp_size=profile["tensor_parallel_size"],
            global_dp_size=profile["workers"],
            capacity=dict(num_blocks=profile["pool_blocks"]),
            runtime_limits=profile["runtime_limits"],
            engine_state_offload=True,
            ssd_enabled=True,
            cache_transfer_granularity=4,
            eagle_full_group_ids=[],
            store_hbm_prefix_alignment=2,
            store_use_eagle=False,
        )
    )
    (work / "active.json").write_text(json.dumps(cfg.to_dict()))
    return work


@pytest.mark.parametrize("blocks", [44, 31, 65])
def test_preserve_inputs_and_derive_only_capacity(tool, original, tmp_path, blocks):
    source = (original / "active.json").read_bytes()
    baseline = (original / "bootstrap/vllm.log").read_bytes()
    log = make_log(tmp_path / "offonly", blocks=blocks)
    output = tmp_path / "derived"
    manifest = tool.prepare(original, log, output)
    assert (original / "active.json").read_bytes() == source
    assert (original / "bootstrap/vllm.log").read_bytes() == baseline
    assert (output / "bootstrap/vllm.log").read_bytes() == log.read_bytes()
    result = (output / "active.json").read_bytes()
    if blocks == 44:
        assert result == source
    expected = json.loads(source)
    expected["engine_contract"]["pool_blocks"] = blocks
    assert json.loads(result) == expected
    assert manifest["source_active_sha256"] == hashlib.sha256(source).hexdigest()
    assert manifest["reference_sha256"] == hashlib.sha256(log.read_bytes()).hexdigest()
    assert manifest["recalibrated"] is False
    assert json.loads((output / tool.RECEIPT).read_text()) == manifest
    (output / "active.previous").mkdir()
    assert tool.prepare(original, log, output) == manifest
    assert (output / "active.previous").is_dir()
    with pytest.raises(ValueError, match="separate"):
        tool.prepare(original, log, original)
    with pytest.raises(ValueError, match="original"):
        tool.prepare(output, log, tmp_path / "chained")


@pytest.mark.parametrize("tamper", ["active.json", "bootstrap/vllm.log", "media-reference.json"])
def test_refuse_inconsistent_output(tool, original, tmp_path, tamper):
    log = make_log(tmp_path / "offonly")
    output = tmp_path / "derived"
    output.mkdir()
    tool.prepare(original, log, output)
    (output / tamper).write_text("other contents")
    with pytest.raises(ValueError, match="output differs"):
        tool.prepare(original, log, output)
    assert (output / tamper).read_text() == "other contents"


@pytest.mark.parametrize("kwargs", [{"blocks": 0}, {"eager": True}, {"bad_rank": 1}])
def test_reject_bad_reference_before_publishing(tool, original, tmp_path, kwargs):
    log = make_log(tmp_path / "offonly", **kwargs)
    output = tmp_path / "derived"
    with pytest.raises(ValueError):
        tool.prepare(original, log, output)
    assert not output.exists()


def test_original_calibration_must_be_consistent(tool, original, tmp_path):
    make_log(original / "bootstrap", blocks=30)
    log = make_log(tmp_path / "offonly", blocks=30)
    with pytest.raises(ValueError, match="pool_blocks"):
        tool.prepare(original, log, tmp_path / "derived")


def test_allocation_log_accepts_repeated_workers_and_distinguishes_maxima(tool, tmp_path):
    log = tmp_path / "deploy.log"
    log.write_text(
        "ock.mmc.local_service.dram.size = 16GB\n"
        "After alignment 1GB, ock.mmc.local_service.hbm.size is 1073741824, "
        "ock.mmc.local_service.max.hbm.size is 3221225472\n"
        "After alignment 1GB, ock.mmc.local_service.dram.size is 0, "
        "ock.mmc.local_service.max.dram.size is 17179869184\n"
        "ock.mmc.local_service.hbm.size is 1073741824\n"
    )
    assert tool.read_allocations(log) == (1 << 30, 0)


@pytest.mark.parametrize(
    "rows",
    [
        "",
        "ock.mmc.local_service.max.hbm.size is 0",
        "ock.mmc.local_service.hbm.size is -1",
        "ock.mmc.local_service.hbm.size is 1GB",
        "ock.mmc.local_service.hbm.size is 0\nock.mmc.local_service.dram.size is 0",
    ],
)
def test_allocation_evidence_rejects_unknown_or_conflicting_sizes(tool, tmp_path, rows):
    log = tmp_path / "deploy.log"
    log.write_text("ock.mmc.local_service.dram.size is 17179869184\n" + rows)
    with pytest.raises(ValueError, match="MemCache"):
        tool.read_allocations(log)
