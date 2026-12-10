"""A stale offload measurement can supply launch hints but cannot bind a new experiment."""

import asyncio
import json
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_engine_state import DirectClient, layout

from kvcompass_ascend.config import Config
from kvcompass_ascend.engine_state import EngineRegistry, LayoutContractMismatch
from kvcompass_ascend.engine_subscriber import EngineStateSubscriber
from kvcompass_ascend.events import Discovery
from kvcompass_ascend.index import ExactIndex
from kvcompass_ascend.readiness import assess


def test_probe_rebuilds_measurement_when_given_old_config(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import probe_chunked_store as tool

    stale = tmp_path / "prior.json"
    stale.write_text(
        json.dumps(
            dict(
                engine_state_offload=True,
                ssd_enabled=False,
                served_model="old",
                workers=2,
                engine_contract=dict(tensor_parallel_size=4, pool_blocks=1),
                beta_ms_per_token=[99, 99],
            )
        )
    )
    original = stale.read_bytes()
    work = tmp_path / "run"
    monkeypatch.setenv("SERVED_MODEL_NAME", "current")
    monkeypatch.delenv("TP_SIZE", raising=False)
    monkeypatch.delenv("DP_SIZE", raising=False)
    monkeypatch.setattr(sys, "argv", ["probe", "--config", str(stale), "--work", str(work)])
    phases, measured = [], []
    rows = [
        dict(
            layout(rank=r),
            vllm_version="0.30.0",
            engine_state_event_source="local_block_pools",
            ascend_store_kv_events=False,
            engine_state_offload=True,
            engine_state_enabled=True,
            ssd_enabled=True,
            cache_transfer_granularity=4,
            eagle_full_group_ids=[],
            sparse_event_adapter=True,
        )
        for r in range(2)
    ]

    @contextmanager
    def server(phase, root, cfg_path, *args):
        phases.append((phase, cfg_path))
        directory = root / phase
        directory.mkdir()
        (directory / "vllm.log").write_text("\n".join("KVCOMPASS_LAYOUT " + json.dumps(r) for r in rows))
        yield directory, None

    monkeypatch.setattr(tool, "server", server)
    monkeypatch.setattr(tool, "StorePool", lambda: nullcontext(SimpleNamespace(counters=lambda: {})))
    monkeypatch.setattr(tool, "wait_for_measurement", lambda *args, **kwargs: None)
    monkeypatch.setattr(tool, "probe", lambda cfg, *args: measured.append(cfg))
    tool.main()
    assert phases == [("bootstrap", None), ("measure", work / "measure.json")]
    assert measured[0].workers == 2 and measured[0].served_model == "current"
    assert measured[0].engine_contract["pool_blocks"] != 1 and measured[0].beta_ms_per_token == [0.1, 0.1]
    assert tool.os.environ["TP_SIZE"] == "4" and stale.read_bytes() == original


@pytest.mark.asyncio
async def test_mismatch_is_reported_once_and_recovers_when_engine_changes(cfg, monkeypatch):
    expected = EngineRegistry(layout())
    changed = layout()
    changed["model_identity"]["dtype"] = "other"
    client = DirectClient(EngineRegistry(changed))
    cfg.engine_contract = expected.contract
    discovery = Discovery(cfg, ExactIndex(cfg.workers), require_layout=True)
    subscriber = EngineStateSubscriber(cfg, discovery, 0, client=client)
    sleeps = []

    async def advance(delay):
        if discovery.fresh(0):
            raise asyncio.CancelledError()
        sleeps.append(delay)
        state = discovery.ranks[0]
        assert state.error_kind == "contract_mismatch"
        assert "rank 0" in state.error and "contract.model_identity.dtype" in state.error
        assert "other" in state.error and "bf16" in state.error
        assert discovery.invalidations[0] == {"engine_state_bootstrap": 1}
        state.reset_at -= 1000
        discovery.expire()
        assert discovery.ranks[0].error_kind == "contract_mismatch"
        if len(sleeps) == 2:
            client.registry = expected
        assert len(sleeps) <= 2

    monkeypatch.setattr(asyncio, "sleep", advance)
    with pytest.raises(asyncio.CancelledError):
        await subscriber.run()
    assert discovery.ranks[0].error_kind is None and discovery.fresh(0)


def test_measure_wait_exits_immediately_on_other_rank_contract_mismatch(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import first_run_store_tiers as workflow

    cfg = Config()
    reason = "rank 2 differs from configured contract: contract.pool_blocks: expected=100, actual=102"
    status = dict(
        updated_at=time.time(),
        config_sha256=cfg.fingerprint(),
        mode="active",
        discovery=dict(ranks=[{}, {}, dict(state_error_kind="contract_mismatch", state_error=reason)]),
    )
    path = tmp_path / "status.json"
    path.write_text(json.dumps(status))
    monkeypatch.setattr(time, "sleep", lambda *_: pytest.fail("permanent mismatch was retried"))
    with pytest.raises(LayoutContractMismatch, match="rank 2.*pool_blocks"):
        workflow.wait_for_measurement(path, cfg, rank=0, timeout=1800)
    cfg_path = tmp_path / "measure.json"
    cfg_path.write_text(json.dumps(cfg.to_dict()))
    monkeypatch.setattr(workflow, "run", lambda *_: pytest.fail("fixture started before layout verification"))
    with pytest.raises(LayoutContractMismatch, match="rank 2.*pool_blocks"):
        workflow.collect(tmp_path, tmp_path, None, cfg_path, [128], 17, 0, 3, startup_timeout=1800)
    assert assess(status, expected_config=cfg)["layout_errors"] == [reason]
    status["config_sha256"] = "other config"
    assert not assess(status, expected_config=cfg)["layout_errors"]
