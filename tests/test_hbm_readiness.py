"""Startup produces evidence without a bootstrap inference, and metadata loss recovers in-place."""

import asyncio
import copy
import json
import os
import sys
import time

import pytest
from test_active import active
from test_engine_state import DirectClient, cached, layout
from test_inprocess import source_type

from kvcompass_ascend.engine_state import EngineRegistry
from kvcompass_ascend.engine_subscriber import EngineStateSubscriber
from kvcompass_ascend.events import Discovery
from kvcompass_ascend.index import ExactIndex
from kvcompass_ascend.readiness import assess
from kvcompass_ascend.vllm_plugin import install


@pytest.mark.asyncio
async def test_eager_registration_needs_no_inference(cfg, tmp_path):
    cls = source_type()
    made = []

    def factory(client, audit):
        made.append(client)
        return None

    install(cls, factory, eager=True)
    client = cls()
    assert made == [client] and client.reqs_in_flight == {}


@pytest.fixture
def readiness_proc(tmp_path, monkeypatch):
    """Use the real Linux process on deployment hosts, a procfs sample on macOS."""
    if sys.platform == "darwin":
        from kvcompass_ascend import readiness

        proc = tmp_path / "proc"
        pid = str(os.getpid())
        (proc / pid).mkdir(parents=True)
        (proc / "stat").write_text(f"btime {int(time.time()) - 100}\n")
        (proc / pid / "stat").write_text(f"{pid} (python) S " + "0 " * 18 + "1\n")
        monkeypatch.setattr(readiness, "Path", lambda path: proc / path.removeprefix("/proc/"))


def test_readiness_refuses_wrong_config_mode_stale_disabled_or_wrong_native(cfg, tmp_path, readiness_proc):
    client, state = active(cfg, tmp_path)
    state.attach_client(client)
    status = state.snapshot()
    assert assess(status, expected_config=cfg)["passed"]
    if os.name == "posix":
        assert not assess(dict(status, pid=-1), expected_config=cfg)["passed"]
        assert not assess(dict(status, started_at=0), expected_config=cfg)["passed"]
    for field, value in (
        ("updated_at", time.time() - 60),
        ("effective_active", False),
        ("mode", "shadow"),
        ("last_error", "incomplete engine state"),
        ("config_sha256", "other"),
    ):
        changed = copy.deepcopy(status)
        changed[field] = value
        assert not assess(changed, expected_config=cfg)["passed"]
    native = copy.deepcopy(cfg)
    native.index_backend = "native"
    native.native_filter_bits = 16
    status["config_sha256"] = native.fingerprint()
    assert not assess(status, expected_config=native)["passed"]


def test_offload_readiness_requires_matching_engine_state_scope(cfg, tmp_path, readiness_proc):
    client, state = active(cfg, tmp_path)
    state.attach_client(client)
    status = state.snapshot()
    cfg.engine_state_enabled = cfg.engine_state_offload = True
    status.update(config_sha256=cfg.fingerprint(), engine_state_enabled=True)
    assert not assess(status, expected_config=cfg)["checks"]["offload_scope"]
    status["engine_state_offload"] = True
    assert assess(status, expected_config=cfg)["passed"]


@pytest.mark.asyncio
async def test_api_local_clear_restores_from_same_epoch_without_new_events(cfg, monkeypatch, tmp_path):
    from conftest import store

    cfg.engine_state_enabled, cfg.engine_state_period_s = True, 0.001
    registry = EngineRegistry(layout())
    registry.ingest([store(), store(group=1)])
    discovery = Discovery(cfg, ExactIndex(2), require_layout=True)
    subscriber = EngineStateSubscriber(cfg, discovery, 0, client=DirectClient(registry))
    task = asyncio.create_task(subscriber.run())
    try:
        for _ in range(300):
            if discovery.fresh(0):
                break
            await asyncio.sleep(0.001)
        assert cached(discovery) == [4, 0]
        generation = discovery.ranks[0].recovery_generation
        revision = registry.revision
        discovery.clear_rank(0, "local_capacity_clear")
        assert not discovery.fresh(0)
        for _ in range(300):
            if discovery.fresh(0):
                break
            await asyncio.sleep(0.001)
        assert discovery.fresh(0) and cached(discovery) == [4, 0]
        assert registry.revision == revision
        assert discovery.ranks[0].recovery_generation > generation
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def test_operator_nonce_clears_only_api_metadata_and_is_not_repeated(cfg, monkeypatch, tmp_path):
    nonce = tmp_path / "recovery"
    monkeypatch.setenv("KVCOMPASS_RECOVERY_REQUEST_FILE", str(nonce))
    client, state = active(cfg, tmp_path)
    cfg.engine_state_enabled = True
    nonce.write_text("request-1")
    state.poll_control()
    assert state.counters["metadata_recovery_requests"] == 1
    assert state.last_recovery_nonce == "request-1"
    assert not any(state.discovery.fresh(rank) for rank in range(cfg.workers))
    state.poll_control()
    assert state.counters["metadata_recovery_requests"] == 1
    assert not client.reqs_in_flight
    state.flush()
    assert json.loads(state.status_path.read_text())["last_recovery_nonce"] == "request-1"
