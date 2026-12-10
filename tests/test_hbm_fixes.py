"""Regression for audit findings, not tests that declare a reproduced defect a pass."""

import asyncio
import hashlib
import json
import math
from contextlib import contextmanager
from dataclasses import asdict
from types import SimpleNamespace as NS

import msgpack
import pytest
from conftest import remove, store

from kvcompass_ascend.batch_profile import install
from kvcompass_ascend.config import Config
from kvcompass_ascend.events import END_SEQ, Discovery, EventSubscriber
from kvcompass_ascend.index import ExactIndex
from kvcompass_ascend.policy import RouterPolicy


@pytest.mark.parametrize(
    "field",
    [
        "lambda_max",
        "tau_ms",
        "gamma_ms_per_token",
        "migration_window_s",
        "engine_state_timeout_s",
        "running_ms_per_request",
    ],
)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), True, "1"])
def test_invalid_cost_or_time_rejected_before_runtime(cfg, field, value):
    setattr(cfg, field, value)
    with pytest.raises(ValueError):
        cfg.validate()


@pytest.mark.parametrize(
    "field,value",
    [
        ("cuts", [2.5, 4]),
        ("cuts", [True, 4]),
        ("workers", 2.0),
        ("index_capacity", 10.5),
        ("engine_state_base_port", 65535),
    ],
)
def test_invalid_integer_geometry_rejected(cfg, field, value):
    setattr(cfg, field, value)
    with pytest.raises(ValueError):
        cfg.validate()


def test_nonstandard_json_numbers_rejected_even_in_unused_fields(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text('{"lambda_max":NaN}')
    with pytest.raises(ValueError, match="non-finite JSON"):
        Config.load(path)


def test_original_configuration_canonical_fingerprint_is_preserved(cfg):
    cfg.upstream = "http://127.0.0.1:2411"  # Historical control whose digest is pinned below.
    cfg.engine_state_enabled = True
    original = asdict(cfg)
    for key in (
        "engine_state_enabled",
        "ssd_enabled",
        "ssd_gamma_ms_per_token",
        "engine_state_offload",
        "engine_state_host",
        "engine_state_base_port",
        "engine_state_period_s",
        "engine_state_timeout_s",
        "engine_contract",
        "native_filter_bits",
        "hbm_load_mode",
        "hbm_load_model",
        "prefill_reservation_release",
        "affinity_native_pressure_guard",
        "affinity_native_gain_guard",
    ):
        original.pop(key)
    assert cfg.to_dict() == original
    # Frozen using the same control on the pre-tier branch (7c49a0d).
    assert cfg.fingerprint() == "9814c7438d3399748c1f6da8ce02acaa41a95ae093700ac61b097b2187b7af33"
    assert cfg.fingerprint() == hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest()


@pytest.mark.asyncio
@pytest.mark.parametrize("previously_fresh", [False, True])
@pytest.mark.parametrize("with_topic", [False, True])
async def test_historical_replay_cannot_renew_a_recovering_view_before_end(cfg, previously_fresh, with_topic):
    discovery = Discovery(cfg, ExactIndex(2))
    if previously_fresh:
        discovery.heartbeat(0)
    paused, resume = asyncio.Event(), asyncio.Event()

    class Socket:
        count = 0

        async def send_multipart(self, frames):
            pass

        async def recv_multipart(self):
            self.count += 1
            topic_frame = [cfg.topic.encode()] if with_topic else []
            if self.count == 1:
                external = ["BlockStored", [30], None, [5, 6], 2, None, "cpu", None]
                payload = msgpack.packb([1.0, [store(), external, store(group=1)], 0], use_bin_type=True)
                return [b"", *topic_frame, (0).to_bytes(8, "big"), payload]
            if self.count == 2:
                paused.set()
                await resume.wait()
                payload = msgpack.packb(
                    [2.0, [remove([10, 20]), remove([10, 20], group=1)], 0], use_bin_type=True
                )
                return [b"", *topic_frame, (1).to_bytes(8, "big"), payload]
            return [b"", *([b""] if with_topic else []), END_SEQ, b""]

        def setsockopt(self, *args):
            pass

        def connect(self, *args):
            pass

        def close(self):
            pass

    sub = object.__new__(EventSubscriber)
    sub.cfg, sub.discovery, sub.rank = cfg, discovery, 0
    sub.sequence, sub.last_timestamp = -1, 0.0
    sub.context = NS(socket=lambda *args: Socket())
    task = asyncio.create_task(sub.replay())
    try:
        await asyncio.wait_for(paused.wait(), timeout=1)
        assert discovery.ranks[0].published
        assert discovery.counters["unsupported_medium"] == 1
        assert not discovery.fresh(0)
        assert RouterPolicy(cfg, discovery).lookup([1, 2, 3, 4, 5])[0] == [0, 0]
    finally:
        resume.set()
        await task
    assert discovery.fresh(0) and not discovery.ranks[0].published


@pytest.mark.parametrize("fault", ["construct", "enter", "exit", "native"])
def test_profiler_faults_never_skip_or_repeat_native_forward(fault):
    calls = []

    class Runner:
        def __init__(self):
            self.vllm_config = NS(
                speculative_config=None, parallel_config=NS(enable_dbo=False, data_parallel_index=0)
            )
            self.input_batch = NS(
                num_reqs=1, req_ids=["r"], num_computed_tokens_cpu=[0], num_prompt_tokens=[2]
            )

        def execute_model(self, scheduler_output):
            return self._model_forward(1)

        def _model_forward(self, num_tokens_padded):
            calls.append(1)
            if fault == "native":
                raise ArithmeticError("original")
            return "native-result"

        def _dummy_run(self):
            return self._model_forward(1)

    @contextmanager
    def scope():
        if fault == "enter":
            raise RuntimeError("enter")
        try:
            yield
        finally:
            if fault in ("exit", "native"):
                raise RuntimeError("exit")

    def record(name):
        if fault == "construct":
            raise RuntimeError("construct")
        return scope()

    install(
        Runner, get_context=lambda: NS(cudagraph_runtime_mode=NS(name="NONE"), num_tokens=1), record=record
    )
    runner = Runner()
    output = NS(num_scheduled_tokens={"r": 1}, total_num_scheduled_tokens=1)
    if fault == "native":
        with pytest.raises(ArithmeticError, match="original"):
            runner.execute_model(output)
    else:
        assert runner.execute_model(output) == "native-result"
    assert calls == [1] and runner._kvcompass_profile_schedule is None


def test_score_defensively_rejects_corrupted_nonfinite_state(cfg, discovery):
    policy = RouterPolicy(cfg, discovery)
    policy.reservations["bad"] = (0, math.inf)
    with pytest.raises(ValueError, match="non-finite"):
        policy.decide([1, 2, 3])
