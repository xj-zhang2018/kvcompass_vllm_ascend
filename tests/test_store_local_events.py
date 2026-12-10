"""Exercise EngineCore HBM events with AscendStore's optional event path disabled."""

import json
from types import SimpleNamespace as NS

import pytest
from test_engine_events import source_pool
from test_engine_state import layout
from test_v023 import offload_scheduler

from kvcompass_ascend.engine_events import enable_local_pool_events, install_pool_event_adapter
from kvcompass_ascend.engine_observer import install_engine_state
from kvcompass_ascend.engine_state import layout_contract


@pytest.mark.parametrize("tiers", [False, True])
def test_offload_engine_installs_split_in_measurement_and_production(tiers, monkeypatch):
    monkeypatch.setattr(
        "kvcompass_ascend.store_tiers.install_store_tier_observer", lambda *args: NS(close=lambda: None)
    )
    scheduler = offload_scheduler()
    scheduler.need_mamba_block_aligned_split = True
    scheduler.num_prefill_lookahead = 1
    scheduler._mamba_block_aligned_split = lambda req, n, local, external: n
    pool = scheduler.connector.connector_scheduler
    pool.cache_transfer_granularity = 2
    pool.use_layerwise = pool.layerwise_offload = pool.tp_mismatch = pool.save_decode_cache = False
    pool.kv_role = "kv_both"
    pool.grouped_block_size = [2, 2]
    pool.build_connector_meta = lambda output: None
    record = dict(
        layout(),
        engine_state_offload=True,
        vllm_version="0.30.0+ascend",
        ssd_enabled=tiers,
        cache_transfer_granularity=2,
        eagle_full_group_ids=[],
    )
    registry = install_engine_state(scheduler, record, start_server=False)
    expected = {"transfer_granularity": 2, "tail_tokens": 1}
    assert registry.contract["store_checkpoint_split"] == expected
    assert pool.build_connector_meta._kvcompass_store_checkpoint_progress
    assert layout_contract(dict(record, ssd_enabled=False))["store_checkpoint_split"] == expected
    request = NS(
        num_computed_tokens=2,
        num_tokens=5,
        num_prompt_tokens=5,
        has_encoder_inputs=False,
        num_output_placeholders=0,
    )
    assert scheduler._mamba_block_aligned_split(request, 3) == 2


def test_native_block_pool_reports_both_prefill_chunks_without_connector_events():
    scheduler = offload_scheduler()
    scheduler.kv_events_config = NS(enable_kv_cache_events=False, publisher="null")
    scheduler.enable_kv_cache_events = False
    connector = scheduler.connector.connector_scheduler
    connector.enable_kv_events = False
    manager = scheduler.kv_cache_manager
    manager.enable_kv_cache_events = False
    pool, api, _ = source_pool()
    pool.hash_block_size = 320
    pool.enable_kv_cache_events = scheduler.local.enable_kv_cache_events = False
    pool.reset_prefix_cache = lambda: True
    manager.block_pool = pool
    manager.coordinator = NS(single_type_managers=[NS(block_pool=pool), NS(block_pool=scheduler.local)])

    def drain():
        events, pool.kv_event_queue = pool.kv_event_queue, []
        return events

    manager.take_events = drain
    enable_local_pool_events(scheduler, {pool, scheduler.local})
    assert (
        manager.enable_kv_cache_events
        and pool.enable_kv_cache_events
        and scheduler.local.enable_kv_cache_events
    )
    assert not scheduler.enable_kv_cache_events and not connector.enable_kv_events
    assert not scheduler.kv_events_config.enable_kv_cache_events
    install_pool_event_adapter(pool, {}, full_groups={0}, api=api)
    record = dict(layout(), engine_state_offload=True)
    record["groups"][0]["block_size"] = 320
    registry = install_engine_state(scheduler, record, start_server=False)
    tokens = list(range(5761))
    hashes = [i.to_bytes(32, "big") for i in range(1, 19)]
    req = NS(all_token_ids=tokens, block_hashes=hashes, lora_request=None, session_id=None)
    blocks = [NS(is_null=False, block_hash=None) for _ in hashes]

    for start, end in ((0, 4096 // 320), (4096 // 320, len(tokens) // 320)):
        pool.cache_full_blocks(req, blocks, start, end, 320, 0)
        emitted = manager.take_events()
        assert emitted[0].block_hashes == hashes[start:end]
        assert [node["hash"] for node in registry.nodes.values()] == hashes[:end]
        assert not pool.kv_event_queue and registry.error is None
    assert len(pool.actual_hashes) == 18


@pytest.mark.parametrize(
    "global_events,publisher,connector_events",
    [(True, "null", False), (False, "zmq", False), (False, "null", True)],
)
def test_local_mode_rejects_mixed_global_or_connector_events(global_events, publisher, connector_events):
    scheduler = offload_scheduler()
    scheduler.enable_kv_cache_events = global_events
    scheduler.kv_events_config = NS(enable_kv_cache_events=global_events, publisher=publisher)
    scheduler.connector.connector_scheduler.enable_kv_events = connector_events
    scheduler.local.enable_kv_cache_events = False
    with pytest.raises(ValueError, match="disabled AscendStore events"):
        enable_local_pool_events(scheduler, {scheduler.local})
    assert not scheduler.local.enable_kv_cache_events


@pytest.mark.parametrize("trace", [False, True])
def test_store_trace_preserves_native_multichunk_outputs_and_distinguishes_absent_metadata(
    monkeypatch, trace
):
    scheduler = offload_scheduler()
    rid = "native-request"
    steps = []
    for count, start, end, target in ((4096, 0, 3840, 4096), (1665, 3840, 5760, 5761)):
        step = NS(
            scheduled_new_reqs=[NS(req_id=rid)] if start == 0 else [],
            scheduled_cached_reqs=NS(req_ids=[rid] if start else []),
            num_scheduled_tokens={rid: count},
            kv_connector_metadata=NS(
                requests=[
                    NS(
                        req_id=rid,
                        can_save=True,
                        save_start_token=start,
                        save_end_token=end,
                        target_token_len=target,
                        block_hashes=["private"],
                    )
                ]
            ),
        )
        steps.append(step)
    steps.append(
        NS(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=NS(req_ids=[rid]),
            num_scheduled_tokens={rid: 1},
            kv_connector_metadata=None,
        )
    )
    native = iter(steps)
    scheduler.schedule = lambda: next(native)
    monkeypatch.setenv("KVCOMPASS_TRACE_STORE_STEPS", "1" if trace else "0")
    logs = []
    monkeypatch.setattr("kvcompass_ascend.engine_observer.LOG.info", lambda fmt, raw: logs.append(fmt % raw))
    registry = install_engine_state(
        scheduler, dict(layout(rank=1), engine_state_offload=True), start_server=False
    )
    for expected in steps:
        assert scheduler.schedule() is expected
    assert registry.error is None
    if not trace:
        assert not logs
        return
    rows = [json.loads(line.removeprefix("KVCOMPASS_STORE_STEP ")) for line in logs]
    assert [row["phase"] for row in rows] == ["new", "running", "running"]
    assert [row["scheduled_tokens"] for row in rows] == [4096, 1665, 1]
    assert all(row["request_id"] == rid and row["rank"] == 1 for row in rows)
    assert rows[0]["saves"] == [
        dict(can_save=True, save_start_token=0, save_end_token=3840, target_token_len=4096)
    ]
    assert rows[1]["saves"] == [
        dict(can_save=True, save_start_token=3840, save_end_token=5760, target_token_len=5761)
    ]
    assert rows[2]["saves"] == []


def test_store_trace_sink_failure_does_not_abort_native_step(monkeypatch):
    scheduler = offload_scheduler()
    expected = NS(
        num_scheduled_tokens={"id": 1},
        scheduled_new_reqs=[NS(req_id="id")],
        scheduled_cached_reqs=NS(req_ids=[]),
        kv_connector_metadata=None,
    )
    scheduler.schedule = lambda: expected
    monkeypatch.setenv("KVCOMPASS_TRACE_STORE_STEPS", "1")

    def fail(*args):
        raise OSError("unavailable log sink")

    monkeypatch.setattr("kvcompass_ascend.engine_observer.LOG.info", fail)
    registry = install_engine_state(scheduler, dict(layout(), engine_state_offload=True), start_server=False)
    assert scheduler.schedule() is expected and registry.error is None
