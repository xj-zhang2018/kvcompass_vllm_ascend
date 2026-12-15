"""Calibration receives must survive retirement without leaking into other requests or normal routing."""

from types import SimpleNamespace as NS

import pytest
from test_store_progress import scheduler_with_progress

from kvcompass_ascend import measure_receive
from kvcompass_ascend.engine_state import EngineStateServer
from kvcompass_ascend.measure_receive import read_receive, validate_receive
from kvcompass_ascend.store_media import MODE_ENV, SHM, SHM_FULL

QUERY = dict(op="measure_receive", request_id="remote", epoch="engine-0")
EXPECTED = (0, "engine-0", "remote", 1, 100_000_000, 11, 4)


def prepare(monkeypatch, media=SHM, *, passthrough=True, routing="baseline"):
    monkeypatch.setenv(MODE_ENV, media)
    monkeypatch.setenv("KVCOMPASS_ACTIVE_PASSTHROUGH", str(int(passthrough)))
    monkeypatch.setenv("KVCOMPASS_INPROCESS_MODE", "active")
    clock = NS(now=1_000_000)
    monkeypatch.setattr(measure_receive, "time", NS(monotonic_ns=lambda: clock.now))
    scheduler, registry = scheduler_with_progress(monkeypatch, routing)
    return scheduler, registry, clock


def complete(scheduler, *, rid="remote", failed=False, invalid=False):
    result = NS(
        finished_recving={rid},
        failed_recving={rid} if failed else set(),
        invalid_block_ids={1} if invalid else set(),
    )
    scheduler.update_from_output(scheduler_output=None, model_runner_output=NS(kv_connector_output=result))


@pytest.mark.parametrize("media", [SHM, SHM_FULL])
async def test_single_token_receive_is_available_after_finish(cfg, monkeypatch, unused_tcp_port, media):
    scheduler, registry, clock = prepare(monkeypatch, media)
    cfg.engine_state_base_port = unused_tcp_port
    server = EngineStateServer(registry, unused_tcp_port)
    server.start()
    try:
        assert await read_receive(cfg, *EXPECTED) is None
        assert scheduler.schedule() == "allocated"
        assert not registry.progress["available"]
        clock.now += 500_000
        scheduler.update_from_output(None, NS(kv_connector_output=None))
        assert await read_receive(cfg, *EXPECTED) is None
        clock.now += 2_000_001
        complete(scheduler)
        clock.now += 3_000_000
        assert scheduler.schedule() == "promoted"
        scheduler.request.status.name = "FINISHED_LENGTH_CAPPED"
        scheduler.requests.clear()
        scheduler.update_from_output(None, NS(kv_connector_output=None))
        receipt = await read_receive(cfg, *EXPECTED)
        assert receipt == dict(
            rank=0,
            engine_epoch="engine-0",
            request_id="remote",
            prompt_tokens=11,
            external_tokens=4,
            started_ns=1_000_000,
            completed_ns=3_500_001,
            load_elapsed_ms=2.500001,
        )
        assert validate_receive(receipt, *EXPECTED) == receipt
        with pytest.raises(ValueError, match="stale_or_unrelated"):
            await read_receive(cfg, 0, "engine-0", "rem", *EXPECTED[3:])
        with pytest.raises(ValueError, match="receive allocation"):
            await read_receive(cfg, *EXPECTED[:3], 1_000_001, *EXPECTED[4:])
        scheduler.local.reset_prefix_cache()
        with pytest.raises(ValueError, match="stale_or_unrelated"):
            await read_receive(cfg, *EXPECTED)
    finally:
        server.close()


@pytest.mark.parametrize(
    "fault",
    ["cancelled", "failed", "invalid", "duplicate", "reallocated", "preempt", "retired", "replaced"],
)
def test_ambiguous_or_failed_receives_are_rejected(monkeypatch, fault):
    scheduler, registry, clock = prepare(monkeypatch)
    scheduler.schedule()
    clock.now += 500_000
    if fault == "cancelled":
        scheduler.cancelled = True
    elif fault == "retired":
        scheduler.requests.clear()
    elif fault == "replaced":
        scheduler.requests["remote"] = NS(request_id="remote")
    elif fault == "reallocated":
        scheduler.schedule()
    complete(scheduler, failed=fault == "failed", invalid=fault == "invalid")
    if fault == "duplicate":
        complete(scheduler)
    if fault == "preempt":
        scheduler.request.num_preemptions = 1
        scheduler.schedule()
    assert registry.request(QUERY)["error"]


def test_unrelated_connector_completion_does_not_supply_a_time(monkeypatch):
    scheduler, registry, clock = prepare(monkeypatch)
    scheduler.schedule()
    clock.now += 500_000
    complete(scheduler, rid="other")
    assert registry.request(QUERY)["receive"]["completed_ns"] is None
    assert registry.request(dict(QUERY, request_id="other"))["error"]
    assert registry.request(dict(QUERY, epoch="previous"))["error"]


def test_overlapping_allocations_cannot_reuse_or_replace_an_interval(monkeypatch):
    scheduler, registry, _ = prepare(monkeypatch)
    scheduler.schedule()
    other = NS(request_id="other", status=NS(name="WAITING"), num_prompt_tokens=11)
    scheduler.kv_cache_manager.allocate_slots(
        other, 0, num_external_computed_tokens=4, delay_cache_blocks=True
    )
    assert registry.request(QUERY)["error"] == "stale_or_unrelated_receive"
    assert registry.request(dict(QUERY, request_id="other"))["error"] == "overlapping_receives"


@pytest.mark.parametrize("hook", ["update", "cache"])
@pytest.mark.parametrize("failed", [False, True])
def test_native_confirmation_survives_consumed_connector_output(monkeypatch, hook, failed):
    scheduler, registry, clock = prepare(monkeypatch)
    scheduler.schedule()
    clock.now += 400_000
    scheduler.finished_recving_kv_req_ids.add("remote")
    if failed:
        scheduler.failed_recving_kv_req_ids = {"remote"}
    if hook == "update":
        scheduler.update_from_output(None, NS(kv_connector_output=None))
        clock.now += 900_000
    assert scheduler.schedule() == "promoted"
    assert not scheduler.finished_recving_kv_req_ids
    reply = registry.request(QUERY)
    if failed:
        assert reply["error"] == "failed_receive"
    else:
        assert validate_receive(reply["receive"], *EXPECTED)["load_elapsed_ms"] == 0.4


@pytest.mark.parametrize(
    "changes",
    [
        dict(rank=False),
        dict(rank=1),
        dict(prompt_tokens=11.0),
        dict(external_tokens=5),
        dict(engine_epoch="other"),
        dict(request_id="other"),
        dict(started_ns=0),
        dict(completed_ns=100_000_001),
        dict(completed_ns=1_000_000),
        dict(completed_ns=None),
        dict(load_elapsed_ms=0.501),
        dict(load_elapsed_ms=True),
        dict(error="failed_receive"),
    ],
)
def test_offline_receive_validation_rejects_mismatched_evidence(monkeypatch, changes):
    scheduler, registry, clock = prepare(monkeypatch)
    scheduler.schedule()
    clock.now += 500_000
    complete(scheduler)
    record = registry.request(QUERY)["receive"]
    assert validate_receive(record, *EXPECTED)["load_elapsed_ms"] == 0.5
    with pytest.raises(ValueError):
        validate_receive(dict(record, **changes), *EXPECTED)


@pytest.mark.parametrize(
    "options", [dict(media="hbm-dram-ssd"), dict(passthrough=False), dict(routing="adaptive")]
)
def test_legacy_and_routing_services_have_no_measurement_state(monkeypatch, options):
    scheduler, registry, _ = prepare(monkeypatch, **options)
    assert scheduler.schedule() == "allocated"
    complete(scheduler)
    assert not hasattr(registry, "measure_receive")
    assert registry.request(QUERY)["error"] == "unsupported_operation"
