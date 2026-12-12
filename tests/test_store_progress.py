"""EngineCore offload observations must preserve native schedules and admissions."""

import time
from types import SimpleNamespace as NS

import msgpack
import pytest
from test_engine_state import DirectClient, layout
from test_tier_routing_cost import enable_tiers
from test_v023 import offload_scheduler

from kvcompass_ascend.engine_observer import install_engine_state
from kvcompass_ascend.engine_state import EngineRegistry
from kvcompass_ascend.engine_subscriber import EngineStateSubscriber
from kvcompass_ascend.events import Discovery
from kvcompass_ascend.index import ExactIndex
from kvcompass_ascend.store_progress import StoreProgress


def request(rid, status, computed, inflight=0):
    return NS(
        request_id=rid,
        status=NS(name=status),
        num_prompt_tokens=11,
        num_computed_tokens=computed,
        num_in_flight_tokens=inflight,
        num_preemptions=0,
    )


def scheduler_with_progress(monkeypatch, mode):
    monkeypatch.setenv("KVCOMPASS_STORE_ROUTING", mode)
    scheduler = offload_scheduler()
    scheduler.request.num_prompt_tokens = 11
    scheduler.request.num_computed_tokens = 6
    scheduler.request.num_in_flight_tokens = 0
    scheduler.requests = {"remote": scheduler.request}
    scheduler.need_mamba_block_aligned_split = False
    scheduler.connector.connector_scheduler.cache_transfer_granularity = 2
    record = dict(layout(), engine_state_offload=True, vllm_version="0.30.0+ascend")
    registry = install_engine_state(scheduler, record, start_server=False)
    return scheduler, registry


@pytest.mark.parametrize("mode", ["adaptive", "phases"])
async def test_async_receive_uses_actual_external_suffix_and_preserves_admission(cfg, monkeypatch, mode):
    clock = NS(now=10.0)
    monkeypatch.setattr("kvcompass_ascend.store_progress.time", NS(monotonic=lambda: clock.now))
    scheduler, registry = scheduler_with_progress(monkeypatch, mode)
    cfg.engine_state_enabled = cfg.engine_state_offload = True
    discovery = Discovery(cfg, ExactIndex(cfg.workers), require_layout=True)
    samples = []
    sub = EngineStateSubscriber(
        cfg, discovery, 0, client=DirectClient(registry), on_progress=lambda _, value: samples.append(value)
    )
    assert scheduler.schedule() == "allocated"
    await sub.restore()
    active = samples[-1]
    assert active["schema"] == "store-progress-v1" and active["engine_epoch"] == registry.epoch
    assert active["loading_count"] == 1 and active["loading_tokens"] == 4
    assert active["remaining_prefill_tokens"] == 5
    row = active["requests"][0]
    assert row["phase"] == "loading" and row["request_id"] == "remote"
    assert row["external_tokens"] == 4 and row["load_elapsed_ms"] is None
    assert not registry.nodes

    clock.now += 0.125
    done = NS(finished_recving={"remote"}, invalid_block_ids=set())
    scheduler.update_from_output(scheduler_output=None, model_runner_output=NS(kv_connector_output=done))
    await sub.poll()
    finished = samples[-1]
    assert finished["loading_count"] == finished["loading_tokens"] == 0
    assert finished["requests"][0]["load_elapsed_ms"] == pytest.approx(125)
    assert finished["requests"][0]["phase"] == "prefill"
    assert not registry.nodes
    assert scheduler.schedule() == "promoted"
    assert registry.nodes and registry.error is None

    clock.now += 0.5
    scheduler.request.status.name = "RUNNING"
    scheduler.request.num_computed_tokens = 18
    scheduler.request.num_in_flight_tokens = 4
    scheduler.update_from_output(None, NS(kv_connector_output=None))
    await sub.poll()
    decode = samples[-1]
    assert decode["requests"][0]["load_elapsed_ms"] == pytest.approx(125)
    assert decode["decode_count"] == 1 and decode["decode_context_tokens"] == 14
    assert decode["remaining_prefill_tokens"] == 0
    assert active["requests"][0]["load_elapsed_ms"] is None


def test_decode_cadence_excludes_prefill_idle_and_connector_only_steps(monkeypatch):
    clock = NS(now=5.0)
    monkeypatch.setattr("kvcompass_ascend.store_progress.time", NS(monotonic=lambda: clock.now))
    scheduler, registry = scheduler_with_progress(monkeypatch, "adaptive")
    running = request("r", "RUNNING", 14, 4)
    scheduler.requests = {"r": running, "w": request("w", "WAITING", 0)}

    def complete(scheduled):
        clock.now += 0.0625
        scheduler.update_from_output(NS(num_scheduled_tokens=scheduled), NS(kv_connector_output=None))
        return registry.progress

    first = complete({"r": 4})
    assert first["requests"][0]["phase"] == "prefill"
    assert first["requests"][1]["phase"] == "waiting"
    assert first["remaining_prefill_tokens"] == 12
    running.num_computed_tokens += 1
    assert complete({"r": 1})["step_ms"] is None  # Completed final prompt position.
    assert complete({"r": 4})["step_ms"] is None
    assert complete({"r": 4})["step_ms"] == pytest.approx(62.5)
    assert complete({"r": 4, "w": 1})["step_ms"] is None
    assert complete({"r": 4})["step_ms"] is None
    assert complete({})["step_ms"] is None
    clock.now += 30
    assert complete({"r": 4})["step_ms"] is None
    running.status.name = "FINISHED_ABORTED"
    assert complete({"r": 4})["step_ms"] is None
    assert registry.progress["decode_count"] == 0


def test_decode_step_keeps_actual_participants_and_time_across_mixed_polls(monkeypatch):
    clock = NS(now=5.0)
    monkeypatch.setattr("kvcompass_ascend.store_progress.time", NS(monotonic=lambda: clock.now))
    scheduler, registry = scheduler_with_progress(monkeypatch, "adaptive")
    scheduler.requests = {rid: request(rid, "RUNNING", 16) for rid in ("a", "b", "c")}
    scheduler.requests["p"] = request("p", "RUNNING", 3)

    def complete(scheduled):
        clock.now += 0.0625
        scheduler.update_from_output(NS(num_scheduled_tokens=scheduled), NS(kv_connector_output=None))
        return registry.progress

    assert complete({"p": 3})["decode_step"] is None
    assert complete({"a": 4, "b": 4})["decode_step"] is None
    step = complete({"a": 1, "b": 4})["decode_step"]
    assert step == dict(completed_monotonic=clock.now, elapsed_ms=62.5, participants=2, scheduled_tokens=5)
    mixed = complete({"a": 4, "p": 2})
    assert mixed["decode_count"] == 3 and mixed["step_ms"] is None
    assert mixed["observed_monotonic"] > step["completed_monotonic"]
    wire = msgpack.packb(registry.request(dict(op="poll", after=0)), use_bin_type=True)
    assert msgpack.unpackb(wire, raw=False)["progress"]["decode_step"] == step
    assert complete({"a": 4})["decode_step"] == step
    assert complete({"a": 4})["decode_step"]["participants"] == 1
    assert mixed["decode_step"] == step  # A later observation cannot mutate an earlier poll.
    scheduler.requests.clear()
    assert complete({})["decode_step"] is None


def test_failed_or_retired_receive_does_not_create_feedback():
    tracker = StoreProgress()
    r = request("r", "WAITING_FOR_REMOTE_KVS", 0)
    scheduler = NS(requests={"r": r}, finished_recving_kv_req_ids={"r"}, failed_recving_kv_req_ids={"r"})
    tracker.allocated(r, 8)
    failed = tracker.sample(scheduler)
    assert failed["loading_count"] == 0 and failed["requests"][0]["load_elapsed_ms"] is None
    scheduler.failed_recving_kv_req_ids.clear()
    tracker.allocated(r, 7)
    r.num_preemptions = 1
    r.status.name = "PREEMPTED"
    r.num_in_flight_tokens = r.num_stale_output_tokens = 4
    sample = tracker.sample(scheduler)
    assert sample["requests"][0]["external_tokens"] == 0
    assert sample["preempted_request_ids"] == ["r"]
    tracker.allocated(r, 3)
    scheduler.requests.clear()
    assert tracker.sample(scheduler)["requests"] == [] and not tracker.receives


def test_progress_unavailable_does_not_invalidate_cache_or_change_legacy_path(monkeypatch):
    scheduler, registry = scheduler_with_progress(monkeypatch, "baseline")
    assert scheduler.schedule() == "allocated" and registry.progress["available"] is False
    scheduler, registry = scheduler_with_progress(monkeypatch, "adaptive")
    scheduler.request.num_in_flight_tokens = -1
    assert scheduler.schedule() == "allocated" and registry.progress["available"] is False
    assert registry.error is None
    scheduler.request.num_in_flight_tokens = 0
    scheduler.update_from_output(None, NS(kv_connector_output=None))
    assert registry.progress["available"] and not registry.error


async def test_store_identity_and_poll_timestamp_follow_the_latest_snapshot(cfg):
    enable_tiers(cfg)
    record = dict(
        layout(),
        engine_state_offload=True,
        ssd_enabled=True,
        cache_transfer_granularity=2,
        eagle_full_group_ids=[],
    )
    registry = EngineRegistry(record)
    now = time.monotonic()
    registry.tier_observer = NS(
        fresh=lambda: True,
        deadline=now + 10,
        ttl=10,
        store_identity="shared",
        limit=32,
        shards={},
        published={},
    )
    discovery = Discovery(cfg, ExactIndex(cfg.workers), require_layout=True)
    subscriber = EngineStateSubscriber(cfg, discovery, 0, client=DirectClient(registry))
    await subscriber.restore()
    state = discovery.ranks[0]
    assert state.store_identity == "shared" and state.tier_observed_at == pytest.approx(now)
    del registry.tier_observer.store_identity, registry.tier_observer.ttl
    await subscriber.poll()
    assert state.store_identity is None and state.tier_observed_at == 0.0


def test_only_redundant_schedule_sample_is_skipped(monkeypatch):
    tracker = StoreProgress()
    tracker.decoding = {"r"}
    output = NS(num_scheduled_tokens={"r": 4})
    assert tracker.unchanged_decode(output)
    assert not tracker.unchanged_decode(NS(num_scheduled_tokens={"r": 4, "new": 1}))
    for name in ("scheduled_new_reqs", "preempted_req_ids", "finished_req_ids"):
        assert not tracker.unchanged_decode(NS(num_scheduled_tokens={"r": 4}, **{name: ["other"]}))
    tracker.allocated(request("other", "WAITING", 0), 3)
    assert not tracker.unchanged_decode(output)


@pytest.mark.parametrize("failure", ["timeout", "stale"])
async def test_transport_suspends_then_resumes_only_from_contiguous_poll(cfg, failure):
    from conftest import remove, store

    from kvcompass_ascend.engine_subscriber import TierUnavailable
    from kvcompass_ascend.policy import RouterPolicy

    enable_tiers(cfg)
    registry = EngineRegistry(
        dict(
            layout(),
            engine_state_offload=True,
            ssd_enabled=True,
            cache_transfer_granularity=2,
            eagle_full_group_ids=[],
        )
    )
    registry.tier_observer = NS(
        fresh=lambda: True,
        deadline=time.monotonic() + 10,
        ttl=10,
        limit=32,
        shards={},
        published={},
        store_identity="a" * 64,
    )
    registry.ingest([store(), store(group=1)])
    discovery = Discovery(cfg, ExactIndex(cfg.workers), require_layout=True)

    class Client(DirectClient):
        broken = False

        async def call(self, body):
            if self.broken:
                if failure == "timeout":
                    raise TimeoutError()
                raise TierUnavailable("tier_evidence_stale")
            return await super().call(body)

    client = Client(registry)
    subscriber = EngineStateSubscriber(cfg, discovery, 0, client=client)
    await subscriber.restore()
    policy = RouterPolicy(cfg, discovery)

    def match():
        return policy.lookup([1, 2, 3, 4, 5])[0][0]

    assert match() == 4
    client.broken = True
    for _ in range(3):
        await subscriber.poll()
        assert not discovery.fresh(0) and match() == 0
    assert discovery.invalidations[0]["engine_state_suspended"] == 1
    assert sum(discovery.state_failures[0].values()) == 3
    registry.ingest([remove([20], group=1)])
    client.broken = False
    await subscriber.poll()
    assert discovery.fresh(0) and match() == 2
    assert discovery.ranks[0].error is None
    assert discovery.counters["snapshot_restored"] == 1
    assert discovery.counters["engine_state_resumed"] == 1
    client.broken = True
    await subscriber.poll()
    registry.ingest([remove([10], group=1)])
    registry.log.clear()
    client.broken = False
    with pytest.raises(ValueError, match="revision_gap"):
        await subscriber.poll()
    assert match() == 0 and not discovery.fresh(0)


async def test_sticky_error_never_reactivates_or_recursively_invalidates(cfg, monkeypatch):
    import asyncio

    registry = EngineRegistry(layout())
    discovery = Discovery(cfg, ExactIndex(cfg.workers), require_layout=True)
    subscriber = EngineStateSubscriber(cfg, discovery, 0, client=DirectClient(registry))
    await subscriber.restore()
    registry.fail(ValueError("connector reported invalid blocks during KV receive"))

    async def stop_after_retries(_):
        if discovery.state_failures[0]["connector_invalid_blocks"] >= 4:
            raise asyncio.CancelledError

    monkeypatch.setattr(asyncio, "sleep", stop_after_retries)
    with pytest.raises(asyncio.CancelledError):
        await subscriber.run()
    assert not discovery.fresh(0)
    assert discovery.invalidations[0] == {"engine_state_bootstrap": 1, "engine_state_error": 1}
    assert discovery.last_invalidations[0]["error_kind"] == "connector_invalid_blocks"
    assert discovery.state_failures[0]["connector_invalid_blocks"] == 4


def test_registry_poll_pages_tail_and_immutable_progress():
    from conftest import store

    registry = EngineRegistry(layout())
    for i in range(400):
        registry.ingest([store(hashes=(i,), tokens=(3, 4))])
    registry.progress = {"requests": [{"phase": "prefill"}]}
    for after, count in ((0, 128), (272, 128), (399, 1), (400, 0)):
        response = registry.request(dict(op="poll", after=after))
        assert [seq for seq, _ in response["updates"]] == list(range(after + 1, after + count + 1))
        assert response["caught_up"] is (after + count == 400)
    registry.progress = {"requests": []}
    assert response["progress"]["requests"] == [{"phase": "prefill"}]


async def test_stale_directory_resumes_over_real_loopback_only_after_revalidation(cfg, unused_tcp_port):
    from conftest import remove, store

    from kvcompass_ascend.engine_state import EngineStateServer
    from kvcompass_ascend.policy import RouterPolicy

    enable_tiers(cfg)
    cfg.engine_state_base_port = unused_tcp_port
    record = dict(
        layout(),
        engine_state_offload=True,
        ssd_enabled=True,
        cache_transfer_granularity=2,
        eagle_full_group_ids=[],
    )
    registry = EngineRegistry(record)
    obs = NS(
        deadline=time.monotonic() + 10,
        ttl=10,
        limit=32,
        shards={},
        published={},
        store_identity="a" * 64,
        stats=lambda: {"last_concurrency": 2},
    )
    obs.fresh = lambda: obs.deadline > time.monotonic()
    registry.tier_observer = obs
    registry.ingest([store(), store(group=1)])
    discovery = Discovery(cfg, ExactIndex(cfg.workers), require_layout=True)
    policy = RouterPolicy(cfg, discovery)
    sub = EngineStateSubscriber(cfg, discovery, 0, on_progress=policy.update_engine_progress)
    server = EngineStateServer(registry, unused_tcp_port)
    server.start()
    try:
        await sub.restore()
        assert policy.lookup([1, 2, 3, 4, 5])[0][0] == 4
        obs.deadline = 0
        await sub.poll()
        assert not discovery.fresh(0)
        assert policy.lookup([1, 2, 3, 4, 5])[0][0] == 0
        assert discovery.ranks[0].error_kind == "tier_evidence_stale"
        registry.ingest([remove([20], group=1)])
        obs.deadline = time.monotonic() + 10
        await sub.poll()
        assert policy.lookup([1, 2, 3, 4, 5])[0][0] == 2
        assert policy.engine_progress_status()[0]["registry"]["tier_refresh"]["last_concurrency"] == 2
        assert discovery.counters["snapshot_restored"] == 1
    finally:
        sub.client.close()
        server.close()
