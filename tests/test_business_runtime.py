"""Exercise standalone 0.30 native HBM and host-shm through live metadata objects."""

import ast
import importlib.util
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from conftest import remove
from test_discovery import metrics
from test_engine_events import source_pool
from test_engine_state import DirectClient, layout
from test_inprocess import batch, request, source_type
from test_shared_store import HASHES, POOL, TOKENS, block, tier_layout
from test_store_load import decode_sample, decoders, progress, runtime

from kvcompass_ascend import engine_observer
from kvcompass_ascend.engine_events import enable_local_pool_events
from kvcompass_ascend.engine_state import EngineRegistry, layout_contract
from kvcompass_ascend.engine_subscriber import EngineStateSubscriber
from kvcompass_ascend.events import Discovery
from kvcompass_ascend.index import ExactIndex
from kvcompass_ascend.inflight_prefix import progress_depth
from kvcompass_ascend.inprocess import InProcessRuntime
from kvcompass_ascend.policy import RouterPolicy
from kvcompass_ascend.store_media import (
    DIGEST_ENV,
    LOCAL,
    MODE_ENV,
    SHM,
    SHM_FULL,
    business_fields,
    media_scope,
)
from kvcompass_ascend.store_tiers import StoreTierObserver
from kvcompass_ascend.vllm_plugin import install


def activate(monkeypatch, mode=LOCAL):
    monkeypatch.setenv(MODE_ENV, mode)
    monkeypatch.setenv(DIGEST_ENV, business_fields(mode)["config_sha256"])
    monkeypatch.setenv("KVCOMPASS_STORE_ROUTING", "adaptive")
    monkeypatch.setenv("KVCOMPASS_ENGINE_STATE_LOCAL_EVENTS", "1")
    monkeypatch.setenv("KVCOMPASS_ENGINE_STATE_OFFLOAD", "0" if mode == LOCAL else "1")
    monkeypatch.setenv("KVCOMPASS_SSD_ENABLED", "0" if mode == LOCAL else "1")


def local_layout(rank=0):
    return dict(
        layout(rank, f"epoch-{rank}"),
        native_hbm=True,
        eagle_full_group_ids=[0],
        capacity=dict(num_blocks=512),
        runtime_limits=dict(max_num_batched_tokens=32, max_num_seqs=8, max_model_len=512),
    )


def native_prefill_stats(local):
    path = Path(__file__).resolve().parents[1] / "evidence/upstream_vllm_v0_30_0/vllm/v1/metrics/stats.py"
    source = ast.parse(path.read_text())
    source.body = [n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "PrefillStats"]
    ns = {"dataclass": dataclass}
    exec(compile(source, str(path), "exec"), ns)
    stats = ns["PrefillStats"]()
    # Scheduler.schedule keeps num_external_computed_tokens at 0 without a connector.
    stats.set(len(TOKENS), local, 0)
    stats.finalize(len(TOKENS))
    return stats


def test_connector_free_inspect_bootstrap_and_native_events(monkeypatch, tmp_path):
    """Run InspectAsyncScheduler.__init__ with the pinned vLLM BlockPool producers."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from configure_from_log import generate_config
    from store_reference import local_blocks

    from kvcompass_ascend.config import Config, with_shared_beta

    activate(monkeypatch)
    monkeypatch.setenv("KVCOMPASS_GLOBAL_DP_SIZE", "4")
    pool, api, _ = source_pool()
    pool.num_gpu_blocks, pool.free_block_queue = 512, []
    pool.enable_kv_cache_events = False
    pool.reset_prefix_cache = lambda: True
    logs = []

    class Scheduler:
        def __init__(self):
            def group(kind):
                spec = NS(kind=kind, page_size_bytes=128, block_size=2, max_memory_usage_bytes=lambda c: 128)
                return NS(kv_cache_spec=spec, layer_names=["layer"])

            def drain():
                result, pool.kv_event_queue = pool.kv_event_queue, []
                return result

            self.vllm_config = NS(
                kv_transfer_config=None,
                model_config=NS(model=tmp_path, max_model_len=512, enforce_eager=False),
                compilation_config=NS(cudagraph_mode="FULL_DECODE_ONLY"),
                speculative_config=NS(enforce_eager=True, num_speculative_tokens=3),
            )
            self.parallel_config = NS(data_parallel_index=0, data_parallel_rank=0, tensor_parallel_size=2)
            self.scheduler_config = NS(max_num_seqs=8, max_num_batched_tokens=32)
            self.kv_cache_config = NS(
                kv_cache_groups=[group("full_attention"), group("mamba")], num_blocks=512
            )
            self.cache_config = NS(
                mamba_cache_mode="align", enable_prefix_caching=True, prefix_caching_hash_algo="sha256"
            )
            self.kv_events_config = NS(enable_kv_cache_events=False, publisher="null")
            self.enable_kv_cache_events = False
            self.connector = None
            self.requests = {}
            self.kv_cache_manager = NS(
                block_pool=pool,
                take_events=drain,
                coordinator=NS(
                    scheduler_block_size=2,
                    _cache_hit_alignment_tokens=2,
                    kv_cache_config=self.kv_cache_config,
                    single_type_managers=[NS(block_pool=pool, use_eagle=v) for v in (True, False)],
                ),
            )
            self.schedule = lambda: NS(num_scheduled_tokens={})
            self.update_from_output = lambda *a: None

    for name, module in {
        "vllm": NS(__version__="0.30.0"),
        "vllm.logger": NS(init_logger=lambda name: NS(info=lambda msg, row: logs.append(json.loads(row)))),
        "vllm.v1.core": NS(block_pool=api),
        "vllm.v1.core.sched.async_scheduler": NS(AsyncScheduler=Scheduler),
        "vllm.v1.kv_cache_interface": NS(get_kv_cache_spec_kind=lambda spec: spec.kind),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    original = engine_observer.install_engine_state
    monkeypatch.setattr(
        engine_observer, "install_engine_state", lambda s, r: original(s, r, start_server=False)
    )
    spec = importlib.util.spec_from_file_location(
        "kvcompass_ascend._test_diagnostics", Path(engine_observer.__file__).with_name("diagnostics.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    scheduler = module.InspectAsyncScheduler()
    registry = scheduler._kvcompass_engine_registry
    assert registry.tier_observer is None
    assert registry.contract["eagle_full_group_ids"] == [0]
    assert logs[0]["engine_state_offload"] is False and logs[0]["ssd_enabled"] is False
    assert logs[0]["sparse_event_adapter"] and logs[0]["engine_state_event_source"] == "local_block_pools"
    assert "ascend_store_kv_events" not in logs[0] and "cache_transfer_granularity" not in logs[0]
    assert logs[0]["execution"]["speculative_enforce_eager"] and not logs[0]["execution"]["enforce_eager"]
    text = "\n".join(
        "KVCOMPASS_LAYOUT " + json.dumps(dict(logs[0], rank=rank, engine_epoch=f"epoch-{rank}"))
        for rank in range(4)
    )
    log = tmp_path / "vllm.log"
    log.write_text(text)
    assert local_blocks(log, 4) == {512}
    base = Config.load(Path(__file__).resolve().parents[1] / "configs/dp4_tp2.json")
    active = with_shared_beta(generate_config(base, text))
    assert active.engine_contract == registry.contract
    assert active.engine_state_enabled and not (active.engine_state_offload or active.cpu_enabled)
    assert pool.enable_kv_cache_events and not scheduler.enable_kv_cache_events
    req = NS(
        all_token_ids=TOKENS,
        block_hashes=HASHES,
        lora_request=None,
        session_id=None,
        status=NS(name="RUNNING"),
        num_prompt_tokens=len(TOKENS),
        num_computed_tokens=6,
        num_in_flight_tokens=2,
    )
    scheduler.requests["local"] = req
    for group in (0, 1):
        blocks = [NS(is_null=group == 1 and i != 2, block_hash=None) for i in range(len(HASHES))]
        pool.cache_full_blocks(req, blocks, 0, 4, 2, group)
    scheduler.schedule()
    assert registry.progress["schema"] == "store-progress-v1"
    row = registry.progress["requests"][0]
    assert row["context_tokens"] == 4 and row["phase"] == "prefill" and row["external_tokens"] == 0
    assert scheduler.kv_cache_manager.take_events()
    assert len(registry.nodes) == 5 and not registry.error
    assert registry.request({"op": "hello"})["store_media_mode"] == LOCAL


@pytest.mark.parametrize("field", ["connector", "kv_transfer_config"])
def test_local_rejects_any_external_connector(field):
    scheduler = NS(kv_events_config=None, connector=None, vllm_config=NS(kv_transfer_config=None))
    setattr(scheduler if field == "connector" else scheduler.vllm_config, field, NS())
    with pytest.raises(ValueError, match="no KV connector"):
        enable_local_pool_events(scheduler, (), standalone=True)


async def test_native_hbm_isolates_orphan_checkpoint_until_full_chain_arrives(cfg, monkeypatch):
    activate(monkeypatch)
    cfg.engine_state_enabled = True
    cfg.engine_contract = layout_contract(local_layout())
    cfg.cuts = [2, 4, 6]
    discovery = Discovery(cfg, ExactIndex(cfg.workers), require_layout=True)
    router = RouterPolicy(cfg, discovery, store_routing="adaptive")
    registry = EngineRegistry(local_layout())
    registry.ingest([block(2, "GPU", group=1)])
    sub = EngineStateSubscriber(cfg, discovery, 0, client=DirectClient(registry))
    await sub.restore()
    await sub.poll()
    assert discovery.fresh(0) and discovery.ranks[0].quarantined_nodes == 1
    assert router.lookup(TOKENS)[0] == [0, 0]
    generation = discovery.ranks[0].recovery_generation
    registry.ingest([block(i, "GPU") for i in range(4)])
    await sub.poll()
    assert discovery.ranks[0].quarantined_nodes == 0
    assert discovery.ranks[0].recovery_generation == generation
    assert router.lookup(TOKENS)[0] == [6, 0]


@pytest.mark.parametrize("cut_mode", ["fixed", "observed"])
async def test_native_hbm_mtp_admission_feedback_and_decode(cfg, monkeypatch, tmp_path, cut_mode):
    activate(monkeypatch)
    cfg.engine_state_enabled, cfg.cut_mode = True, cut_mode
    cfg.engine_contract = layout_contract(local_layout())
    cfg.cuts = [2, 4, 6]
    assert progress_depth(cfg.engine_contract, 8) == 6
    state = InProcessRuntime(
        cfg,
        tmp_path / "journal.jsonl",
        tmp_path / "status.json",
        {},
        mode="active",
        store_routing="adaptive",
        budget_ms=500,
    )
    state.policy.update_metrics(metrics())
    for r in range(cfg.workers):
        registry = EngineRegistry(local_layout(r))
        sub = EngineStateSubscriber(
            cfg, state.discovery, r, client=DirectClient(registry), on_progress=state.engine_progress
        )
        if r == 1:
            registry.ingest([block(i, "GPU") for i in range(4)] + [block(2, "GPU", group=1)])
        await sub.restore()
        progress(state, r)
    with pytest.raises(ValueError, match="outside"):
        state.discovery.apply(0, block(0, "CPU"))
    # Only rank 1 owns the sequence. It must cover both the sparse Mamba endpoint
    # and the next full-attention hash unit, leaving a logit position.
    assert state.policy.lookup(TOKENS[:-1])[0] == [0, 0]
    assert state.policy.lookup([*TOKENS[:6], 99, 8, 9])[0] == [0, 0]
    d = state.policy.decide(TOKENS)
    assert d.tier_tokens == [(0, 0, 0), (6, 0, 0)] and d.reload_ms == [0, 0]
    assert d.store["external_sources"] == [None, None]
    assert not d.store["confidence"]["pool_verified"] and d.store["confidence"]["local_views_verified"]
    cls = source_type()
    install(cls, lambda *args: state)
    client = cls()
    client.get_core_engine_for_request(request("local", prompt_token_ids=TOKENS))
    record = state.pending["local"]
    assert record["dispatch_rank"] == 1
    assert record["decision"].store["capacity"]["spare_blocks"][1] is not None
    assert len(state.policy.inflight_prefixes) == 1
    response = batch("local", 1, cached=6)
    response.outputs[0].prefill_stats = native_prefill_stats(6)
    await client.process_engine_outputs(client, response)
    assert not state.pending
    finished = next(row for row in state.rows if row["type"] == "finish")
    assert finished["actual_cached_tokens"] == finished["actual_local_cached_tokens"] == 6
    assert finished["actual_external_cached_tokens"] == 0
    assert state.policy.store_confidence.samples_hbm == [0, 1]
    progress(state, 0, *decoders(state, 2), decode_step=decode_sample(time.monotonic()))
    assert state.policy.decide(TOKENS).store["decode_rate_source"] == "fresh"
    status = state.snapshot()
    assert not status["shared_store_verified"] and not status["engine_state_offload"]
    assert status["store_load"]["feedback_by_tier"] == [0, 0]
    registry.ingest([remove([HASHES[-1]])])
    await sub.poll()
    assert state.policy.decide(TOKENS).matches == [0, 0]
    state.discovery.clear_rank(1)
    assert not state.policy.decide(TOKENS).store["confidence"]["local_views_verified"]


@pytest.mark.parametrize("mode,forbidden", [(SHM, "STORE_HBM"), (SHM, "SSD"), (SHM_FULL, "STORE_HBM")])
async def test_host_shm_validates_remote_shards(cfg, tmp_path, monkeypatch, mode, forbidden):
    activate(monkeypatch, mode)
    conf = tmp_path / "mmc-local.conf"
    conf.write_text(
        "ock.mmc.local_service.protocol = host_shm\n"
        "ock.mmc.local_service.hbm.size = 0GB\n"
        "ock.mmc.local_service.dram.size = 16GB\n"
        f"ock.mmc.local_service.storage.enabled = {str(mode == SHM_FULL).lower()}\n"
    )
    monkeypatch.setenv("MMC_LOCAL_CONFIG_PATH", str(conf))
    state = runtime(cfg, tmp_path)
    data = {"key": {"CPU"}}
    registry = EngineRegistry(tier_layout(0))
    observer = StoreTierObserver(registry, lambda n: ["key"], lambda keys: data, limit=16, period=1, ttl=10)
    observer.store_identity, observer.media_scope = POOL, media_scope()
    registry.tier_observer = observer
    registry.ingest([block(0, "GPU"), block(0, "GPU", group=1)])
    observer.refresh()
    sub = EngineStateSubscriber(cfg, state.discovery, 0, client=DirectClient(registry))
    await sub.restore()
    decision = state.policy.decide(TOKENS)
    assert decision.tier_tokens == [(2, 0, 0), (0, 2, 0)]
    assert decision.reload_ms == [0, 2 * cfg.gamma_ms_per_token]
    if mode == SHM_FULL:
        data["key"] = {"SSD"}
        observer.refresh()
        await sub.poll()
        decision = state.policy.decide(TOKENS)
        assert decision.tier_tokens == [(2, 0, 0), (0, 0, 2)]
        assert decision.reload_ms == [0, 2 * cfg.ssd_gamma_ms_per_token]
    data["key"] = {"CPU", forbidden}
    with pytest.raises(ValueError, match="outside"):
        observer.refresh()
    assert not observer.fresh()
