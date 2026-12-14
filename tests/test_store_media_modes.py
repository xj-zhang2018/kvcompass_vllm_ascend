"""Physical pool isolation with real EngineState restore and adaptive decisions."""

import json
from pathlib import Path

import pytest
from test_engine_state import DirectClient
from test_shared_store import POOL, TOKENS, block, seed
from test_store_load import progress, row, runtime
from test_store_reference import make_log

from kvcompass_ascend.engine_state import EngineRegistry, LayoutContractMismatch
from kvcompass_ascend.engine_subscriber import EngineStateSubscriber, add_descriptor
from kvcompass_ascend.store_media import DIGEST_ENV, FULL, MODE_ENV, REDUCED, media_scope, pool_config
from kvcompass_ascend.store_tiers import StoreTierObserver


def configure(monkeypatch, tmp_path, mode, dram=None):
    h = int(mode != FULL)
    if dram is None:
        dram = {"hbm": 0, "hbm-dram": 16, FULL: 16}[mode]
    path = tmp_path / "mmc-local.conf"
    path.write_text(
        "# ock.mmc.local_service.storage.enabled = true\n"
        "ock.mmc.local_service.protocol = device_rdma\n"
        f"ock.mmc.local_service.hbm.size = {h}GB\n"
        f"ock.mmc.local_service.max.hbm.size = {h}GB\n"
        f"ock.mmc.local_service.dram.size = {dram}GB\n"
        f"ock.mmc.local_service.max.dram.size = {dram}GB\n"
        f"ock.mmc.local_service.storage.enabled = {str(mode == FULL).lower()}\n"
    )
    monkeypatch.setenv("MMC_LOCAL_CONFIG_PATH", str(path))
    if mode in REDUCED:
        monkeypatch.setenv(MODE_ENV, mode)
        monkeypatch.setenv(DIGEST_ENV, pool_config(path, mode)["config_sha256"])
    return path


@pytest.mark.parametrize("mode", [*REDUCED, FULL])
def test_validate_physical_configuration(tmp_path, monkeypatch, mode):
    path = configure(monkeypatch, tmp_path, mode)
    data = pool_config(path, mode)
    assert data["media"] == int(mode == FULL)
    assert data["hbm_bytes"] == (0 if mode == FULL else 1 << 30)
    original = path.read_text()
    for other in (*REDUCED, FULL):
        if other != mode:
            with pytest.raises(ValueError):
                pool_config(path, other)
    for invalid in [
        original + "ock.mmc.local_service.hbm.size = 0\n",
        original.replace("max.hbm.size = ", "max.hbm.size = 10"),
        original.replace("device_rdma", "other"),
        original.replace(".dram.size = ", ".dram.size = -"),
        original.replace("storage.enabled", "storage"),
    ]:
        path.write_text(invalid)
        with pytest.raises(ValueError):
            pool_config(path, mode)


def test_hbm_dram_capacity_is_not_assumed(tmp_path, monkeypatch):
    old = pool_config(configure(monkeypatch, tmp_path, "hbm-dram", 8), "hbm-dram")
    path = configure(monkeypatch, tmp_path, "hbm-dram", 16)
    new = pool_config(path, "hbm-dram")
    assert old["config_sha256"] != new["config_sha256"]
    monkeypatch.setenv(DIGEST_ENV, old["config_sha256"])
    with pytest.raises(ValueError, match="changed"):
        media_scope()


@pytest.mark.parametrize("mode", [*REDUCED, FULL])
def test_local_affinity_and_queue_remain_active(cfg, tmp_path, monkeypatch, mode):
    configure(monkeypatch, tmp_path, mode)
    state = runtime(cfg, tmp_path)
    seed(state.discovery, 0, "GPU")
    decision = state.policy.decide(TOKENS)
    assert decision.rank == 0 and decision.tier_tokens == [(8, 0, 0), (0, 0, 0)]
    assert decision.reload_ms == [0, 0]
    state.policy.waiting[0] = 50
    assert state.policy.decide(TOKENS).rank == 1
    for record in (state.snapshot(), state.rows[0]):
        assert record.get("store_media_mode", FULL) == mode
        if mode == FULL:
            assert "store_media_mode" not in record
        else:
            assert record["store_media_config_sha256"] == media_scope()["store_media_config_sha256"]


@pytest.mark.parametrize("mode,forbidden", [("hbm", "CPU"), ("hbm", "SSD"), ("hbm-dram", "SSD")])
def test_wrong_tier_never_accepted_from_snapshot_or_stream(cfg, tmp_path, monkeypatch, mode, forbidden):
    configure(monkeypatch, tmp_path, mode)
    d = runtime(cfg, tmp_path).discovery
    with pytest.raises(ValueError, match="configured Store"):
        d.apply(0, block(0, forbidden))
    record = dict(group=0, hash=b"x", parent=None, media=["GPU", forbidden], tokens=[1, 2])
    with pytest.raises(ValueError, match="unsupported"):
        add_descriptor(d, 0, record)
    with pytest.raises(LayoutContractMismatch, match="configured Store"):
        EngineStateSubscriber(cfg, d, 0, client=object()).verify({})
    assert not d.ranks[0].published


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [*REDUCED, FULL])
async def test_checkpoint_multishard_restore_and_withdrawal(cfg, tmp_path, monkeypatch, mode):
    from test_shared_store import tier_layout

    configure(monkeypatch, tmp_path, mode)
    state = runtime(cfg, tmp_path)
    d = state.discovery
    data = {"a": {"STORE_HBM"}, "b": {"STORE_HBM"}}

    def query(keys):
        return {key: data[key] for key in keys}

    registry = EngineRegistry(tier_layout(0))
    observer = StoreTierObserver(
        registry,
        lambda node: ["a", "b"] if node["group"] else ["a"],
        query,
        limit=16,
        period=1,
        ttl=10,
    )
    observer.store_identity = POOL
    observer.media_scope = media_scope()
    registry.tier_observer = observer
    registry.ingest([block(0, "GPU"), block(0, "GPU", group=1)])
    observer.refresh()
    if mode in REDUCED:
        assert observer.stats()["readable_samples_store_hbm"] == 2
        assert observer.stats()["readable_samples_cpu"] == 0
    else:
        assert "readable_samples_store_hbm" not in observer.stats()
    subscriber = EngineStateSubscriber(cfg, d, 0, client=DirectClient(registry))
    await subscriber.restore()
    assert state.policy.decide(TOKENS).tier_tokens == [(2, 0, 0), (0, 0, 0)]
    if mode != "hbm":
        data["a"] = {"CPU"}
        observer.refresh()
        await subscriber.poll()
        assert state.policy.decide(TOKENS).matches == [2, 0]  # incomplete checkpoint
        data["b"] = {"CPU"}
        observer.refresh()
        await subscriber.poll()
        hit = state.policy.decide(TOKENS)
        assert hit.tier_tokens == [(2, 0, 0), (0, 2, 0)]
        assert hit.reload_ms[1] == pytest.approx(2 * cfg.gamma_ms_per_token)
        data["a"] = set()
        observer.refresh()
        await subscriber.poll()
        assert state.policy.decide(TOKENS).matches == [2, 0]
    data.update(a={"SSD"}, b={"SSD"})
    if mode == FULL:
        observer.refresh()
        await subscriber.poll()
        hit = state.policy.decide(TOKENS)
        assert hit.tier_tokens == [(2, 0, 0), (0, 0, 2)]
        assert hit.reload_ms[1] == pytest.approx(2 * cfg.ssd_gamma_ms_per_token)
    else:
        with pytest.raises(ValueError, match="outside"):
            observer.refresh()
        assert not observer.fresh()
        assert observer.stats()["readable_samples_ssd"] == 0
        assert observer.stats()["readable_samples_cpu"] == (4 if mode == "hbm-dram" else 0)


def test_pool_hbm_loading_does_not_train_or_charge_dram(cfg, tmp_path, monkeypatch):
    configure(monkeypatch, tmp_path, "hbm")
    state = runtime(cfg, tmp_path)
    state.phases.reserve("a", 0, len(TOKENS), state.policy.decide(TOKENS))
    progress(state, 0, row("a", "loading", 1, external=8))
    result = state.policy.decide(TOKENS)
    assert result.store["pending_tier_tokens"][0] == [0, 0]
    assert result.store["pending_reload_ms"][0] == cfg.beta_ms_per_token[0] * 8
    progress(state, 0, row("a", "prefill", 1, external=8, elapsed=11))
    assert state.policy.store_load.feedback == [0, 0]


@pytest.fixture
def tools(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import store_media_check

    return store_media_check


def backend(tmp_path, monkeypatch, tools, medium):
    path = tmp_path / "memcache_backend.py"
    path.write_text(f"""class MemcacheBackend:
    def batch_alloc(self,keys,sizes,lease_ttl_ms=0):
        # self.store.batch_alloc(keys, sizes, 0, lease_ttl_ms)
        return self.store.batch_alloc(keys, sizes, {medium}, lease_ttl_ms)
""")
    monkeypatch.setattr(tools, "installed_backend", lambda: path)
    return path


@pytest.mark.parametrize("mode", [*REDUCED, FULL])
@pytest.mark.parametrize("offonly", [True, False])
def test_trial_launch_verify_and_config_drift(cfg, tools, tmp_path, monkeypatch, mode, offonly):
    from serve_store_tiers import launch

    configure(monkeypatch, tmp_path, mode)
    backend(tmp_path, monkeypatch, tools, int(mode == FULL))
    state = runtime(cfg, tmp_path)
    active = tmp_path / "active.json"
    active.write_text(json.dumps(cfg.to_dict()))
    run = tmp_path / "run"
    run.mkdir()
    monkeypatch.setenv("MODEL_PATH", str(tmp_path))
    monkeypatch.setenv("MMC_META_CONFIG_PATH", str(active))
    info = tools.prepare(run, mode, offonly)
    env = launch("active", active, run, media=mode, offonly=offonly)
    assert (env.get(MODE_ENV) == mode) == (not offonly and mode in REDUCED)
    assert env["KVCOMPASS_INPROCESS_MODE"] == ("off" if offonly else "active")
    assert env["KVCOMPASS_OBSERVE_EVENTS"] == ("0" if offonly else "1")
    assert json.loads(env["KV_TRANSFER_CONFIG"])["kv_connector"] == "AscendStoreConnector"
    log = make_log(run)
    (run / tools.RECEIPT).write_text(json.dumps(tools.read_profile(log)))
    if offonly:
        content = log.read_text().split("KVCOMPASS_LAYOUT ")[0]
        log = run / "deploy.log"
        log.write_text(content)
    with log.open("a") as f:
        for name in ("hbm", "dram"):
            print(f"\nock.mmc.local_service.{name}.size is {info[name + '_bytes']}", file=f)
    assert tools.verify(run, offonly=offonly, status=state.snapshot()) == info
    backend(tmp_path, monkeypatch, tools, int(mode != FULL))
    with pytest.raises(ValueError, match="batch_alloc"):
        tools.verify(run, offonly=offonly, status=state.snapshot())
    # A legacy active launch ignores stale environment selectors.
    env = launch("active", active, tmp_path / "old")
    assert MODE_ENV not in env and DIGEST_ENV not in env


@pytest.mark.parametrize("expr", ["True", "None", "x", "1 if x else 0"])
def test_reject_unverifiable_backend(tmp_path, monkeypatch, tools, expr):
    with pytest.raises(ValueError, match="batch_alloc"):
        tools.allocation_medium(backend(tmp_path, monkeypatch, tools, expr))


@pytest.mark.parametrize("mode", ["hbm-dram", FULL])
@pytest.mark.parametrize("size", [8, 12, 14, 32])
def test_v3_capacity_guard_before_launch_and_on_drift(tools, tmp_path, monkeypatch, mode, size):
    medium = int(mode == FULL)
    backend(tmp_path, monkeypatch, tools, medium)
    conf = configure(monkeypatch, tmp_path, mode, size)
    before = conf.read_bytes()
    for offonly in (True, False):
        with pytest.raises(ValueError, match="requires 16 GiB"):
            tools.prepare(tmp_path, mode, offonly)
        assert not (tmp_path / tools.MANIFEST).exists()
        assert conf.read_bytes() == before

    configure(monkeypatch, tmp_path, mode, 16)
    receipt = tools.prepare(tmp_path, mode, True)
    assert receipt["dram_bytes"] == 17179869184
    configure(monkeypatch, tmp_path, mode, size)
    with pytest.raises(ValueError, match="requires 16 GiB"):
        tools.verify(tmp_path, offonly=True)
    assert conf.read_bytes() == before
