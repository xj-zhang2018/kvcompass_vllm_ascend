"""End-to-end receipts, launch settings and cold pairing without running NPU kernels."""

import json
import os
import subprocess
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_engine_state import layout
from test_host_shm_calibration import shm_rows

from kvcompass_ascend.config import Config
from kvcompass_ascend.store_media import BUSINESS, LOCAL, SHM, SHM_FULL, business_fields, pool_config


@pytest.fixture
def matrix(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import business_matrix

    return business_matrix


def mock_install(tmp_path):
    from store_media_check import BACKEND

    backend = tmp_path / "vllm_ascend" / BACKEND
    backend.parent.mkdir(parents=True)
    (tmp_path / "vllm_ascend/__init__.py").touch()
    backend.write_text(
        "class MemcacheBackend:\n    def batch_alloc(self, keys,sizes,lease_ttl_ms):\n"
        "        return self.store.batch_alloc(keys, sizes, 1, lease_ttl_ms)\n"
    )
    return backend


def mmc(tmp_path):
    from business_pool import HTTP, LOCAL_STORE, META_STORE, RPC, SSD

    local, meta = tmp_path / "local.conf", tmp_path / "meta.conf"
    tcp = f"{RPC} = tcp://127.0.0.1:9876\n"
    path = tmp_path / "dir_store"
    path.mkdir()
    (path / "original").touch()
    local.write_text(
        tcp + f"{LOCAL_STORE}=tcp://127.0.0.1:9877\n{SSD}={path}\ndir_store.capacity=150GB\n"
        "ock.mmc.local_service.storage.enabled = true\n"
        "ock.mmc.local_service.hbm.size = 1GB\nock.mmc.local_service.protocol=device_rdma\n"
    )
    meta.write_text(tcp + f"{META_STORE}=tcp://127.0.0.1:9877\n{HTTP}=http://127.0.0.1:9878\n")
    return local, meta


@pytest.mark.parametrize("mode", BUSINESS)
def test_shadow_pool_and_package_are_temporary(matrix, mode, tmp_path, monkeypatch):
    import business_pool as pool

    backend = mock_install(tmp_path)
    local, meta = mmc(tmp_path)
    before = [p.read_bytes() for p in (backend, local, meta)]
    monkeypatch.setattr(pool, "installed_backend", lambda: backend)
    pools = matrix.Pools(tmp_path, local=local, meta=meta)
    pools.preflight()
    with pytest.raises(ZeroDivisionError):
        with pools.trial(mode, "test", matrix.environment(), check_only=True) as env:
            if mode == LOCAL:
                assert "MMC_LOCAL_CONFIG_PATH" not in env and "KV_TRANSFER_CONFIG" not in env
            else:
                path = Path(env["MMC_LOCAL_CONFIG_PATH"])
                assert pool_config(path, mode) == business_fields(mode)
                assert pool.setting(path, pool.RPC) == pool.setting(
                    Path(env["MMC_META_CONFIG_PATH"]), pool.RPC
                )
                assert pool.setting(path, pool.RPC) != pool.setting(local, pool.RPC)
                shadow = Path(env["PYTHONPATH"].split(os.pathsep)[0]) / "vllm_ascend" / pool.BACKEND
                assert pool.allocation_medium(shadow) == 0 and not shadow.is_symlink()
                if mode == SHM_FULL:
                    scratch = Path(pool.setting(path, pool.SSD))
                    assert scratch.parent == tmp_path / "dir_store"
                    (scratch / "example").touch()
                    assert env["OCK_MMC_BACKEND_TYPE"] == "dir_store"
            raise ZeroDivisionError
    assert [p.read_bytes() for p in (backend, local, meta)] == before
    if mode != LOCAL:
        assert not path.exists() and not shadow.exists()
    assert [p.name for p in (tmp_path / "dir_store").iterdir()] == ["original"]


def startup(work, mode, profile):
    local = mode == LOCAL
    arguments = dict(
        **profile["runtime_limits"],
        model=profile["model"],
        tensor_parallel_size=2,
        data_parallel_size=4,
        data_parallel_size_local=4,
        device_ids=list(range(8)),
        async_scheduling=True,
        enable_prefix_caching=True,
        mamba_cache_mode="align",
        served_model_name=[profile["served_model"]],
        **{
            key: profile[key]
            for key in (
                "gpu_memory_utilization",
                "speculative_config",
                "compilation_config",
                "hf_overrides",
                "additional_config",
                "mm_processor_cache_gb",
            )
        },
    )
    lines = [
        f"non-default args: {arguments!r}",
        "Initializing a V1 LLM engine (v0.30.0) with config: enforce_eager=False",
    ]
    if not local:
        lines.extend(
            [
                "[pool_worker.py:88] num_blocks: 864",
                "ock.mmc.local_service.hbm.size is 0, ock.mmc.local_service.dram.size is 17179869184",
            ]
        )
    for rank in range(4):
        row = dict(
            layout(rank),
            global_dp_size=4,
            tp_size=2,
            vllm_version="0.30.0",
            engine_state_enabled=True,
            engine_state_offload=not local,
            ssd_enabled=not local,
            eagle_full_group_ids=[0],
            sparse_event_adapter=True,
            capacity=dict(num_blocks=864),
            runtime_limits=profile["runtime_limits"],
            execution=dict(
                enforce_eager=False,
                cudagraph_mode="FULL_DECODE_ONLY",
                speculative_enforce_eager=True,
                num_speculative_tokens=3,
            ),
        )
        if local:
            row.update(native_hbm=True)
        else:
            row.update(cache_transfer_granularity=4, store_hbm_prefix_alignment=2, store_use_eagle=True)
        lines.append("KVCOMPASS_LAYOUT " + json.dumps(row))
    text = "\n".join(lines)
    (work / "bootstrap/vllm.log").write_text(text)
    return text


def gauge(n=3456):
    return "".join(
        f'vllm:cache_config_info{{engine="{r}",num_gpu_blocks="{n}",block_size="32",'
        'cache_dtype="auto",mamba_cache_mode="align",enable_prefix_caching="True"} 1.0\n'
        for r in range(4)
    )


@pytest.mark.parametrize("mode, negative", [(m, False) for m in BUSINESS] + [(SHM, True), (SHM_FULL, True)])
def test_bootstrap_calibration_active_and_control(matrix, tmp_path, monkeypatch, mode, negative):
    import serve_store_tiers as launcher
    import store_media_check as check
    from business_pool import endpoints, write_profiles
    from calibrate_store_tiers import fit
    from configure_from_log import generate_config, retarget_base
    from store_reference import check_calibration, read_profile, verify_run

    local = mode == LOCAL
    profile = matrix.business_profile()
    work = tmp_path / "test"
    model = tmp_path / "model"
    model.mkdir()
    profile.update(model=str(model))
    monkeypatch.setenv("MODEL_PATH", str(model))
    monkeypatch.setenv("KVCOMPASS_STORE_ROUTING", "adaptive")
    if not local:
        conf, meta = mmc(tmp_path)
        local_path, meta_path = write_profiles(tmp_path, conf, meta, mode, endpoints(conf, meta))
        backend = mock_install(tmp_path)
        backend.write_text(backend.read_text().replace("sizes, 1,", "sizes, 0,"))
        monkeypatch.setattr(check, "installed_backend", lambda: backend)
        monkeypatch.setenv("MMC_LOCAL_CONFIG_PATH", str(local_path))
        monkeypatch.setenv("MMC_META_CONFIG_PATH", str(meta_path))
    else:
        monkeypatch.setenv("KV_TRANSFER_CONFIG", '{"kv_connector":"stale"}')
    env = launcher.launch("bootstrap", None, work / "bootstrap", media=mode)
    assert ("KV_TRANSFER_CONFIG" in env) == (not local)
    assert env["KVCOMPASS_ENGINE_STATE_OFFLOAD"] == str(int(not local))
    text = startup(work, mode, profile)
    log = work / "bootstrap/vllm.log"
    observed = read_profile(log)
    assert observed == dict(profile, pool_blocks=864)
    verify_run(work / "bootstrap", observed)
    cfg = retarget_base(
        Config(), workers=4, served_model=profile["served_model"], namespace=f"qwen3.8:{mode}:test:dp4:0.30"
    )
    cfg = generate_config(cfg, text, store_measurement=not local)
    (work / "prefill.json").write_text("[]")
    if local:
        (work / "bootstrap/cache-capacity.prom").write_text(gauge())
    else:
        measure = work / "measure.json"
        measure.write_text(json.dumps(cfg.to_dict()))
        launcher.launch("measure", measure, work / "measure", media=mode)
        rows = shm_rows(mode)
        if negative:
            from test_receive_calibration import timed

            for row in timed(rows):
                if row["tier"] == "dram":
                    row["ttft_ms"] = 25
        for row in rows:
            row.update(config_sha256=cfg.fingerprint(), model=cfg.served_model)
        (work / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        costs = fit(rows, media=mode)
        if negative:
            assert "实测接收等待" in next(matrix.price_lines(costs))
            assert costs["gamma_ms_per_token"] == pytest.approx(0.002)
        (work / "reload.json").write_text(json.dumps(costs))
        cfg = generate_config(cfg, text, store_costs=costs)
    active = work / "active.json"
    active.write_text(json.dumps(cfg.to_dict()))
    check_calibration(observed, active)
    if negative:
        wrong = json.loads(json.dumps(costs))
        wrong["fit_quality"]["dram"]["price_source"] = "paired_ttft"
        (work / "reload.json").write_text(json.dumps(wrong))
        with pytest.raises(ValueError, match="measurement pairs"):
            check.seal_business_calibration(work, mode)
        (work / "reload.json").write_text(json.dumps(costs))
    check.seal_business_calibration(work, mode)
    for off in (True, False):
        run = work / ("plain" if off else "adaptive")
        run.mkdir()
        receipt = check.prepare(run, mode, off)
        trial = launcher.launch("active", active, run, media=mode, offonly=off)
        assert ("KV_TRANSFER_CONFIG" in trial) == (not local)
        assert trial["KVCOMPASS_INPROCESS_MODE"] == ("off" if off else "active")
        (run / check.RECEIPT).write_text(json.dumps(observed))
        if local:
            (run / "cache-capacity.prom").write_text(gauge())
        (run / ("deploy.log" if off else "vllm.log")).write_text(
            text.split("KVCOMPASS_LAYOUT")[0] if off else text
        )
        status = dict(store_media_mode=mode, store_media_config_sha256=receipt["config_sha256"])
        check.verify(run, offonly=off, status=status)
        if local:
            (run / "cache-capacity.prom").write_text(gauge(864))
            with pytest.raises(ValueError, match="capacity"):
                check.verify_logs(run, receipt, offonly=off)
    with pytest.raises(ValueError, match="business configuration"):
        launcher.launch("active", active, tmp_path / "unbound")
    (work / "prefill.json").write_text("changed")
    with pytest.raises(ValueError, match="calibration changed"):
        check.verify_business_calibration(work, business_fields(mode))


def test_six_runs_stop_then_resume_and_extend(matrix, monkeypatch, tmp_path):
    from contextlib import nullcontext

    mode_order = []
    pairs = []

    class MockPools:
        def __init__(self, *args):
            pass

        def trial(self, mode, label, env):
            return nullcontext(env)

    def stage(root, mode, *args):
        work = root / mode
        work.mkdir(exist_ok=True)
        if mode != LOCAL:
            from calibrate_store_tiers import fit

            (work / "reload.json").write_text(json.dumps(fit(shm_rows(mode), media=mode)))
        mode_order.append(mode)
        return work

    def run(cmd, env, log):
        mode = cmd[cmd.index("--media") + 1]
        pairs.append((mode, "--offonly" in cmd))
        assert "--stop-after-benchmark" in cmd
        folder = Path(cmd[-3])
        (folder / "summary.txt").write_text("ok")

    ds = tmp_path / "dataset"
    ds.write_text("{}")
    monkeypatch.setattr(matrix, "preflight", lambda a, *x: {hit: ds for hit in a.hits})
    monkeypatch.setattr(matrix, "Pools", MockPools)
    monkeypatch.setattr(matrix, "fit", stage)
    monkeypatch.setattr(matrix, "run_owned", run)
    monkeypatch.setattr(matrix, "ensure_idle", lambda: None)
    monkeypatch.setattr(matrix, "compare", lambda *a: (True, "pair verified"))
    monkeypatch.setattr(matrix, "metrics", lambda *a: [Decimal("1")] * 3)
    for n in ("config.py", "aisbench_test.py"):
        (tmp_path / n).touch()
    args = SimpleNamespace(
        ais=tmp_path,
        root=tmp_path / "run",
        check_only=False,
        calibrate_only=False,
        modes=list(BUSINESS),
        hits=["hit80"],
        repeats=1,
        serve=None,
        extend=False,
    )
    assert matrix.run(args) == 0
    assert pairs == [(m, flag) for m in BUSINESS for flag in (True, False)]
    assert matrix.run(args) == 0 and len(pairs) == 6
    args.hits = ["hit80", "hit50", "hit30"]
    args.repeats = 3
    with pytest.raises(ValueError, match="different experiment"):
        matrix.run(args)
    args.extend = True
    assert matrix.run(args) == 0 and len(pairs) == 54
    assert "所选任务全部通过" in (args.root / "report.txt").read_text()


def test_host_shm_preconditions_are_read_only(matrix):
    sample = "Hugepagesize: 2048 kB\nHugePages_Total: 200000\n"
    matrix.host_memory(sample, 512 * 2**30)
    for size, pages in ((511, 200000), (512, 199999)):
        with pytest.raises(RuntimeError):
            matrix.host_memory(sample.replace("200000", str(pages)), size * 2**30)


def test_host_transport_faults(matrix, tmp_path):
    from store_transport import scan_transport

    log = tmp_path / "vllm.log"
    log.write_text("BatchFlushToSsd success=20/20\n")
    assert scan_transport(log)[1] == []
    log.write_text(
        "BatchFlushToSsd success=19/20\nERROR [HYBM host_shm] transfer failed\n"
        "InitBm Internal create bm failed\nDirStore capacity exceeded\n"
    )
    detail, errors = scan_transport(log)
    assert len(errors) == 2 and "ssd_write=2" in detail and "init_bm=1" in detail
    assert "RDMA" not in str(errors)


def test_cold_meta_rejects_resident_data_and_missing_counters(matrix):
    import httpx
    from business_pool import cold

    payloads = {
        "/get_all_segments": "",
        "/get_all_keys": "",
        "/metrics/summary": "get_hit_dram=0 get_hit_ssd=0 rewarm=0 rewarm_fail=0",
    }

    def get(request):
        assert request.method == "GET"
        return httpx.Response(200, text=payloads[request.url.path])

    with httpx.Client(transport=httpx.MockTransport(get), base_url="http://localhost") as client:
        cold(client)
        for key in ("/get_all_segments", "/get_all_keys", "/metrics/summary"):
            old = payloads[key]
            payloads[key] = "existing"
            with pytest.raises(RuntimeError):
                cold(client)
            payloads[key] = old


def test_verified_argv_reaches_vllm_unchanged(matrix, tmp_path):
    # Execute the production shell. Only replace the vLLM binary and metadata audit.
    fake = tmp_path / "vllm"
    fake.write_text("""#!/bin/sh
if [ "$2" = --help=all ]; then
    echo '--kv-events-config --enable-prompt-tokens-details --mamba-cache-mode --scheduler-cls --device-ids'
else
    printf '%s\\n' "$@"
fi
""")
    fake.chmod(0o755)
    check = tmp_path / "python"
    check.write_text('#!/bin/sh\ntest "$2" = kvcompass_ascend.installation\n')
    check.chmod(0o755)
    env = matrix.environment()
    env["PATH"] = str(tmp_path) + os.pathsep + env["PATH"]
    profile = matrix.business_profile()
    flags = matrix.configure(profile, env)
    argv = subprocess.check_output(
        ["bash", matrix.ROOT / "scripts/serve_backend.sh", *flags], env=env, text=True
    ).splitlines()
    assert argv[:2] == ["serve", profile["model"]]
    assert "--enforce-eager" not in argv and "--kv-transfer-config" not in argv
    assert "--enable-prefix-caching" in argv and "--async-scheduling" in argv
    for flag, value in (
        ("--port", "8811"),
        ("--gpu-memory-utilization", "0.9"),
        ("--max-num-seqs", "128"),
        ("--max-model-len", "262144"),
        ("--max-num-batched-tokens", "4096"),
        ("--data-parallel-size", "4"),
        ("--data-parallel-size-local", "4"),
        ("--tensor-parallel-size", "2"),
        ("--mamba-cache-mode", "align"),
    ):
        assert argv[argv.index(flag) + 1] == value
    for name in (
        "speculative_config",
        "compilation_config",
        "mm_processor_cache_gb",
        "hf_overrides",
        "additional_config",
    ):
        flag = "--" + name.replace("_", "-")
        assert argv.count(flag) == 1
        assert json.loads(argv[argv.index(flag) + 1]) == profile[name]


def test_epoch_health_includes_warmup_even_if_final_status_recovers(matrix):
    from summarize_store_trial import epoch_health

    boot = dict(type="discovery_invalidation", reason="engine_state_bootstrap")
    dispatch = dict(type="dispatch")
    assert epoch_health([boot, dispatch]) == (True, 0, 0, 0)
    assert epoch_health(
        [
            boot,
            dispatch,
            boot,
            dict(boot, reason="engine_state_error"),
            dict(dispatch, fallback_reason="stale_events"),
        ]
    ) == (True, 1, 1, 1)


@pytest.mark.parametrize("rc", [0, 1])
def test_compiler_scratch_owned_until_exit(matrix, monkeypatch, tmp_path, rc):
    import sys
    from contextlib import nullcontext

    base = tmp_path / "local"
    env = dict(os.environ, KVCOMPASS_TRIAL_OUTPUT_BASE=str(base), VLLM_CACHE_ROOT="inherited")
    log = tmp_path / "log"
    command = [
        sys.executable,
        "-c",
        "import os,pathlib; p=pathlib.Path(os.environ['KVCOMPASS_TRIAL_COMPILE_DIR']);"
        "print(p); (p/'artifact').touch(); raise SystemExit(" + str(rc) + ")",
    ]
    with pytest.raises(subprocess.CalledProcessError) if rc else nullcontext():
        matrix.run_owned(command, env, log)
    owned = Path(log.read_text().strip())
    assert owned.parent == base.resolve() and not owned.exists()
    assert env["VLLM_CACHE_ROOT"] == "inherited" and "KVCOMPASS_TRIAL_COMPILE_DIR" not in env


def test_calibration_failure_reports_only_counts_and_categories(matrix, tmp_path):
    log = tmp_path / "host-shm.7.fit.log"
    work = tmp_path / "host-shm.7"
    (work / "measure").mkdir(parents=True)
    log.write_text("private ID: stale_or_unrelated_receive")
    (work / "measure/vllm.log").write_text("private URI: too many values to unpack (expected 20)")
    (work / "samples.jsonl").write_text(
        '{"tier":"hbm"}\n{"tier":"dram","receive":{"request_id":"private"}}\n{"tier":"dram"}\n'
    )
    text = " ".join(matrix.calibration_failure(log))
    assert "计时 1/2" in text and "代际不符" in text and "编译工件" in text
    assert "private" not in text and str(tmp_path) not in text
