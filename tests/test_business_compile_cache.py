"""Compile artifacts must not cross a business vllm serve boundary."""

import json
import os
import sys
from pathlib import Path

import pytest

from kvcompass_ascend.config import Config
from kvcompass_ascend.store_media import BUSINESS, LOCAL, business_fields


@pytest.fixture
def launcher(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import serve_store_tiers
    import store_media_check
    from store_reference import business_profile, configure

    model = tmp_path / "model"
    model.mkdir()
    settings = dict(MODEL_PATH=str(model))
    configure(dict(business_profile(), model=str(model)), settings)
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("KVCOMPASS_STORE_ROUTING", "adaptive")
    monkeypatch.delenv("KVCOMPASS_TRIAL_COMPILE_DIR", raising=False)
    monkeypatch.delenv("KV_TRANSFER_CONFIG", raising=False)
    for name in ("MMC_LOCAL_CONFIG_PATH", "MMC_META_CONFIG_PATH"):
        path = tmp_path / name
        path.touch()
        monkeypatch.setenv(name, str(path))
    old = tmp_path / "inherited"
    old.mkdir()
    (old / "graph").write_text("old artifact")
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(old))
    monkeypatch.setenv("VLLM_COMPILE_CACHE_DIR", str(old))
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "0")
    monkeypatch.setattr(store_media_check, "current", business_fields)
    monkeypatch.setattr(store_media_check, "verify_business_calibration", lambda *args: None)
    return serve_store_tiers


@pytest.mark.parametrize("media", BUSINESS)
@pytest.mark.parametrize("managed", [True, False])
def test_every_launch_is_cold_even_with_stale_artifacts(
    launcher, media, managed, tmp_path, monkeypatch, capsys
):
    parent = tmp_path / "private scratch"
    if managed:
        parent.mkdir()
        monkeypatch.setenv("KVCOMPASS_TRIAL_COMPILE_DIR", str(parent))
    cfg = Config(
        namespace=f"qwen3.8:{media}:case",
        affinity_enabled=True,
        engine_state_offload=media != LOCAL,
        engine_contract={"tensor_parallel_size": 2},
    )
    monkeypatch.setattr(launcher.Config, "load", lambda path: cfg)
    arms = ["bootstrap", *([] if media == LOCAL else ["measure"]), "offonly", "adaptive", "adaptive"]
    seen = set()
    for arm in arms:
        # Deliberately reuse the adaptive directory to simulate stale files after a crash.
        run = tmp_path / arm
        run.mkdir(exist_ok=True)
        phase = "active" if arm in ("offonly", "adaptive") else arm
        cfg.ssd_enabled = phase == "active" and media != LOCAL
        if phase == "active":
            receipt = dict(business_fields(media), arm=arm)
            (run / "store-media.json").write_text(json.dumps(receipt))
        config = None if phase == "bootstrap" else tmp_path / (phase + ".json")
        env = launcher.launch(phase, config, run, media=media, offonly=arm == "offonly")
        root = Path(env["VLLM_CACHE_ROOT"])
        assert root.is_absolute() and root.parent == (parent if managed else run).resolve()
        assert root not in seen and not list(root.iterdir()) and not root.stat().st_mode & 0o077
        seen.add(root)
        (root / "graph").write_text(arm)
        line = capsys.readouterr().out.strip()
        assert line.startswith("VLLM_CACHE_ISOLATION ")
        assert json.loads(line.split(" ", 1)[1]) == dict(
            mode=media, arm=arm, VLLM_CACHE_ROOT=str(root), temporary_parent=managed
        )
        assert "VLLM_COMPILE_CACHE_DIR" not in env and "KVCOMPASS_TRIAL_COMPILE_DIR" not in env
        for name in (
            "COMPILATION_CONFIG",
            "SPECULATIVE_CONFIG",
            "EXECUTION_MODE",
            "VLLM_DISABLE_COMPILE_CACHE",
        ):
            assert env[name] == os.environ[name]
        assert ("KV_TRANSFER_CONFIG" in env) == (media != LOCAL)
    assert all((root / "graph").is_file() for root in seen)
    old = tmp_path / "inherited"
    assert os.environ["VLLM_CACHE_ROOT"] == os.environ["VLLM_COMPILE_CACHE_DIR"] == str(old)
    assert (old / "graph").read_text() == "old artifact" and list(old.iterdir()) == [old / "graph"]


def test_private_cache_failure_cannot_fall_back_to_shared_directory(launcher, monkeypatch, tmp_path):
    monkeypatch.setenv("KVCOMPASS_TRIAL_COMPILE_DIR", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError):
        launcher.launch("bootstrap", None, tmp_path / "bootstrap", media=LOCAL)


@pytest.mark.parametrize("key", ["cache_dir", "local_cache_dir"])
def test_explicit_compilation_path_cannot_bypass_isolation(launcher, monkeypatch, tmp_path, key):
    monkeypatch.setenv("COMPILATION_CONFIG", json.dumps({key: str(tmp_path / "inherited")}))
    with pytest.raises(ValueError, match="cache paths"):
        launcher.launch("bootstrap", None, tmp_path / "bootstrap", media=LOCAL)


def test_unscoped_launch_keeps_original_compilation_settings(launcher, tmp_path, capsys):
    env = launcher.launch("bootstrap", None, tmp_path / "legacy")
    assert env["VLLM_CACHE_ROOT"] == env["VLLM_COMPILE_CACHE_DIR"] == str(tmp_path / "inherited")
    assert not capsys.readouterr().out


def test_actual_exec_receives_private_root_without_eager_override(launcher, monkeypatch, tmp_path):
    import store_reference

    run = tmp_path / "bootstrap"
    profile = dict(store_reference.business_profile(), model=os.environ["MODEL_PATH"])
    monkeypatch.setattr(store_reference, "business_profile", lambda: profile)
    monkeypatch.setattr(sys, "argv", ["launch", "bootstrap", "--media", LOCAL, "--run", str(run)])
    monkeypatch.setenv("KVCOMPASS_BUSINESS_ARGS", "1")
    monkeypatch.delenv("KVCOMPASS_STORE_REFERENCE_LOG", raising=False)
    child = {}
    monkeypatch.setattr(os, "execvpe", lambda cmd, argv, env: child.update(argv=argv, env=env))
    launcher.main()
    env = child["env"]
    assert Path(env["VLLM_CACHE_ROOT"]).parent == run.resolve()
    assert Path(child["argv"][1]).name == "serve_backend.sh"
    assert "--enforce-eager" not in child["argv"] and env["EXECUTION_MODE"] == "graph"
    assert json.loads(env["COMPILATION_CONFIG"])["cudagraph_mode"] == "FULL_DECODE_ONLY"
    assert json.loads(env["SPECULATIVE_CONFIG"]) == {
        "method": "mtp",
        "num_speculative_tokens": 3,
        "enforce_eager": True,
    }
