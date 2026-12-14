"""Cross-trial comparisons must never upgrade invalid or mismatched data into a win."""

import importlib
import sys
from pathlib import Path

import pytest


def csv_row(run, ttft, tpot, throughput):
    (run / "result.rows.csv").write_text(f"m,t,100,512,233,64,0,0,0,{ttft},0,{tpot},0,0,{throughput}\n")


@pytest.fixture
def pair(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    module = importlib.import_module("compare_store_pair")
    adaptive, offonly = tmp_path / "adaptive", tmp_path / "offonly"
    for run in (adaptive, offonly):
        run.mkdir()
        (run / "dataset.sha256").write_text("b" * 64 + f"  /private/{run.name}/data\n")
    csv_row(adaptive, 95, 11, 103)
    csv_row(offonly, 100, 10, 100)

    def check(run, expected, tokens, *, offonly, expected_concurrency, dataset_label):
        assert expected == {"hit30": 190, "hit50": 233, "hit80": 228}[dataset_label]
        assert tokens == 512 and expected_concurrency == 64 and offonly == (run.name == "offonly")
        return not (run / "failed").exists(), "无效\n回载失败"

    def profile(path):
        assert path.name == ("vllm.log" if path.parent == adaptive else "deploy.log")
        return {"pool_blocks": 1258, "model": "private", "speculative_config": {"enforce_eager": True}}

    monkeypatch.setattr(module, "summarize", check)
    monkeypatch.setattr(module, "read_profile", profile)
    return module, adaptive, offonly


@pytest.mark.parametrize("dataset", ["hit80", "hit50", "hit30"])
def test_comparable_boundary_and_nonwinning_pair(pair, dataset):
    module, adaptive, offonly = pair
    valid, text = module.compare(adaptive, offonly, dataset)
    assert valid and "TTFT -5.00%，TPOT +10.00%，吞吐 +3.00%" in text
    assert "吞吐 ≥ +3% 达标，TTFT ≤ -5% 达标" in text and "private" not in text
    assert module.compare(adaptive, offonly, dataset, require_throughput=True)[0]
    csv_row(adaptive, 95.01, 10, 102.99)
    assert not module.compare(adaptive, offonly, dataset, require_throughput=True)[0]
    valid, text = module.compare(adaptive, offonly, dataset)
    assert valid and text.count("未达标") == 2


@pytest.mark.parametrize("digest", [None, "a" * 64, "b" * 64 + "\n" + "b" * 64, "bad"])
def test_mismatched_or_missing_hash_never_gets_a_verdict(pair, digest):
    module, adaptive, offonly = pair
    receipt = offonly / "dataset.sha256"
    if digest is None:
        receipt.unlink()
    else:
        receipt.write_text(digest)
    comparable, text = module.compare(adaptive, offonly, "hit30")
    assert not comparable and "仅趋势，非同口径" in text and "SHA-256" in text
    assert "吞吐 +3.00%" in text and "达标" not in text


def test_profile_mismatch_hides_values_and_returns_nonzero(pair, monkeypatch, capsys):
    module, adaptive, offonly = pair
    profile = module.read_profile

    def mismatch(path):
        result = profile(path)
        if path.parent == adaptive:
            result["speculative_config"]["enforce_eager"] = False
            result["model"] = "other-private-path"
        return result

    monkeypatch.setattr(module, "read_profile", mismatch)
    args = ["pair", "--adaptive", str(adaptive), "--offonly", str(offonly), "--dataset", "hit50"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit, match="1"):
        module.main()
    text = capsys.readouterr().out
    assert "实际配置不同 model、speculative_config" in text
    assert "仅趋势，非同口径" in text and "达标" not in text and "private" not in text


def test_no_gains_for_alias_or_failed_trial(pair):
    module, adaptive, offonly = pair
    alias = adaptive.parent / "alias"
    alias.symlink_to(adaptive, target_is_directory=True)
    valid, text = module.compare(adaptive, alias, "hit80")
    assert not valid and "同一目录" in text and "%" not in text
    (offonly / "failed").touch()
    (offonly / "result.rows.csv").unlink()
    valid, text = module.compare(adaptive, offonly, "hit80")
    assert not valid and "offonly 无效" in text and "%" not in text


@pytest.mark.parametrize("mode", ["hbm-dram", "hbm-dram-ssd"])
def test_both_matching_8gib_receipts_are_not_the_requested_experiment(pair, monkeypatch, mode):
    module, adaptive, offonly = pair
    receipt = dict(mode=mode, dram_bytes=8 * 1024**3, config_sha256="a" * 64)
    monkeypatch.setattr(module, "media_receipt", lambda *args, **kwargs: receipt)
    valid, text = module.compare(adaptive, offonly, "hit80")
    assert not valid and "16 GiB" in text and "未计算收益" in text and "%" not in text
