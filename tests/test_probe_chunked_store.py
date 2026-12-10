"""Hardware probe must distinguish missing physical Full pages from sparse Mamba replay limits."""

import hashlib
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("probe_chunked_store")


def test_physical_key_plan_uses_native_chain_for_each_shard(probe, monkeypatch):
    tokens = list(range(5761))
    group_0 = ["g0-head0@", "g0-head1@"]
    layout = dict(
        cache_geometry={"hash_block_size": 64},
        cache_transfer_granularity=640,
        prefix_caching_hash_algo="sha256",
        store_key_prefixes={"0": group_0, "1": ["g1@"]},
        groups=[dict(group_idx=0, block_size=320), dict(group_idx=1, block_size=640)],
    )
    calls = []
    root = b"root"

    def native_hash(fn, parent, segment):
        calls.append((parent, segment))
        return fn((parent or root) + bytes(n % 256 for n in segment)).digest()

    def by_name(algo):
        assert algo == "sha256"
        return hashlib.sha256

    monkeypatch.setitem(sys.modules, "vllm.utils.hashing", NS(get_hash_fn_by_name=by_name))
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.core.kv_cache_utils",
        NS(init_none_hash=lambda _: None, hash_block_tokens=native_hash),
    )
    pages = probe.physical_pages(layout, tokens)
    assert list(pages[0]) == list(range(320, 5761, 320))
    assert list(pages[1]) == list(range(640, 5761, 640))
    assert len(calls) == 90 and calls[0] == (None, tokens[:64])
    assert calls[-1][1] == tokens[5696:5760]
    suffix = hashlib.sha256(calls[-1][0] + bytes(n % 256 for n in calls[-1][1])).hexdigest()
    assert pages[0][5760] == [prefix + suffix for prefix in group_0]
    assert pages[1][5760] == ["g1@" + suffix]


def test_missing_attention_and_missing_recurrent_state_are_distinct(probe):
    layout = {
        "groups": [
            dict(group_idx=0, kind="full_attention", block_size=320),
            dict(group_idx=1, kind="mamba", block_size=640),
        ]
    }
    pages = {
        0: {d: [str(d)] for d in range(320, 5761, 320)},
        1: {d: [f"{d}a", f"{d}b"] for d in range(640, 5761, 640)},
    }
    media = {str(d): {"DRAM"} for d in range(320, 5761, 320)}
    media.update({"3840a": {"DRAM"}, "3840b": {"SSD"}, "5120a": {"SSD"}})
    r = probe.physical_coverage(layout, pages, media)
    assert r["full_pages_complete"] and r["common_checkpoint_depths"] == [3840]
    assert r["groups"][1]["incomplete_checkpoint_shards"] == {5120: ["5120b"]}
    for depth in range(4160, 5761, 320):
        del media[str(depth)]
    r = probe.physical_coverage(layout, pages, media)
    assert not r["full_pages_complete"]
    assert set(r["groups"][0]["missing_full_pages"]) == set(range(4160, 5761, 320))


@pytest.mark.parametrize(("repair_at_replay", "expected"), [(False, True), (True, False)])
def test_probe_freezes_cold_evidence_before_reset(tmp_path, monkeypatch, probe, repair_at_replay, expected):
    report = tmp_path / "coverage.json"
    log = tmp_path / "vllm.log"
    log.touch()
    state = set()
    pages = {0: {4: ["first"], 8: ["last"]}}
    layout = dict(
        runtime_limits=dict(max_num_batched_tokens=4, max_model_len=128),
        groups=[dict(kind="full_attention", block_size=4, group_idx=0)],
        prefix_caching_hash_algo="sha256",
        cache_transfer_granularity=4,
        engine_epoch="abc",
        engine_state_event_source="local_block_pools",
    )
    pool = NS(all_keys=lambda: set(state), media=lambda keys: {k: {"DRAM"} for k in keys})
    monkeypatch.setattr(probe, "calibration_prompt", lambda *args: list(range(9)))
    monkeypatch.setattr(probe, "physical_pages", lambda *_: pages)
    monkeypatch.setattr(probe, "measurement_epoch", lambda *_: (11, 1.0))
    monkeypatch.setattr(probe, "wait_for_measurement", lambda *_: (11, 1.0))
    monkeypatch.setattr(
        probe, "local_status", lambda *_: {"discovery": {"ranks": [{"recovery_generation": 2}]}}
    )
    monkeypatch.setattr(probe, "reset_local", lambda _: None)

    async def same_engine(*_):
        return None

    monkeypatch.setattr(probe, "check_engine_epoch", same_engine)

    def send(client, options, tokens, rank, directory, pid, name):
        if name == "cold":
            state.update(["first"] if repair_at_replay else ["first", "last"])
            with log.open("a") as out:
                for n in (4, 4, 1):
                    row = {"rank": 0, "request_id": "only", "scheduled_tokens": n}
                    print("KVCOMPASS_STORE_STEP", json.dumps(row), file=out)
        else:
            assert json.loads(report.read_text())["after_cold"]["full_pages_complete"] is expected
            state.add("last")
        external = 0 if name == "cold" else 8
        return dict(engine_request_id="only", local=0, external=external, cached=external)

    monkeypatch.setattr(probe, "send_request", send)
    args = (
        NS(served_model="test", fingerprint=lambda: "config"),
        None,
        pool,
        layout,
        tmp_path,
        report,
        0,
        9,
        0,
        8,
    )
    if expected:
        probe.probe(*args)
    else:
        with pytest.raises(RuntimeError, match="physical Full"):
            probe.probe(*args)
    result = json.loads(report.read_text())
    assert result["passed"] is expected
    assert result["replay"]["external"] == 8
    assert len(result["cold_steps"]) == 3
