import importlib
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS

import httpx
import pytest


@pytest.fixture
def lookahead(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("store_calibration_lookahead")


def test_fixture_guard_uses_group_specific_native_030_alignment(lookahead):
    layout = dict(
        cache_geometry={"hit_alignment_tokens": 16},
        eagle_full_group_ids=[0],
        groups=[dict(group_idx=0, block_size=128), dict(group_idx=1, block_size=1536)],
    )
    assert lookahead.fixture_guard(layout) == 16
    layout["cache_geometry"]["hit_alignment_tokens"] = 1536
    assert lookahead.fixture_guard(layout) == 128
    layout["eagle_full_group_ids"] = []
    assert lookahead.fixture_guard(layout) == 0


@pytest.mark.parametrize(
    "fault", [None, "config", "epoch", "cold", "prefix_as_tail", "unknown_tail", "unproven"]
)
def test_only_proven_guard_rewrites_can_be_removed(lookahead, tmp_path, monkeypatch, fault):
    head = "m@dcp:0@head_or_tp_rank:0@pp_rank:0@group:0@cache_role:kv@cache_family:default@"
    raw = [bytes([i]) * 32 for i in (1, 2, 3)]
    keys = [head + h.hex() for h in raw]
    contract = dict(
        model_identity=dict(model="/models/m"),
        groups=[dict(group_idx=0, block_size=2)],
        store_key_prefixes={"0": [head]},
    )
    cfg = NS(
        served_model="alias",
        ssd_enabled=False,
        engine_state_offload=True,
        engine_contract=contract,
        workers=1,
        fingerprint=lambda: "measure",
    )
    tokens = [1, 2, 3, 4, 5, 6, 7]
    nodes = [
        dict(hash=h, parent=raw[i - 1] if i else None, tokens=tokens[2 * i : 2 * i + 2])
        for i, h in enumerate(raw)
    ]
    prefix, tail = [keys[0]], [keys[1]]
    if fault == "prefix_as_tail":
        tail, prefix = prefix, tail
    seed = dict(
        schema=1,
        endpoint="http://pool/batch_query_keys",
        engine_epoch="stale" if fault == "epoch" else "now",
        model="alias",
        store_model="m",
        config_sha256="old" if fault == "config" else "measure",
        rank=0,
        prompt_sha256=lookahead.digest(tokens),
        hit_tokens=2,
        keys=prefix,
        keys_sha256=lookahead.digest(prefix),
        tail_keys=tail,
        tail_keys_sha256=lookahead.digest(tail),
        cold_seed_new_keys_sha256="old" if fault == "cold" else lookahead.digest(sorted(prefix + tail)),
    )
    tokens_path, manifest_path = tmp_path / "tokens", tmp_path / "manifest"
    tokens_path.write_text(json.dumps(tokens))
    manifest_path.write_text(json.dumps(seed))

    async def snapshot(cfg, rank):
        return "now", contract, nodes[:1] if fault == "unproven" else nodes

    monkeypatch.setattr(lookahead, "snapshot_with_epoch", snapshot)
    monkeypatch.setattr(lookahead.Config, "load", lambda path: cfg)
    present = {keys[0], keys[1], "unrelated-preexisting-key"}
    if fault == "unknown_tail":
        present.add(keys[2])
    removed = []

    def post(url, json):
        assert url == "http://pool/memory/evict" and set(json) == {"chunk_hashes"}
        removed.extend(json["chunk_hashes"])
        present.difference_update(json["chunk_hashes"])
        return httpx.Response(
            200, request=httpx.Request("POST", url), json={"status": "success", "num_evicted": 1}
        )

    pool = NS(
        endpoint=seed["endpoint"], base="http://pool", all_keys=lambda: present.copy(), client=NS(post=post)
    )
    monkeypatch.setattr(lookahead, "StorePool", lambda: nullcontext(pool))
    tick = iter(range(60))
    monkeypatch.setattr(lookahead, "time", NS(monotonic=lambda: next(tick), sleep=lambda _: None))
    if fault:
        with pytest.raises(ValueError):
            lookahead.prepare_lookahead("cfg", tokens_path, manifest_path, 0, 2)
        assert removed == []
    else:
        lookahead.prepare_lookahead("cfg", tokens_path, manifest_path, 0, 2)
        assert removed == [keys[1]] and present == {keys[0], "unrelated-preexisting-key"}
