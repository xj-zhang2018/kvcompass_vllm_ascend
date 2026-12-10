"""MetaService fixture ownership, endpoint isolation, and non-destructive placement."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace as NS

import httpx
import pytest


@pytest.fixture
def helper(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("store_calibration_pool")


def key(digest, group=0, head=0, model="model"):
    prefix = f"{model}@dcp:0@head_or_tp_rank:{head}@pp_rank:0@group:{group}"
    return prefix + "@cache_role:kv@cache_family:default@" + digest.hex()


def test_fixture_only_owns_hashes_on_its_exact_token_chain(helper):
    a, b, gap, other = (bytes([i]) * 32 for i in range(4))
    nodes = [
        dict(hash=b, parent=a, tokens=[3, 4]),
        dict(hash=a, parent=None, tokens=[1, 2]),
        dict(hash=other, parent=a, tokens=[9, 9]),
        dict(hash=gap, parent=other, tokens=[3, 4]),
    ]
    config = dict(
        model_identity={"model": "/tmp/model/"},
        groups=[dict(group_idx=0, block_size=2), dict(group_idx=1, block_size=4)],
    )
    model, groups, ends = helper.prefix_ownership(config, nodes, [1, 2, 3, 4, 7])
    assert helper.owned_keys(
        [key(a), key(a, group=1), key(b, group=1, head=2), key(other), key(gap), key(b, model="unrelated")],
        model,
        groups,
        ends,
    ) == {key(a), key(b, group=1, head=2)}


def test_seed_manifest_placement_and_meta_counters(helper, monkeypatch, tmp_path):
    raw = bytes(range(32))
    real = key(raw)
    requests = []
    state = ["DRAM"]

    def handle(request):
        route = request.url.path
        if route == "/get_all_keys":
            return httpx.Response(200, text=real + "\n")
        if route == "/metrics/summary":
            return httpx.Response(200, text="keys=3 get_hit_dram=12 get_hit_ssd=3 rewarm=3 rewarm_fail=0")
        if route == "/batch_query_keys":
            assert request.url.params["keys"] == real
            return httpx.Response(
                200,
                json=dict(
                    success=True,
                    data=[
                        dict(
                            key=real,
                            size=8,
                            numBlobs=len(state),
                            valid=True,
                            blobs=[dict(medium=x, state=1) for x in state],
                        )
                    ],
                ),
            )
        args = json.loads(request.content)
        assert args["chunk_hashes"] == [real]
        requests.append((route, args))
        if route == "/memory/evict":
            assert args["locations"] == ["LocalCPUBackend"]
            state[:] = ["SSD"]
            return httpx.Response(200, json={"status": "success"})
        assert route == "/memory/prefetch"
        state[:] = ["DRAM", "SSD"]
        return httpx.Response(200, json={"status": "prefetch_started"})

    monkeypatch.setattr(helper, "_endpoint", lambda: "http://meta:8000/batch_query_keys")
    transport = httpx.MockTransport(handle)
    factory = httpx.Client
    monkeypatch.setattr(helper.httpx, "Client", lambda **kwargs: factory(transport=transport, **kwargs))
    with helper.StorePool() as pool:
        assert pool.all_keys() == {real}
        assert pool.counters() == dict(get_hit_dram=12, get_hit_ssd=3, rewarm=3, rewarm_fail=0)
        opts = NS(manifest=tmp_path / "manifest.json", tier="ssd", timeout=2)
        manifest = dict(
            schema=1,
            keys=[real],
            keys_sha256=helper.digest([real]),
            tail_keys=[],
            tail_keys_sha256=helper.digest([]),
            cold_seed_new_keys_sha256=helper.digest([real]),
            store_model="model",
            endpoint=pool.endpoint,
        )
        opts.manifest.write_text(json.dumps(manifest))
        helper.place(opts, pool)
        assert pool.media([real]) == {real: {"SSD"}}
        opts.tier = "dram"
        helper.place(opts, pool)
        assert pool.media([real]) == {real: {"DRAM", "SSD"}}
        helper.place(opts, pool)
        for changed in (
            dict(endpoint="http://elsewhere"),
            dict(keys=[key(b"z" * 32)]),
            dict(store_model="no"),
        ):
            opts.manifest.write_text(json.dumps(dict(manifest, **changed)))
            with pytest.raises(ValueError, match="unmodified seed manifest"):
                helper.place(opts, pool)
    assert [r[0] for r in requests] == ["/memory/evict", "/memory/prefetch"]


@pytest.mark.parametrize("fault", [None, "foreign", "missing_tp_shard"])
def test_seed_writes_only_verified_cold_prompt_keys(helper, monkeypatch, tmp_path, fault):
    tokens = [1, 2, 3, 4, 5]
    raw, tail = b"a" * 32, b"b" * 32
    shard = key(raw)
    current_keys = {key(b"x" * 32)}
    cfg = NS(
        workers=2,
        upstream="http://127.0.0.1:8811",
        request_timeout_s=5,
        served_model="api-alias",
        fingerprint=lambda: "fixture",
    )
    contract = dict(
        model_identity=dict(model="/sd/model"),
        groups=[dict(group_idx=0, block_size=2, kind="full_attention")],
        store_key_prefixes={"0": [key(raw, head=h)[:-64] for h in (0, 1)]},
    )
    monkeypatch.setattr(helper.Config, "load", lambda path: cfg)

    async def live_config(c, rank):
        assert c is cfg and rank == 0
        return (
            "test-epoch",
            contract,
            [
                dict(parent=None, tokens=[1, 2], hash=raw),
                dict(parent=raw, tokens=[3, 4], hash=tail),
            ],
        )

    def warm(client, options, prompt, rank, case, log):
        assert prompt == tokens and rank == 0 and options.model == cfg.served_model
        current_keys.add(shard)
        current_keys.update([key(tail), key(tail, head=1)])
        if fault != "missing_tp_shard":
            current_keys.add(key(raw, head=1))
        if fault == "foreign":
            current_keys.add(key(b"y" * 32))
        return dict(failed=False, cached_tokens=0)

    clock = [0.0]
    monkeypatch.setattr(
        helper, "time", NS(monotonic=lambda: clock[0], sleep=lambda n: clock.__setitem__(0, clock[0] + n))
    )
    monkeypatch.setattr(helper, "snapshot_with_epoch", live_config)
    monkeypatch.setattr(helper, "complete", warm)
    args = NS(
        config="config",
        rank=0,
        hit_tokens=2,
        manifest=tmp_path / "manifest.json",
        prompt_tokens=tmp_path / "tokens",
        timeout=3,
    )
    args.prompt_tokens.write_text(json.dumps(tokens))
    pool = NS(
        endpoint="http://meta:8000/batch_query_keys",
        all_keys=lambda: set(current_keys),
        media=lambda keys: {k: {"DRAM"} for k in keys},
    )
    if fault:
        error, message = (
            (ValueError, "unverified keys")
            if fault == "foreign"
            else (TimeoutError, "1 physical shards missing")
        )
        with pytest.raises(error, match=message):
            helper.seed(args, pool)
        assert not args.manifest.exists()
        return
    helper.seed(args, pool)
    manifest = json.loads(args.manifest.read_text())
    assert manifest["keys"] == sorted([shard, key(raw, head=1)]) and manifest["model"] == cfg.served_model
    assert manifest["tail_keys"] == sorted([key(tail), key(tail, head=1)])
    assert manifest["cold_seed_new_keys_sha256"] == helper.digest(
        sorted(manifest["keys"] + manifest["tail_keys"])
    )
    assert manifest["prompt_sha256"] == helper.digest(tokens)
    with pytest.raises(FileExistsError):
        helper.seed(args, pool)


def test_store_key_layout_survives_snapshot_serialization():
    import msgpack
    from test_engine_state import layout

    from kvcompass_ascend.engine_state import EngineRegistry

    rec = layout()
    rec["engine_state_offload"] = True
    rec["store_key_prefixes"] = {
        "0": [key(b"x" * 32)[:-64]],
        "1": [key(b"x" * 32, group=1, head=h)[:-64] for h in (0, 1)],
    }
    registry = EngineRegistry(rec)
    response = registry.request({"op": "hello"})
    actual = msgpack.unpackb(msgpack.packb(response, use_bin_type=True), raw=False)
    assert actual["contract"]["store_key_prefixes"] == rec["store_key_prefixes"]
    del rec["store_key_prefixes"]["1"]
    with pytest.raises(ValueError, match="every physical group"):
        EngineRegistry(rec)
