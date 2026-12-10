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
    cfg.engine_contract = contract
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
        single_cold=False,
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
        if fault == "missing_tp_shard":
            coverage = json.loads(args.manifest.with_suffix(".seed.coverage.json").read_text())
            assert not coverage["complete"]
            assert coverage["groups"][0]["depths"][0] == dict(tokens=2, expected=2, listed=1, readable=1)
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


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "lost_full_suffix",
        "missing_checkpoint",
        "cold_overlap",
        "wrong_epoch",
        "bad_warm_hit",
        "single_cold",
    ],
)
@pytest.mark.parametrize("mtp_tail", [None, 2])
def test_hybrid_multichunk_seed_proves_prefix_checkpoint_and_guard(
    helper, monkeypatch, tmp_path, fault, mtp_tail
):
    hit, guard = 5120, 640
    tokens = list(range(hit + guard + 1))
    depths = list(range(320, len(tokens), 320))
    hashes = {d: d.to_bytes(32, "big") for d in depths}
    contract = dict(
        model_identity={"model": "model"},
        groups=[
            dict(group_idx=0, block_size=320, kind="full_attention"),
            dict(group_idx=1, block_size=640, kind="mamba"),
        ],
        store_key_prefixes={str(g): [key(hashes[320], group=g)[:-64]] for g in [0, 1]},
    )
    if mtp_tail is not None:
        contract["store_checkpoint_split"] = dict(transfer_granularity=guard, tail_tokens=mtp_tail)
    cold_length = hit + (mtp_tail or 1)
    cfg = NS(
        workers=2,
        served_model="test",
        request_timeout_s=1,
        upstream="http://127.0.0.1:8811",
        engine_contract=contract,
        fingerprint=lambda: "test",
    )
    monkeypatch.setattr(helper.Config, "load", lambda _: cfg)
    clock = [0.0]
    monkeypatch.setattr(
        helper, "time", NS(monotonic=lambda: clock[0], sleep=lambda t: clock.__setitem__(0, clock[0] + t))
    )
    calls, listed = [], set()

    def warm(client, options, prompt, rank, name, records):
        assert prompt == tokens[: len(prompt)] and rank == 1
        calls.append(len(prompt))
        for depth in depths:
            if depth < len(prompt) and (fault != "lost_full_suffix" or depth <= 3840):
                # The last complete Full page is submitted much later than its peers.
                if depth != hit + guard:
                    listed.add(key(hashes[depth]))
        if len(prompt) == cold_length and fault != "missing_checkpoint":
            listed.add(key(hashes[hit], group=1))
        if len(prompt) == len(tokens):
            listed.add(key(hashes[hit + guard], group=1))
        cached = (
            (1 if fault == "cold_overlap" else 0)
            if len(calls) == 1
            else (hit + guard if fault == "bad_warm_hit" else hit - 640)
        )
        return dict(failed=False, cached_tokens=cached)

    def all_keys():
        if calls and calls[-1] == len(tokens) and clock[0] >= 6 and fault != "lost_full_suffix":
            listed.add(key(hashes[hit + guard]))
        return listed.copy()

    async def live(c, rank):
        nodes = [
            dict(parent=hashes.get(d - 320), tokens=tokens[d - 320 : d], hash=hashes[d])
            for d in depths
            if d < calls[-1]
        ]
        epoch = "new" if fault == "wrong_epoch" and len(calls) > 1 else "original"
        return epoch, contract, nodes

    monkeypatch.setattr(helper, "snapshot_with_epoch", live)
    monkeypatch.setattr(helper, "complete", warm)
    args = NS(
        manifest=tmp_path / "fixture.keys.json",
        prompt_tokens=tmp_path / "tokens.json",
        rank=1,
        timeout=12,
        config="",
        hit_tokens=hit,
        single_cold=fault == "single_cold",
    )
    args.prompt_tokens.write_text(json.dumps(tokens))
    pool = NS(all_keys=all_keys, media=lambda keys: {k: {"DRAM"} for k in keys}, endpoint="test")
    if fault:
        error = {
            "lost_full_suffix": "physical shards missing",
            "missing_checkpoint": "physical shards missing",
            "single_cold": "physical shards missing",
            "cold_overlap": "cold request",
            "wrong_epoch": "EngineCore epoch",
            "bad_warm_hit": "exceeded the seeded prefix",
        }[fault]
        with pytest.raises((TimeoutError, ValueError), match=error):
            helper.seed(args, pool)
        assert not args.manifest.exists()
        if fault in ("cold_overlap", "lost_full_suffix"):
            assert calls == [cold_length]
        if fault in ("single_cold", "missing_checkpoint"):
            phase = "seed" if fault == "single_cold" else ("prefix" if mtp_tail else "lookahead")
            report = json.loads(args.manifest.with_suffix(f".{phase}.coverage.json").read_text())
            assert all(row["readable"] == 1 for row in report["groups"][0]["depths"])
            assert report["groups"][1]["depths"][0] == dict(tokens=hit, expected=1, listed=0, readable=0)
        return
    helper.seed(args, pool)
    assert calls == [cold_length, 5761] and clock[0] >= 8
    manifest = json.loads(args.manifest.read_text())
    assert key(hashes[hit], group=1) in manifest["keys"]
    assert set(manifest["tail_keys"]) == {
        key(hashes[hit + 320]),
        key(hashes[hit + guard]),
        key(hashes[hit + guard], group=1),
    }


@pytest.mark.parametrize(
    ("hit", "tail", "length", "error"),
    [
        (5120, 2, 5121, "at least 2 trailing prompt tokens"),
        (4800, 2, 5761, "align to the store transfer granularity"),
        (5120, 641, 6401, "exceeds transfer granularity"),
    ],
)
def test_cold_seed_rejects_unreachable_checkpoint_before_touching_pool(
    helper, monkeypatch, tmp_path, hit, tail, length, error
):
    cfg = NS(
        workers=1,
        engine_contract=dict(
            groups=[dict(group_idx=0, kind="mamba", block_size=640)],
            store_checkpoint_split=dict(transfer_granularity=640, tail_tokens=tail),
        ),
    )
    monkeypatch.setattr(helper.Config, "load", lambda _: cfg)
    path = tmp_path / "tokens.json"
    path.write_text(json.dumps(list(range(length))))
    args = NS(
        manifest=tmp_path / "keys.json",
        prompt_tokens=path,
        hit_tokens=hit,
        config="",
        rank=0,
        single_cold=False,
    )
    with pytest.raises(ValueError, match=error):
        helper.seed(args, pool=None)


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
