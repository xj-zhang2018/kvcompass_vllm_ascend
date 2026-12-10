"""Replay the AscendStore 0.30 bulk save methods without NPU hardware.

Set VLLM_ASCEND_SOURCE to a v0.30.0 source checkout, or place the published
source directory next to this checkout. CPU-only dependencies are the repo's
pytest/msgspec stack. Device buffers, model execution and the remote pool are
stand-ins. Both arms use the MemCache backend's real requires-exists policy.
"""

from __future__ import annotations

import ast
import functools
import hashlib
import itertools
import logging
import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import compress
from pathlib import Path
from types import SimpleNamespace as NS
from typing import cast, overload

import pytest
from test_wire import upstream_classes

from kvcompass_ascend.store_checkpoint import install_store_checkpoint_split

ROOT = Path(__file__).resolve().parents[1]


def load_definitions(path, names, scope):
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
    assert {node.name for node in tree.body} == set(names)
    if isinstance(names, dict):
        for cls in tree.body:
            methods = names[cls.name].split()
            cls.body = [method for method in cls.body if getattr(method, "name", None) in methods]
            assert {method.name for method in cls.body} == set(methods)
            cls.bases, cls.keywords, cls.decorator_list = [], [], []
    exec(compile(tree, str(path), "exec"), scope)


@pytest.fixture(scope="module")
def native():
    checkout = os.environ.get("VLLM_ASCEND_SOURCE")
    root = Path(checkout) if checkout else ROOT.parent / "vllm-ascend-releases-v0.30.0"
    store = root / "vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store"
    if not checkout and not store.is_dir():
        pytest.skip("set VLLM_ASCEND_SOURCE to the vLLM-Ascend 0.30.0 checkout")
    scope = dict(
        dataclass=dataclass,
        field=field,
        overload=overload,
        itertools=itertools,
        functools=functools,
        BlockHashList=list,
        BlockPool=object,
        KVCacheBlock=NS,
        FullAttentionSpec=type("FullAttentionSpec", (NS,), {}),
        ChunkedLocalAttentionSpec=type("ChunkedLocalAttentionSpec", (NS,), {}),
        MambaSpec=type("MambaSpec", (NS,), {}),
        Sequence=Sequence,
        cast=cast,
        compress=compress,
        BlockHash=bytes,
        cdiv=lambda n, d: -(-n // d),
        envs=NS(VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=False),
        BlockStored=upstream_classes().BlockStored,
        logger=logging.getLogger("store-replay"),
        # These arrays are scheduler IPC buffers. This in-process test uses the same block IDs directly.
        np=NS(asarray=lambda values, dtype: list(values), int64="int64"),
    )
    v1 = ROOT / "evidence/upstream_vllm_v0_30_0/vllm/v1"
    load_definitions(v1 / "kv_cache_interface.py", ["get_mamba_prefill_checkpoint_position"], scope)
    load_definitions(
        v1 / "core/sched/scheduler.py",
        {"Scheduler": "_mamba_block_aligned_split _reserve_prefill_lookahead"},
        scope,
    )
    scope["_original_mamba_block_aligned_split"] = scope["Scheduler"]._mamba_block_aligned_split
    scope["_get_sparse_index_kpool"] = lambda model: None
    platform = root / "vllm_ascend/patch/platform"
    load_definitions(platform / "patch_kv_cache_coordinator.py", ["_skips_eagle_block_drop"], scope)
    load_definitions(platform / "patch_mamba_block_aligned_split.py", ["_mamba_block_aligned_split"], scope)
    scope["Scheduler"]._mamba_block_aligned_split = scope["_mamba_block_aligned_split"]
    load_definitions(
        v1 / "core/single_type_kv_cache_manager.py",
        {
            "MambaManager": "allocate_new_blocks _relocate_speculative_block find_longest_cache_hit",
            "FullAttentionManager": "find_longest_cache_hit",
        },
        scope,
    )
    for name in ("MambaManager", "FullAttentionManager"):
        scope[name].supports_fine_grained_hash_lookup = True
    load_definitions(
        v1 / "core/kv_cache_utils.py",
        ["maybe_convert_block_hash", "resolve_block_hashes", "BlockHashListWithBlockSize"],
        scope,
    )
    load_definitions(
        store / "metadata.py",
        "KeyMetadata ReqMeta RequestTracker ChunkedTokenDatabase get_block_hashes _LazyGroupedBlockHashList "
        "normalize_block_ids_by_group block_hash_to_str block_hash_to_bytes get_group_block_size".split(),
        scope,
    )
    load_definitions(
        store / "pool_scheduler.py",
        {
            "KVPoolScheduler": (
                "_process_new_request _process_running_cached_request _sync_swa_block_ids "
                "_get_last_chunk_tokens_num _build_req_meta _floor_to_cache_transfer_granularity"
            )
        },
        scope,
    )
    load_definitions(
        store / "kv_transfer.py",
        {
            "KVTransferThread": (
                "_get_block_size _skip_null_blocks _get_missing_indices lookup update_kv_event"
            ),
            "KVCacheStoreSendingThread": "_handle_stored_request",
        },
        scope,
    )
    source = store / "coordinator.py"
    load_definitions(source, ["_find_longest_cache_hit", "_HBMBlockHash", "ExternalCachedBlockPool"], scope)
    load_definitions(
        source,
        {"AscendStoreCoordinator": "find_longest_cache_hit _find_hit_blocks block_hashes_for_spec"},
        scope,
    )
    return NS(**scope)


class Pool:
    requires_exists_before_put = True  # MemcacheBackend inherits this from AscendStore's Backend.

    def __init__(self):
        self.keys = set()
        self.queries = []

    def put(self, keys, addresses, sizes):
        assert len(keys) == len(addresses) == len(sizes)
        self.keys.update(keys)
        return True

    def exists(self, keys):
        self.queries.append(tuple(keys))
        return [int(key in self.keys) for key in keys]


def replay(native, length, *, patched, connector_events):
    sizes = [320, 640, 640, 640]
    hash_size = 64
    hashes = [hashlib.sha256(str(i).encode()).digest() for i in range(length // hash_size)]
    tokens = list(range(length))
    request = NS(
        req_id="r",
        num_tokens=length,
        num_prompt_tokens=length,
        num_computed_tokens=0,
        has_encoder_inputs=False,
        shared_prefix_boundary=0,
        num_output_placeholders=0,
        prompt_token_ids=tokens,
        all_token_ids=tokens,
        block_hashes=hashes,
    )
    scheduler = native.KVPoolScheduler()
    scheduler.__dict__.update(
        vllm_config=NS(use_v2_model_runner=False),
        load_specs={},
        _request_trackers={},
        _unfinished_requests={"r": (request, None)},
        enable_kv_events=connector_events,
        _discard_partial_chunks=True,
        grouped_block_size=sizes,
        original_block_size=sizes,
        num_speculative_blocks_by_group={1: 1, 2: 1, 3: 1},
        kv_cache_group_families=["default"] * len(sizes),
        layerwise_offload=False,
        hash_block_size=hash_size,
        cache_transfer_granularity=640,
        save_decode_cache=False,
        swa_group_ids=set(),
        retention_interval=None,
    )
    engine = native.Scheduler()
    engine.__dict__.update(
        vllm_config=NS(kv_transfer_config=NS(is_kv_producer=True, is_kv_consumer=True), model_config=NS()),
        cache_config=NS(block_size=640),
        use_eagle_block_drop=True,
        mamba_has_prefill_checkpoint_blocks=False,
        hash_block_size=hash_size,
        mamba_partial_cache_hit=False,
        mamba_fine_grained_prefix_cache=False,
        max_num_scheduled_tokens=4096,
        scheduler_config=NS(long_prefill_token_threshold=0),
        num_prefill_lookahead=1,
        need_mamba_block_aligned_split=True,
        connector=NS(connector_scheduler=scheduler),
    )
    if patched:
        assert install_store_checkpoint_split(engine, 640)

    managers = []
    ids = itertools.count(1)
    for group in range(1, len(sizes)):
        manager = native.MambaManager()
        manager.__dict__.update(
            kv_cache_spec=native.MambaSpec(block_size=sizes[group]),
            block_size=sizes[group],
            num_speculative_blocks=1,
            mamba_cache_mode="align",
            req_to_blocks={"r": []},
            _partial_hit_reqs={},
            _checkpoints={},
            _allocated_block_reqs=set(),
            last_state_block_idx={},
            _null_block=NS(block_id=0),
            block_pool=NS(
                get_new_blocks=lambda n: [NS(block_id=next(ids), ref_cnt=1) for _ in range(n)],
                is_block_writable=lambda block: block.ref_cnt == 1,
            ),
        )
        managers.append(manager)

    # The model writes only its terminal running state in this layout.
    # Reject a PUT if its key labels the physical source with a different depth.
    physical_depths = {}

    def prepare(start, end, blocks, *, kv_cache_group_id, block_id):
        if kv_cache_group_id:
            assert physical_depths[block_id] == end
        return [block_id], [64], block_id

    remote = Pool()
    workers = []
    for rank in (0, 1):
        worker = type("Worker", (native.KVCacheStoreSendingThread, native.KVTransferThread), {})()
        worker.__dict__.update(
            token_database=native.ChunkedTokenDatabase(
                [native.KeyMetadata("fixture", rank if group else 0, 0, 0) for group in range(len(sizes))],
                sizes,
                None,
                hash_size,
            ),
            block_size=sizes,
            pcp_rank=0,
            pcp_size=1,
            tp_rank=rank,
            put_step=2,
            dcp_size=1,
            group_uses_align_state=[False, True, True, True],
            enable_kv_event=connector_events,
            kv_role="kv_both",
            m_store=remote,
            kv_event_lock=threading.Lock(),
            kv_events=[],
            _prepare_value=prepare,
        )
        workers.append(worker)

    ends = []
    while (offset := request.num_computed_tokens) < length:
        count = engine._mamba_block_aligned_split(request, min(4096, length - offset))
        count = engine._reserve_prefill_lookahead(request, offset, count)
        assert count > 0
        end = offset + count
        ends.append(end)
        output = NS(num_scheduled_tokens={"r": count})
        delta = [list(range(native.cdiv(offset, sizes[0]) + 1, native.cdiv(end, sizes[0]) + 1))]
        for manager in managers:
            blocks = manager.allocate_new_blocks("r", end, end)
            delta.append([b.block_id for b in blocks])
            terminal = manager.req_to_blocks["r"][native.cdiv(end, manager.block_size) - 1]
            assert terminal.block_id > 0
            physical_depths[terminal.block_id] = end
        if offset == 0:
            request.block_ids = tuple(delta)
            meta = scheduler._process_new_request(request, output, False)
        elif any(delta):
            meta = scheduler._process_running_cached_request(tuple(delta), "r", 0, None, output, False)
        else:
            meta = None  # 0.30 build_connector_meta skips empty allocation deltas.
        if meta is not None:
            meta.skip_null_blocks_by_group = workers[0].group_uses_align_state
            for worker in workers:
                worker._handle_stored_request(meta)
        request.num_computed_tokens = end

    complete = set()
    expected = set()
    for group, size in enumerate(sizes):
        for depth in range(size, length, size):
            raw_hash = hashes[depth // hash_size - 1]
            keys = {w.token_database._get_key_prefix(group) + raw_hash.hex() for w in workers}
            if not group or depth in ends:
                expected.update(keys)
            if keys <= remote.keys:
                complete.add((group, raw_hash))
    assert remote.keys == expected
    assert sum(len(w.kv_events) for w in workers) == (len(expected) if connector_events else 0)
    coordinator = native.AscendStoreCoordinator()
    coordinator.kv_cache_groups = sizes
    coordinator.lcm_block_size = 640
    coordinator.attention_groups = [
        (native.FullAttentionSpec(block_size=320), [0], native.FullAttentionManager),
        (managers[0].kv_cache_spec, [1, 2, 3], native.MambaManager),
    ]
    # Cold HBM: feed the actual, all-shards-present external keys to the
    # same group reconciliation used by AscendStore's bulk worker lookup.
    _, external = coordinator.find_longest_cache_hit(
        hashes, length, native.ExternalCachedBlockPool(hash_size, complete), apply_eagle=False
    )
    return ends, remote, external


def test_original_5761_stores_full_attention_but_replays_only_3840(native):
    ends, remote, external = replay(native, 5761, patched=False, connector_events=True)
    assert ends == [3840, 5761]
    assert len(remote.keys) == 18 + 3 * 2
    assert external == 3840


@pytest.mark.parametrize("length,expected_external", [(5761, 5760), (32769, 32640)])
def test_multichunk_checkpoint_replay_matches_both_event_modes(native, length, expected_external):
    ends, plain, external = replay(native, length, patched=True, connector_events=False)
    observed, with_events, event_external = replay(native, length, patched=True, connector_events=True)
    assert ends == observed
    assert ends[-2:] == [expected_external, length]
    assert external == event_external == expected_external
    assert plain.keys == with_events.keys
    assert plain.queries == with_events.queries
