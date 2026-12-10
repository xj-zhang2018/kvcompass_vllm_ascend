"""Replay the AscendStore 0.30 bulk save methods without NPU hardware.

Set VLLM_ASCEND_SOURCE to a v0.30.0 source checkout, or place the published
source directory next to this checkout. CPU-only dependencies are the repo's
pytest/msgspec stack. Device buffers, model execution and the remote pool are
stand-ins. Both arms use the MemCache backend's real requires-exists policy.
"""

from __future__ import annotations

import ast
import hashlib
import logging
import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import compress
from pathlib import Path
from types import SimpleNamespace as NS
from typing import cast

import pytest
from test_wire import upstream_classes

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
    load_definitions(
        ROOT / "evidence/upstream_vllm_v0_30_0/vllm/v1/core/kv_cache_utils.py",
        ["maybe_convert_block_hash"],
        scope,
    )
    load_definitions(
        store / "metadata.py",
        "KeyMetadata ReqMeta RequestTracker ChunkedTokenDatabase get_block_hashes _LazyGroupedBlockHashList "
        "normalize_block_ids_by_group block_hash_to_str get_group_block_size".split(),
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


def replay(native, length, connector_events):
    sizes = [320, 640, 640, 640]
    hash_size = 64
    hashes = [hashlib.sha256(str(i).encode()).digest() for i in range(length // hash_size)]
    tokens = list(range(length))
    request = NS(
        req_id="r",
        num_prompt_tokens=length,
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
        num_speculative_blocks_by_group={},
        kv_cache_group_families=["default"] * len(sizes),
        layerwise_offload=False,
        hash_block_size=hash_size,
        cache_transfer_granularity=640,
        save_decode_cache=False,
        swa_group_ids=set(),
    )
    worker = type("Worker", (native.KVCacheStoreSendingThread, native.KVTransferThread), {})()
    worker.__dict__.update(
        token_database=native.ChunkedTokenDatabase(
            [native.KeyMetadata("fixture", 0, 0, 0) for _ in sizes], sizes, None, hash_size
        ),
        block_size=sizes,
        pcp_rank=0,
        pcp_size=1,
        tp_rank=0,
        put_step=1,
        dcp_size=1,
        group_uses_align_state=[False, True, True, True],
        enable_kv_event=connector_events,
        kv_role="kv_both",
        m_store=Pool(),
        kv_event_lock=threading.Lock(),
        kv_events=[],
        _prepare_value=lambda *args, block_id, **kwargs: ([block_id], [64], block_id),
    )
    expected = set()
    for offset in range(0, length, 4096):
        end = min(length, offset + 4096)
        output = NS(num_scheduled_tokens={"r": end - offset})
        request.num_computed_tokens = offset
        aligned_end = end // 640 * 640
        delta = []
        for group, size in enumerate(sizes):
            # Model a dense Full group and three sparse state groups, each with
            # a known checkpoint at its chunk end. Actual NPU checkpoint locations
            # must be taken from that engine's live block table.
            start_block, end_block = native.cdiv(offset, size), native.cdiv(end, size)
            block_ids = []
            for index in range(start_block, end_block):
                stop = (index + 1) * size
                stored = group == 0 or stop == aligned_end
                block_ids.append(index + 1 if stored else 0)
            delta.append(block_ids)
            depths = range(size, aligned_end + 1, size) if group == 0 else [aligned_end]
            for depth in depths:
                expected.add(
                    worker.token_database._get_key_prefix(group) + hashes[depth // hash_size - 1].hex()
                )
        if offset == 0:
            request.block_ids = tuple(delta)
            meta = scheduler._process_new_request(request, output, False)
        else:
            meta = scheduler._process_running_cached_request(tuple(delta), "r", 0, None, output, False)
        if meta is not None:
            meta.skip_null_blocks_by_group = worker.group_uses_align_state
            worker._handle_stored_request(meta)
        assert worker.m_store.keys == expected
    assert len(worker.kv_events) == (len(expected) if connector_events else 0)
    return worker.m_store


@pytest.mark.parametrize("length", [5761, 32769])
def test_multichunk_bulk_save_matches_both_connector_event_modes(native, length):
    plain = replay(native, length, connector_events=False)
    with_events = replay(native, length, connector_events=True)
    assert plain.keys == with_events.keys
    assert plain.queries == with_events.queries
