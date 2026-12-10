"""Exercise private projection through the native 0.30 bulk pin, sender and ACK."""

import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from test_store_native_multichunk import ROOT, Pool, load_definitions
from test_store_native_multichunk import native as native  # pytest fixture

from kvcompass_ascend.store_checkpoint_projection import install_store_checkpoint_projection


@pytest.fixture
def runtime(native):
    root = Path(os.environ.get("VLLM_ASCEND_SOURCE", ROOT.parent / "vllm-ascend-releases-v0.30.0"))
    src = root / "vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py"
    scope = dict(vars(native), AscendStoreKVConnectorWorkerMetadata=NS)
    load_definitions(
        src, {"KVPoolScheduler": "retain_blocks_for_save get_sending_event_id update_connector_output"}, scope
    )
    pool = scope["KVPoolScheduler"]()
    touched, freed = [], []
    blocks = [NS(block_id=i, block_hash_num_tokens=None) for i in range(20)]
    blocks[1].block_hash_num_tokens = 640
    pool.__dict__.update(
        use_layerwise=False,
        swa_group_ids=set(),
        num_speculative_blocks_by_group={0: 1},
        grouped_block_size=[640, 320],
        hash_block_size=64,
        sending_blocks={},
        sending_events={},
        sending_event_id=0,
        _expected_worker_count=2,
        update_finished_recving=lambda _: None,
        _block_pool=NS(blocks=blocks, touch=touched.extend, free_blocks=freed.extend),
    )
    manager = NS(
        kv_cache_group_id=0,
        has_prefill_checkpoint_blocks=True,
        _checkpoints={"r": (1792, 1)},
        req_to_blocks={"r": blocks[1:5]},
    )
    scheduler = NS(
        connector=NS(connector_scheduler=pool),
        kv_cache_manager=NS(coordinator=NS(single_type_managers=[manager, NS()])),
    )
    return scheduler, manager, touched, freed


def request(native):
    tables = [[1, 2, 3, 4], [10, 11, 12, 13, 14, 15]]
    return native.ReqMeta(
        req_id="r",
        block_ids_by_group=tables,
        block_ids_by_group_np=[v.copy() for v in tables],
        block_ids_np=tables[0].copy(),
        block_hashes=[i.to_bytes(32, "big") for i in range(30)],
        save_start_token=1280,
        save_end_token=1920,
        num_prompt_tokens=1921,
        can_save=True,
        kv_cache_group_ids=[0, 1],
        skip_null_blocks_by_group=[True, False],
    )


def send(native, meta):
    sizes = [640, 320]
    worker = type("Worker", (native.KVCacheStoreSendingThread, native.KVTransferThread), {})()
    worker.__dict__.update(
        token_database=native.ChunkedTokenDatabase(
            [native.KeyMetadata("fixture", 0, 0, 0) for _ in sizes], sizes, None, 64
        ),
        block_size=sizes,
        pcp_rank=0,
        pcp_size=1,
        tp_rank=0,
        put_step=1,
        dcp_size=1,
        group_uses_align_state=[True, False],
        enable_kv_event=False,
        kv_role="kv_both",
        m_store=Pool(),
        _prepare_value=lambda *args, block_id, **kwargs: ([block_id], [64], block_id),
    )
    worker._handle_stored_request(meta)
    return worker.m_store.keys, worker.token_database._get_key_prefix(0)


@pytest.mark.parametrize("source", ["planned", "prior", "unhashed_prior", "retired", "matching"])
def test_partial_slot_cannot_be_pinned_or_published_under_another_depth(native, runtime, source):
    scheduler, manager, touched, freed = runtime
    pool = scheduler.connector.connector_scheduler
    if source != "planned":
        manager._checkpoints.clear()
    if source == "prior":
        manager.req_to_blocks["r"][1].block_hash_num_tokens = 1792
    if source == "retired":
        manager.req_to_blocks["r"][1] = pool._block_pool.blocks[0]
    if source == "matching":
        manager._checkpoints["r"] = (1280, 1)
    meta = request(native)
    tracker = meta.block_ids_by_group
    original_array, original_flat = meta.block_ids_by_group_np, meta.block_ids_np
    assert install_store_checkpoint_projection(scheduler)
    installed = pool.retain_blocks_for_save
    assert install_store_checkpoint_projection(scheduler) and pool.retain_blocks_for_save is installed
    pool.retain_blocks_for_save(meta)
    include = source == "matching"
    ids = [1, 2, 3] if include else [1, 3]
    assert [b.block_id for b in touched] == pool.sending_blocks[meta.event_id] == ids
    assert (
        meta.block_ids_by_group[0]
        == meta.block_ids_by_group_np[0]
        == meta.block_ids_np
        == [1, 2 if include else 0, 3, 4]
    )
    assert tracker[0] == original_array[0] == original_flat == [1, 2, 3, 4]
    keys, prefix = send(native, meta)
    assert (prefix + meta.block_hashes[19].hex() in keys) == include
    assert all(prefix + meta.block_hashes[i].hex() in keys for i in (9, 29))
    assert len(keys) == 6 + len(ids)
    ack = NS(finished_recving=None, kv_connector_worker_meta=NS(completed_events={meta.event_id: 1}))
    pool.update_connector_output(ack)
    assert not freed
    pool.update_connector_output(ack)
    assert touched == freed and not pool.sending_events and not pool.sending_blocks


def test_do_not_change_load_only_or_ineligible_managers(native, runtime):
    scheduler, manager, touched, _ = runtime
    pool = scheduler.connector.connector_scheduler
    manager.has_prefill_checkpoint_blocks = False
    assert not install_store_checkpoint_projection(scheduler)
    manager.has_prefill_checkpoint_blocks = True
    pool.use_layerwise = True
    assert not install_store_checkpoint_projection(scheduler)
    pool.use_layerwise = False
    assert install_store_checkpoint_projection(scheduler)
    meta = request(native)
    meta.can_save, meta.load_spec = False, NS(can_load=True)
    tables = meta.block_ids_by_group
    pool.retain_blocks_for_save(meta)
    assert meta.block_ids_by_group is tables and tables[0] == [1, 2, 3, 4] and not touched


def test_right_aligned_short_table_uses_sender_logical_columns(native, runtime):
    scheduler, _, touched, _ = runtime
    pool = scheduler.connector.connector_scheduler
    pool.num_speculative_blocks_by_group[0] = 0
    install_store_checkpoint_projection(scheduler)
    meta = request(native)
    # ChunkedTokenDatabase maps a short table to the last two logical pages.
    # Its index zero addresses the reserved checkpoint in logical column one.
    meta.block_ids_by_group[0] = [2, 3]
    meta.block_ids_by_group_np = meta.block_ids_np = None
    pool.retain_blocks_for_save(meta)
    assert meta.block_ids_by_group[0] == [0, 3]
    keys, prefix = send(native, meta)
    assert [b.block_id for b in touched] == [3]
    assert {k for k in keys if k.startswith(prefix)} == {prefix + meta.block_hashes[29].hex()}
