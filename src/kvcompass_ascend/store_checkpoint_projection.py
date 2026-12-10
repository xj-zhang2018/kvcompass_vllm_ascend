"""Keep a private Mamba partial checkpoint out of a bulk AscendStore page key."""

from functools import wraps


def _invalid_save_slots(meta, manager, block_size, hash_size):
    group = manager.kv_cache_group_id
    ids = meta.block_ids_by_group[group]
    # The bulk sender retries every eligible key in the prefix, including keys
    # before save_start_token. Match ChunkedTokenDatabase's logical table offset.
    count = min(
        (meta.token_len_chunk + block_size - 1) // block_size,
        len(meta.block_hashes) // (block_size // hash_size),
    )
    offset = max(0, count - len(ids))
    owned = manager.req_to_blocks.get(meta.req_id, ())
    checkpoint = manager._checkpoints.get(meta.req_id)
    for col in range(offset, count):
        index = col - offset
        block_id = ids[index]
        if block_id <= 0:
            continue
        if col >= len(owned) or owned[col].block_id != block_id:
            # A previously retired/replaced source in the connector tracker
            # cannot certify this request's page (or be pinned on its behalf).
            yield index
            continue
        depth = owned[col].block_hash_num_tokens
        if checkpoint is not None and checkpoint[1] == col:
            # The allocation plan names the state that forward will write here,
            # even if sparse retention leaves the source block unhashed.
            depth = checkpoint[0]
        nominal = (col + 1) * block_size
        if depth is None:
            # Sparse retention can drop a prior partial state's hash before
            # this whole-prefix scan. Only the current aligned forward end
            # proves the depth of an otherwise unmarked running state.
            depth = meta.target_token_len
        if depth != nominal:
            yield index


def _without_slots(row, invalid):
    row = row.copy()
    for index in invalid:
        row[index] = 0
    return row


def install_store_checkpoint_projection(scheduler):
    """Filter only the outgoing save metadata, before native pin and eventual ACK."""
    pool = scheduler.connector.connector_scheduler
    if pool.use_layerwise:
        return False
    managers = [
        m
        for m in scheduler.kv_cache_manager.coordinator.single_type_managers
        if getattr(m, "has_prefill_checkpoint_blocks", False)
        and m.kv_cache_group_id in pool.num_speculative_blocks_by_group
    ]
    if not managers:
        return False
    retain = pool.retain_blocks_for_save
    if getattr(retain, "_kvcompass_checkpoint_projection", False):
        return True

    @wraps(retain)
    def retain_blocks_for_save(req_meta):
        if req_meta.can_save and req_meta.load_spec is None:
            groups = req_meta.block_ids_by_group
            arrays = req_meta.block_ids_by_group_np
            for manager in managers:
                group = manager.kv_cache_group_id
                invalid = list(
                    _invalid_save_slots(
                        req_meta, manager, pool.grouped_block_size[group], pool.hash_block_size
                    )
                )
                if not invalid:
                    continue
                # The source lists alias RequestTracker; ReqMeta also carries
                # group-indexed NumPy snapshots and a flat group-zero snapshot.
                if groups is req_meta.block_ids_by_group:
                    groups = groups.copy()
                    if arrays is not None:
                        arrays = arrays.copy()
                groups[group] = _without_slots(groups[group], invalid)
                if arrays is not None:
                    arrays[group] = _without_slots(arrays[group], invalid)
                if group == 0 and req_meta.block_ids_np is not None:
                    req_meta.block_ids_np = _without_slots(req_meta.block_ids_np, invalid)
            req_meta.block_ids_by_group = groups
            req_meta.block_ids_by_group_np = arrays
        return retain(req_meta)

    retain_blocks_for_save._kvcompass_checkpoint_projection = True
    pool.retain_blocks_for_save = retain_blocks_for_save
    return True
