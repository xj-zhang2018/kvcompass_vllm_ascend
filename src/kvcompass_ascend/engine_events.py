"""Engine-local observation adapter for sparse Mamba cache events.

No cache allocation, hash-map mutation, copy, or scheduling method is changed.
The adapter wraps event-producing BlockPool calls on one pool instance.
"""

import logging
from functools import wraps

LOG = logging.getLogger("vllm.kvcompass_ascend.engine_events")


def enable_local_pool_events(scheduler, pools, *, standalone=False):
    """Observe EngineCore HBM events without enabling the global publisher or connector events."""
    config = scheduler.kv_events_config
    connector = getattr(scheduler, "connector", None)
    connector_scheduler = getattr(connector, "connector_scheduler", None)
    if standalone and (connector is not None or scheduler.vllm_config.kv_transfer_config is not None):
        raise ValueError("local HBM requires no KV connector")
    if (
        config is None
        or config.enable_kv_cache_events is not False
        or config.publisher != "null"
        or scheduler.enable_kv_cache_events is not False
        or (not standalone and getattr(connector_scheduler, "enable_kv_events", None) is not False)
    ):
        raise ValueError("local pool events require disabled AscendStore events and the null publisher")
    # AscendStore workers use the shared launch config. Only these EngineCore-local
    # flags feed the manager's prefix reuse reports and BlockPool admission/removal queues.
    scheduler.kv_cache_manager.enable_kv_cache_events = True
    for pool in pools:
        pool.enable_kv_cache_events = True


def split_stored_event(event, block_ends, chain_hashes, tokens, hash_unit, checkpoint):
    """Turn filtered hashes into truthful ranges using engine-known positions.

    Checkpoints use the same hash-unit descriptor as cache_partial_block, so a
    later full-block admission cannot conflict with an earlier partial admission.
    Full-attention groups preserve contiguous ranges and their parent chains.
    """
    from msgspec.structs import replace

    hashes = event.block_hashes or []
    if not hashes:
        return []
    positions = [block_ends[h] for h in hashes]
    if positions != sorted(set(positions)):
        raise ValueError("stored hashes are not an ordered subsequence of the request")
    if event.extra_keys is not None and len(event.extra_keys) != len(hashes):
        raise ValueError("extra_keys do not correspond to stored hashes")
    if not checkpoint and len(event.token_ids) == len(hashes) * event.block_size:
        return [event]
    runs = []
    first = 0
    for index in range(1, len(hashes) + 1):
        if (
            index < len(hashes)
            and not checkpoint
            and positions[index] - positions[index - 1] == event.block_size
        ):
            continue
        unit = hash_unit if checkpoint else event.block_size
        start, end = positions[first] - unit, positions[index - 1]
        parent = chain_hashes[start // hash_unit - 1] if start else None
        runs.append(
            replace(
                event,
                block_hashes=hashes[first:index],
                parent_block_hash=parent,
                token_ids=tokens[start:end],
                block_size=unit,
                extra_keys=event.extra_keys[first:index] if event.extra_keys is not None else None,
            )
        )
        first = index
    return runs


def install_pool_event_adapter(pool, checkpoint_groups, *, full_groups=(), api=None):
    """Install once after scheduler construction, before any requests execute.

    ``api`` is injectable only for protocol regression tests without torch/NPU.
    """
    if getattr(pool, "_kvcompass_event_adapter_installed", False):
        return
    if api is None:
        from vllm.v1.core import block_pool as api

    original = pool.cache_full_blocks
    original_reuse = getattr(pool, "emit_cached_block_events", None)
    original_partial = getattr(pool, "cache_partial_block", None)
    checkpoint_groups = set(checkpoint_groups)
    full_groups = set(full_groups)
    pool._kvcompass_event_adapter_errors = 0

    def failure():
        # A telemetry mismatch must not change serving/cache state. Invalidate
        # the discovery view and log evidence; the next valid events relearn it.
        pool._kvcompass_event_adapter_errors += 1
        pool.kv_event_queue.append(api.AllBlocksCleared())
        LOG.exception("KVCOMPASS_EVENT_ADAPTER_ERROR: discarded ambiguous observation")

    def normalize(events, request, first, last, size, group):
        if size == pool.hash_block_size:
            block_hashes = request.block_hashes
        elif hasattr(api, "resolve_block_hashes"):
            block_hashes = api.resolve_block_hashes(request.block_hashes, pool.hash_block_size, size)
        else:
            # This is the same conversion used by v0.23 BlockPool.cache_full_blocks.
            block_hashes = api.BlockHashListWithBlockSize(request.block_hashes, pool.hash_block_size, size)
        block_ends = {
            api.maybe_convert_block_hash(block_hashes[index]): (index + 1) * size
            for index in range(first, last)
        }

        # A lazy sequence avoids converting the whole prompt for every chunk.
        class ChainHashes:
            def __getitem__(self, index):
                return api.maybe_convert_block_hash(request.block_hashes[index])

        result = []
        for event in events:
            if isinstance(event, api.BlockStored) and event.group_idx == group:
                result.extend(
                    split_stored_event(
                        event,
                        block_ends,
                        ChainHashes(),
                        request.all_token_ids,
                        pool.hash_block_size,
                        group in checkpoint_groups,
                    )
                )
            else:
                result.append(event)
        return result

    @wraps(original)
    def cache_full_blocks(
        request, blocks, num_cached_blocks, num_full_blocks, block_size, kv_cache_group_id, block_mask=None
    ):
        before = len(pool.kv_event_queue)
        original(
            request,
            blocks,
            num_cached_blocks,
            num_full_blocks,
            block_size,
            kv_cache_group_id,
            block_mask=block_mask,
        )
        if not pool.enable_kv_cache_events or len(pool.kv_event_queue) == before:
            return
        events = pool.kv_event_queue[before:]
        if kv_cache_group_id not in checkpoint_groups and all(
            not isinstance(event, api.BlockStored)
            or len(event.token_ids) == len(event.block_hashes or []) * event.block_size
            for event in events
        ):
            return
        del pool.kv_event_queue[before:]
        try:
            pool.kv_event_queue.extend(
                normalize(events, request, num_cached_blocks, num_full_blocks, block_size, kv_cache_group_id)
            )
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            failure()

    @wraps(original_reuse)
    def emit_cached_block_events(request, num_cached_blocks, block_size, kv_cache_group_id):
        if kv_cache_group_id not in checkpoint_groups:
            if kv_cache_group_id in full_groups and num_cached_blocks and block_size > pool.hash_block_size:
                # 0.30 rounds a partial local hit up to a physical page when reporting reuse.
                # Only the last page can be partial. Its fine-grained key was published on admission.
                last = num_cached_blocks * block_size // pool.hash_block_size - 1
                if last >= len(request.block_hashes) or not pool.get_cached_block(
                    request.block_hashes[last], [kv_cache_group_id]
                ):
                    num_cached_blocks -= 1
            return original_reuse(request, num_cached_blocks, block_size, kv_cache_group_id)
        if not pool.enable_kv_cache_events or not num_cached_blocks:
            return
        # Upstream reports a logical range for reuse, including null Mamba
        # blocks. Advertise only hashes still present in the real group map.
        try:
            end = min(num_cached_blocks * block_size, len(request.all_token_ids))
            events = []
            for index in range(min(end // pool.hash_block_size, len(request.block_hashes))):
                raw_hash = request.block_hashes[index]
                if not pool.get_cached_block(raw_hash, [kv_cache_group_id]):
                    continue
                start, stop = index * pool.hash_block_size, (index + 1) * pool.hash_block_size
                extra_keys, _ = api.generate_block_hash_extra_keys(request, start, stop, -1 if start else 0)
                events.append(
                    pool._build_block_stored_event(
                        request,
                        block_hashes=[api.maybe_convert_block_hash(raw_hash)],
                        parent_block_hash=(
                            api.maybe_convert_block_hash(request.block_hashes[index - 1]) if index else None
                        ),
                        start_token_idx=start,
                        end_token_idx=stop,
                        block_size=pool.hash_block_size,
                        kv_cache_group_id=kv_cache_group_id,
                        extra_keys_list=[extra_keys],
                    )
                )
            pool.kv_event_queue.extend(events)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            failure()

    pool.cache_full_blocks = cache_full_blocks
    if original_reuse is not None:
        pool.emit_cached_block_events = emit_cached_block_events
    if original_partial is not None and full_groups:

        @wraps(original_partial)
        def cache_partial_block(request, block, num_tokens, kv_cache_group_id, block_size, *args, **kwargs):
            before = len(pool.kv_event_queue)
            result = original_partial(
                request, block, num_tokens, kv_cache_group_id, block_size, *args, **kwargs
            )
            if kv_cache_group_id not in full_groups or len(pool.kv_event_queue) == before:
                return result
            # A Full Attention partial entry covers the tail from the previous physical page.
            # Its hash-unit predecessor inside the page need not itself have a cache entry.
            try:
                from msgspec.structs import replace

                start = (num_tokens - 1) // block_size * block_size
                parent = (
                    api.maybe_convert_block_hash(request.block_hashes[start // pool.hash_block_size - 1])
                    if start
                    else None
                )
                for index in range(before, len(pool.kv_event_queue)):
                    event = pool.kv_event_queue[index]
                    if isinstance(event, api.BlockStored):
                        extras, _ = api.generate_block_hash_extra_keys(
                            request, start, num_tokens, -1 if start else 0
                        )
                        pool.kv_event_queue[index] = replace(
                            event,
                            parent_block_hash=parent,
                            token_ids=request.all_token_ids[start:num_tokens],
                            block_size=num_tokens - start,
                            extra_keys=[extras],
                        )
            except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                del pool.kv_event_queue[before:]
                failure()
            return result

        pool.cache_partial_block = cache_partial_block
    pool._kvcompass_event_adapter_installed = True
    LOG.info("KVCOMPASS_EVENT_ADAPTER installed checkpoint_groups=%s", sorted(checkpoint_groups))
