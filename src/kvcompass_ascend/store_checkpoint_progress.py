"""Preserve completed prefill pages when vLLM reports no newly allocated blocks."""

from copy import copy
from functools import wraps

from .store_checkpoint import is_plain_text_prefill


def install_store_checkpoint_progress(pool):
    """Uncompress an empty allocation delta for AscendStore's bulk metadata builder."""
    if pool.layerwise_offload or pool.tp_mismatch or pool.save_decode_cache or pool.kv_role != "kv_both":
        return False
    original = pool.build_connector_meta
    if getattr(original, "_kvcompass_store_checkpoint_progress", False):
        return True
    granularity = pool.cache_transfer_granularity
    # KVCacheBlocks.get_block_ids(allow_none=True) collapses this exact tuple
    # to None. The bulk connector uses its truthiness to skip the entire row.
    empty_by_group = tuple([] for _ in pool.grouped_block_size)

    @wraps(original)
    def build(output):
        cached = output.scheduled_cached_reqs
        deltas = None
        for i, rid in enumerate(cached.req_ids):
            if (
                cached.new_block_ids[i] is not None
                or cached.num_output_tokens[i]
                or rid in cached.resumed_req_ids
                or rid in pool._preempted_req_ids
                or rid in pool._loading_req_ids
                or rid in output.preempted_req_ids
                or rid in output.finished_req_ids
                or output.scheduled_spec_decode_tokens.get(rid)
            ):
                continue
            start = cached.num_computed_tokens[i]
            end = start + output.num_scheduled_tokens[rid]
            if start <= 0 or end <= start or end % granularity:
                continue
            entry = pool._unfinished_requests.get(rid)
            tracker = pool._request_trackers.get(rid)
            if entry is None or tracker is None or tracker.num_saved_tokens >= end:
                continue
            request = entry[0]
            if start != request.num_computed_tokens or not is_plain_text_prefill(request, end):
                continue
            if tracker.token_ids is not None and len(tracker.token_ids) != start:
                # An earlier, entirely in-page step also had no allocation and
                # no connector row. Restore the real prefix for optional KV
                # event payloads before the native tracker appends this step.
                tracker.token_ids = list(request.all_token_ids[:start])
            if deltas is None:
                deltas = list(cached.new_block_ids)
            deltas[i] = empty_by_group

        if deltas is not None:
            # The worker still receives the original compressed allocation. Only
            # the connector sees grouped progress and runs its own tracker
            # update, stale-slot masking, save-window calculation and retention.
            cached = copy(cached)
            cached.new_block_ids = deltas
            output = copy(output)
            output.scheduled_cached_reqs = cached
        return original(output)

    build._kvcompass_store_checkpoint_progress = True
    pool.build_connector_meta = build
    return True
