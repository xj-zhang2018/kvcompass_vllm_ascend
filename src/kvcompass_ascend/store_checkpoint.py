"""Materialize an aligned recurrent state for an AscendStore hybrid prefix replay."""

from bisect import bisect_right
from functools import lru_cache, wraps


def is_plain_text_prefill(request, end):
    """Limit bulk checkpoint materialization to ordinary prompt tokens."""
    return (
        request.num_tokens == request.num_prompt_tokens
        and end <= request.num_prompt_tokens
        and not request.has_encoder_inputs
        and not getattr(request, "mm_features", None)
        and getattr(request, "prompt_embeds", None) is None
        and getattr(request, "lora_request", None) is None
        and getattr(request, "cache_salt", None) is None
        and getattr(request, "pooling_params", None) is None
        and not getattr(request, "resumable", False)
        and not getattr(request, "num_output_placeholders", 0)
    )


def install_store_checkpoint_split(scheduler, transfer_granularity):
    """Cap a native text-prefill step at the last safely reusable store boundary.

    AscendStore's non-layerwise path saves Mamba pages by their logical block
    IDs. It cannot use the kernel's optional in-chunk partial-tail HBM snapshot.
    A real forward ending at the common page boundary places the state in the
    normal running block, which the connector can pin and save.
    """
    if not scheduler.need_mamba_block_aligned_split:
        return False
    if type(transfer_granularity) is not int or transfer_granularity <= 0:
        raise ValueError("store checkpoint split requires a positive native transfer granularity")
    original = scheduler._mamba_block_aligned_split
    if getattr(original, "_kvcompass_store_checkpoint", False):
        return True
    reserve = max(1, scheduler.num_prefill_lookahead)
    pool = scheduler.connector.connector_scheduler

    @lru_cache(maxsize=16)
    def retained_depths(prompt, last):
        # Ask the same coordinator as the bulk sender once per prompt length.
        # Rebuilding whole-prefix masks on every budget cut would be quadratic.
        masks = pool.cache_coordinator.store_mask(last, prompt)
        return tuple(
            depth
            for depth in range(transfer_granularity, last + 1, transfer_granularity)
            if all(
                masks[group][depth // pool.grouped_block_size[group] - 1]
                for group in pool.num_speculative_blocks_by_group
            )
        )

    @wraps(original)
    def split(request, num_new_tokens, num_new_local_computed_tokens=0, num_external_computed_tokens=0):
        count = original(request, num_new_tokens, num_new_local_computed_tokens, num_external_computed_tokens)
        start = request.num_computed_tokens + num_new_local_computed_tokens + num_external_computed_tokens
        prompt = request.num_prompt_tokens
        # Retain the native decision for replay of generated tokens, encoder
        # inputs and decode/draft windows.
        if not is_plain_text_prefill(request, start + num_new_tokens):
            return count
        end = start + count
        last = (prompt - reserve) // transfer_granularity * transfer_granularity
        if start < last < end:
            boundary = last
        elif (
            start > 0
            and end < last
            and count == num_new_tokens
            and end % transfer_granularity
            and not start < request.shared_prefix_boundary <= end
        ):
            # Ascend kv_both returns the full remaining budget on computed
            # prefixes. An interior, unaligned chunk otherwise finishes with
            # only private running state, even when several full pages fit.
            boundary = end // transfer_granularity * transfer_granularity
        else:
            return count
        if boundary <= start:
            return count
        nominal = (prompt - 1) // transfer_granularity * transfer_granularity
        if boundary < nominal and pool.retention_interval is not None and pool.cache_coordinator is not None:
            if pool.retention_interval == 0:
                # Reachable-only bulk saves retain only the nominal replay checkpoint.
                return count
            retained = retained_depths(prompt, last)
            pos = bisect_right(retained, boundary)
            if not pos or retained[pos - 1] <= start:
                return count
            boundary = retained[pos - 1]
        return boundary - start

    split._kvcompass_store_checkpoint = True
    scheduler._mamba_block_aligned_split = split
    return True
