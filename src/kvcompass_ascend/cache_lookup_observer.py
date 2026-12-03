"""Optional engine lookup tracing; calls the real method once and returns its exact result."""

import os
import time
from collections import OrderedDict
from functools import wraps


def _group_observers(coordinator, capture):
    """Wrap the finders already called by the hybrid coordinator; issue no independent queries."""
    groups = getattr(coordinator, "attention_groups", None)
    if not groups or any(not hasattr(group, "_replace") and len(group) != 3 for group in groups):
        raise ValueError("group tracing requires the supported hybrid SpecGroup interface")

    def observed_class(original_class):
        original = original_class.find_longest_cache_hit

        @classmethod
        def find(cls, *args, **kwargs):
            result = original(*args, **kwargs)
            if capture[0] is not None:
                try:
                    capture[0].append(
                        {
                            "group_ids": list(kwargs["kv_cache_group_ids"]),
                            "manager_class": original_class.__name__,
                            "max_length": kwargs["max_length"],
                            "hit_tokens": hit_tokens(result, kwargs),
                        }
                    )
                except (KeyError, TypeError, IndexError):
                    # The original result remains authoritative even for an unsupported diagnostic shape.
                    capture[0].append({"error": "unsupported_group_lookup_shape"})
            return result

        return type(
            "KVCompassObserved" + original_class.__name__,
            (original_class,),
            {
                "find_longest_cache_hit": find,
            },
        )

    replacement = []
    for group in groups:
        if hasattr(group, "_replace"):
            replacement.append(group._replace(manager_cls=observed_class(group.manager_cls)))
        else:
            spec, group_ids, manager_cls = group
            replacement.append((spec, group_ids, observed_class(manager_cls)))
    coordinator.attention_groups = replacement


def hit_tokens(result, kwargs):
    if len(result) == 2 and type(result[1]) is int:
        return result[1]
    spec = kwargs["kv_cache_spec"]
    context_parallel = kwargs.get("dcp_world_size", 1) * kwargs.get("pcp_world_size", 1)
    return len(result[0]) * spec.block_size * context_parallel


def install_cache_lookup_observer(
    manager, rank, emit, *, capacity=4096, group_trace=False, engine_epoch=None
):
    if getattr(manager, "_kvcompass_lookup_observer", False):
        return
    original = manager.get_computed_blocks
    seen = OrderedDict()
    capture = [None]
    if group_trace:
        _group_observers(manager.coordinator, capture)

    @wraps(original)
    def lookup(request):
        start = time.monotonic_ns()
        groups = [] if group_trace else None
        previous_capture, capture[0] = capture[0], groups
        manager._kvcompass_lookup_observer_calls += 1
        try:
            result = original(request)
        finally:
            capture[0] = previous_capture
        end = time.monotonic_ns()
        try:
            # Do not issue a second per-group lookup: even a diagnostic must preserve lookup semantics.
            cached = result[1]
            boundary = result[2] if len(result) == 3 else None
            identity = request.request_id
            signature = (cached, boundary, request.num_computed_tokens, repr(groups))
            previous = seen.pop(identity, None)
            seen[identity] = signature
            if len(seen) > capacity:
                seen.popitem(last=False)
            if previous != signature:
                emit(
                    dict(
                        request_id=identity,
                        rank=rank,
                        pid=os.getpid(),
                        engine_epoch=engine_epoch,
                        time=time.time(),
                        monotonic_ns=end,
                        start_monotonic_ns=start,
                        lookup_us=(end - start) / 1000,
                        prompt_tokens=request.num_prompt_tokens,
                        num_computed_tokens=request.num_computed_tokens,
                        cached_tokens=cached,
                        shared_prefix_boundary=boundary,
                        group_lookups=groups,
                    )
                )
        except Exception:
            # Observation failure cannot alter inference or cause a second call.
            manager._kvcompass_lookup_observer_errors += 1
        return result

    manager._kvcompass_lookup_observer_errors = 0
    manager._kvcompass_lookup_observer_calls = 0
    manager.get_computed_blocks = lookup
    manager._kvcompass_lookup_observer = True
