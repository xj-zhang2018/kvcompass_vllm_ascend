"""Host-side phase and asynchronous receive observations for AscendStore 0.30."""

import time
from dataclasses import dataclass


@dataclass
class _Receive:
    tokens: int
    preemptions: int
    started: float
    elapsed_ms: float | None = None


class StoreProgress:
    """Only the scheduler thread owns this state. Published samples contain values, never requests."""

    def __init__(self, *, native_hbm=False):
        self.native_hbm = native_hbm
        self.receives = {}
        self.decoding = set()
        self.previous_step = set()
        self.previous_time = None
        self.step_ms = None
        self.decode_step = None
        self.allocation_pending = False

    def unchanged_decode(self, output):
        scheduled = getattr(output, "num_scheduled_tokens", None)
        return (
            bool(scheduled)
            and not self.allocation_pending
            and self.decoding.issuperset(scheduled)
            and not getattr(output, "scheduled_new_reqs", None)
            and not getattr(output, "preempted_req_ids", None)
            and not getattr(output, "finished_req_ids", None)
            and not getattr(getattr(output, "scheduled_cached_reqs", None), "resumed_req_ids", None)
        )

    def allocated(self, request, tokens):
        # Successful native allocation gives the external suffix only. num_computed_tokens
        # also includes local hits, and prefill_stats can be absent or from a prior admission.
        rid = getattr(request, "request_id", None)
        if isinstance(rid, str) and type(tokens) is int and tokens > 0:
            self.allocation_pending = True
            self.receives[rid] = _Receive(tokens, getattr(request, "num_preemptions", 0), time.monotonic())

    def _observe_step(self, scheduled, now):
        # Before update_from_output, completed host progress still excludes this step.
        # Require two consecutive pure decode completions with a continuing sequence.
        # Empty connector polls, mixed batches and idle gaps must not inflate the estimate.
        current = set(scheduled) if scheduled and self.decoding.issuperset(scheduled) else set()
        if self.previous_time is not None and not self.previous_step.isdisjoint(current):
            duration = (now - self.previous_time) * 1000
            self.step_ms = duration if self.step_ms is None else 0.8 * self.step_ms + 0.2 * duration
            # A poll can see a mixed batch, a later schedule, or fewer requests
            # after retirement. Preserve the last pure completion by replacement,
            # with that step's own denominator and clock, independent of step_ms.
            self.decode_step = dict(
                completed_monotonic=now,
                elapsed_ms=duration,
                participants=len(current),
                scheduled_tokens=sum(scheduled.values()),
            )
        else:
            self.step_ms = None
        self.previous_step = current
        self.previous_time = now

    def sample(self, scheduler, *, completed_step=None):
        now = time.monotonic()
        if completed_step is not None:
            self._observe_step(completed_step, now)
        rows, preempted, decoding = [], [], set()
        remaining_total = decode_context = loading_count = loading_tokens = 0
        # Connector-free schedulers have no pending receives or connector bookkeeping.
        received = () if self.native_hbm else scheduler.finished_recving_kv_req_ids
        failed = getattr(scheduler, "failed_recving_kv_req_ids", ())
        requests = scheduler.requests
        for rid in self.receives.keys() - requests.keys():
            del self.receives[rid]
        for rid, request in requests.items():
            status = request.status.name
            if status.startswith("FINISHED"):
                # An aborted or completed request may remain until its connector releases blocks.
                self.receives.pop(rid, None)
                continue
            prompt = request.num_prompt_tokens
            scheduled = request.num_computed_tokens
            inflight = request.num_in_flight_tokens
            if any(type(n) is not int or n < 0 for n in (prompt, scheduled, inflight)):
                raise ValueError("invalid store request progress")
            preemptions = getattr(request, "num_preemptions", 0)
            if preemptions:
                preempted.append(rid)
            receive = self.receives.get(rid)
            if receive and (receive.preemptions != preemptions or rid in failed):
                self.receives.pop(rid)
                receive = None
            remote = status == "WAITING_FOR_REMOTE_KVS"
            if receive and receive.elapsed_ms is None:
                if not remote:
                    # No successful receive confirmation was observed for this allocation.
                    self.receives.pop(rid)
                    receive = None
                elif rid in received:
                    receive.elapsed_ms = (now - receive.started) * 1000
            external = receive.tokens if receive else 0
            # Async scheduling counts tokens before the model executes. Stale work from
            # preemption drains separately and is not part of the new scheduled prefix.
            stale = getattr(request, "num_stale_output_tokens", 0)
            if type(stale) is not int or not 0 <= stale <= inflight:
                raise ValueError("invalid stale store request work")
            context = max(0, scheduled - (inflight - stale))
            # After preemption, generated positions also have to be replayed.
            # The final token still needs a normal decode forward.
            target = max(prompt, getattr(request, "num_tokens", prompt) - 1) if preemptions else prompt
            remaining = max(0, target - context)
            if remote and rid not in received and rid not in failed:
                # During a receive the scheduler reserves the whole expected hit. Price
                # the suffix as in-flight I/O and count only its remaining compute here.
                phase = "loading"
                loading_count += 1
                loading_tokens += external
            elif status == "RUNNING" and not remaining and not stale:
                phase = "decode"
                decoding.add(rid)
                decode_context += context
            elif status == "RUNNING" or context:
                phase = "prefill"
            else:
                phase = "waiting"
            remaining_total += remaining
            rows.append(
                dict(
                    request_id=rid,
                    phase=phase,
                    prompt_tokens=prompt,
                    preemptions=preemptions,
                    prefill_target=target,
                    remaining_prefill_tokens=remaining,
                    context_tokens=context,
                    scheduled_tokens=scheduled,
                    external_tokens=external,
                    load_elapsed_ms=receive.elapsed_ms if receive else None,
                )
            )
        self.decoding = decoding
        self.allocation_pending = False
        if not decoding:
            self.previous_step.clear()
            self.step_ms = None
            self.decode_step = None
        return dict(
            schema="store-progress-v1",
            available=True,
            observed_monotonic=now,
            requests=rows,
            preempted_request_ids=preempted,
            decode_count=len(decoding),
            decode_context_tokens=decode_context,
            remaining_prefill_tokens=remaining_total,
            loading_count=loading_count,
            loading_tokens=loading_tokens,
            step_ms=self.step_ms,
            decode_step=self.decode_step,
        )
