"""Host-side page estimates with the real dispatch, phase and progress objects."""

import time
from types import SimpleNamespace

import pytest
from test_store_load import progress, runtime

from kvcompass_ascend.store_capacity import capacity_plan
from kvcompass_ascend.store_progress import StoreProgress


@pytest.fixture
def api(cfg, tmp_path):
    api = runtime(cfg, tmp_path)
    cfg.engine_contract.update(
        pool_blocks=101,
        runtime_limits=dict(max_num_batched_tokens=16, max_num_seqs=8, max_model_len=256),
        geometry=dict(hash_block_size=8),
        groups=[
            dict(kind="full_attention", block_size=8, group_idx=0),
            dict(kind="mamba", block_size=8, group_idx=1, num_prefill_checkpoint_blocks=0),
        ],
    )
    return api


def plan(api, prompt=24, output=128, tiers=((0, 0, 0), (0, 0, 0)), usage=(0.5, 0.9)):
    return capacity_plan(
        api.policy, SimpleNamespace(tier_tokens=tiers), dict(kv_usage=usage), prompt, output, time.monotonic()
    )


def reserve(api, rid, prompt=24, output=128, local=0, external=0):
    decision = None
    if local or external:
        decision = api.policy.decide([1] * prompt)
        decision.tier_tokens[0] = (local, external, 0)
        decision.matches[0] = local + external
    api.phases.reserve(rid, 0, prompt, decision, output_tokens=output)


def row(rid, phase, completed, *, prompt=24, scheduled=None, external=0, replay=0):
    return dict(
        request_id=rid,
        prompt_tokens=prompt,
        phase=phase,
        context_tokens=completed,
        scheduled_tokens=completed if scheduled is None else scheduled,
        external_tokens=external,
        remaining_prefill_tokens=max(0, prompt - completed),
        preemptions=replay,
    )


def test_rank_specific_local_credit_external_pages_and_null_block(api):
    assert plan(api, tiers=((8, 8, 0), (0, 0, 16))) == dict(
        pending_blocks=[0, 0], growth_blocks=[0, 0], new_blocks=[3, 4], spare_blocks=[47, 6]
    )
    # A partial local tail is not a complete shared page.
    assert plan(api, tiers=((7, 0, 0), (0, 16, 0)))["new_blocks"] == [4, 4]
    assert plan(api, usage=(1, 0))["spare_blocks"] == [-4, 96]


def test_real_aligned_hybrid_layout_never_multiplies_mamba_by_length(api):
    c = api.cfg.engine_contract
    c["pool_blocks"] = 1258
    c["runtime_limits"].update(max_num_batched_tokens=4096, max_model_len=262144)
    c["groups"] = [
        dict(
            group_idx=i,
            kind="mamba" if i else "full_attention",
            block_size=640,
            num_prefill_checkpoint_blocks=0,
        )
        for i in range(4)
    ]
    for rank in api.discovery.ranks:
        rank.execution = dict(num_speculative_tokens=3)
    assert plan(api, 34560)["new_blocks"] == [58, 58]
    assert plan(api, 34561)["new_blocks"] == [58, 58]
    assert plan(api, 34560, output=1)["new_blocks"] == [57, 57]
    assert plan(api, 262144)["new_blocks"] == [413, 413]
    assert plan(api, 34560, tiers=((32640, 0, 0), (0, 34560, 0)))["new_blocks"] == [7, 58]


def test_internal_checkpoint_requires_both_layout_and_valid_geometry(api):
    group = api.cfg.engine_contract["groups"][1]
    group.update(num_prefill_checkpoint_blocks=1)
    assert plan(api, 17)["new_blocks"] == [4, 4]
    group.update(prefill_checkpoint_alignment=16)
    assert plan(api, 17)["new_blocks"] == [5, 5]
    assert plan(api, 17, tiers=((8, 0, 0), (0, 0, 0)))["new_blocks"] == [3, 5]
    api.cfg.engine_contract["eagle_full_group_ids"] = [0]
    assert plan(api, 17)["new_blocks"] == [4, 4]


def test_unreported_dispatch_to_waiting_to_remote_to_forward_to_decode(api):
    reserve(api, "req", prompt=40, local=8, external=24)
    # One predicted 24-token transfer crosses a 16-token compute batch.
    assert plan(api)["pending_blocks"] == [4, 0]
    progress(api, 0, row("req", "waiting", 0, prompt=40))
    assert plan(api)["pending_blocks"] == [4, 0]
    progress(api, 0, row("req", "loading", 32, prompt=40, external=24))
    # Destination is already included in reported usage. Charge only the
    # last page and one new align state, never the loaded prefix again.
    assert plan(api)["pending_blocks"] == [2, 0]
    progress(api, 0, row("req", "prefill", 32, prompt=40, scheduled=40, external=24))
    assert plan(api)["pending_blocks"] == [0, 0]
    api.phases.first_token("req")
    progress(api, 0, row("req", "decode", 40, prompt=40))
    assert plan(api)["growth_blocks"] == [2, 0]
    api.phases.release("req")
    assert plan(api)["growth_blocks"] == [0, 0]


@pytest.mark.parametrize("seen", [False, True])
def test_outstanding_admissions_bound_one_batch_even_with_delayed_snapshot(api, seen):
    for i in range(20):
        reserve(api, str(i), prompt=4)
    if seen:
        progress(api, 0, *(row(str(i), "waiting", 0, prompt=4) for i in range(20)))
    assert plan(api)["pending_blocks"] == [8, 0]  # four small requests, two groups
    api.cfg.engine_contract["runtime_limits"]["max_num_seqs"] = 2
    assert plan(api)["pending_blocks"] == [4, 0]


def test_active_prefill_and_one_queued_batch_are_not_full_queue_reservations(api):
    reserve(api, "active")
    for i in range(8):
        reserve(api, f"q{i}")
    progress(
        api, 0, row("active", "prefill", 8, scheduled=16), *(row(f"q{i}", "waiting", 0) for i in range(8))
    )
    assert plan(api)["pending_blocks"] == [5, 0]  # 2 remaining + 3 next batch
    api.phases.first_token("active")
    assert plan(api)["pending_blocks"] == [3, 0]


def test_decode_growth_one_iteration_uses_scheduled_mtp_and_output_bound(api):
    for rid, output in (("ordinary", 100), ("short", 2)):
        reserve(api, rid, prompt=18, output=output)
        api.phases.first_token(rid)
    progress(api, 0, row("ordinary", "decode", 18, prompt=18), row("short", "decode", 18, prompt=18))
    assert plan(api)["growth_blocks"] == [0, 0]
    api.discovery.ranks[0].execution = dict(num_speculative_tokens=3)
    assert plan(api)["growth_blocks"] == [1, 0]  # only ordinary crosses the next attention boundary
    progress(api, 0, row("ordinary", "decode", 18, scheduled=22, prompt=18))
    assert plan(api)["growth_blocks"] == [1, 0]  # already allocated attention, only Mamba crosses


def test_preempted_request_requeues_without_reusing_old_local_credit(api):
    reserve(api, "r", local=16)
    api.phases.first_token("r")
    progress(api, 0, row("r", "waiting", 0, replay=1))
    assert plan(api)["pending_blocks"] == [3, 0]
    progress(api, 0, dict(row("r", "prefill", 16, replay=1), prefill_target=32))
    assert plan(api)["pending_blocks"] == [3, 0]


def test_old_reservation_or_mismatched_row_never_counted(api):
    reserve(api, "bad")
    entry = api.phases.entries["bad"]
    progress(api, 0, row("bad", "waiting", 0, prompt=20))
    assert plan(api)["pending_blocks"] == [0, 0]
    progress(api, 0)
    entry["store_reserved_at"] -= api.cfg.metrics_ttl_s + 1
    assert plan(api)["pending_blocks"] == [0, 0]
    entry["store_generation"] = ("different", 0)
    progress(api, 0, row("bad", "waiting", 0))
    assert plan(api)["pending_blocks"] == [0, 0]


@pytest.mark.parametrize("case", ["expired", "future", "epoch", "pool", "reset", "usage"])
def test_rank_missing_fresh_evidence_falls_back(api, case):
    state = api.discovery.ranks[0]
    usage = [0, 0]
    if case == "expired":
        api.policy.store_load.samples[0] = (time.monotonic() - 60, {})
    if case == "future":
        api.policy.store_load.samples[0] = (time.monotonic() + 60, {})
    if case == "epoch":
        state.engine_epoch = "other"
    if case == "pool":
        state.store_identity = "different"
    if case == "reset":
        state.recovery_generation += 1
    if case == "usage":
        usage[0] = None
    p = plan(api, usage=usage)
    assert p["spare_blocks"] == [None, 96]
    assert all(values[0] is None for values in p.values())
    api.policy.store_load.samples[1] = None
    assert plan(api, usage=usage) is None


def test_incomplete_runtime_or_invalid_length_defers_to_original_guard(api):
    assert plan(api, 257) is None
    del api.cfg.engine_contract["runtime_limits"]
    assert plan(api) is None


def test_lookahead_is_deferred_during_receive_and_counted_only_once_on_forward(api):
    api.discovery.ranks[0].execution = dict(num_speculative_tokens=3)
    reserve(api, "r", prompt=24, external=16)
    progress(api, 0, row("r", "loading", 16, external=16))
    # 16 allocated, [16, 27) spans two new attention pages and a state move.
    assert plan(api)["pending_blocks"] == [3, 0]
    progress(api, 0, row("r", "prefill", 16, scheduled=18, external=16))
    assert plan(api)["pending_blocks"] == [1, 0]
    progress(api, 0, row("r", "prefill", 18, scheduled=24, external=16))
    assert plan(api)["pending_blocks"] == [0, 0]


def test_invalid_scheduled_count_cannot_manufacture_spare_pages(api):
    reserve(api, "bad")
    for value in (7, True, 9999):
        progress(api, 0, row("bad", "prefill", 8, scheduled=value))
        assert plan(api)["spare_blocks"] == [46, 6]


def test_multiple_full_attention_groups_have_independent_page_boundaries(api):
    api.cfg.engine_contract["groups"].append(dict(kind="full_attention", block_size=4))
    assert plan(api, prompt=16, tiers=((6, 0, 0), (0, 0, 8)))["new_blocks"] == [6, 7]
    reserve(api, "r", prompt=16)
    progress(api, 0, row("r", "prefill", 8, prompt=16))
    assert plan(api)["pending_blocks"] == [4, 0]


def test_native_progress_sample_credits_allocated_but_unfinished_work(api):
    reserve(api, "r", prompt=40)
    req = SimpleNamespace(
        request_id="r",
        status=SimpleNamespace(name="RUNNING"),
        num_prompt_tokens=40,
        num_computed_tokens=24,
        num_in_flight_tokens=16,
    )
    scheduler = SimpleNamespace(requests={"r": req}, finished_recving_kv_req_ids=set())
    sample = StoreProgress().sample(scheduler)
    sample["engine_epoch"] = "epoch-0"
    assert sample["requests"][0]["context_tokens"] == 8
    assert sample["requests"][0]["scheduled_tokens"] == 24
    api.engine_progress(0, sample)
    assert plan(api)["pending_blocks"] == [3, 0]


def test_earlier_sample_for_reused_id_cannot_discharge_a_new_reservation(api):
    progress(api, 0, row("r", "decode", 24, prompt=20))
    reserve(api, "r", prompt=24)
    assert plan(api)["pending_blocks"] == [3, 0]
