"""Execute pinned native methods; compare their state with and without R2 hooks."""

import ast
import asyncio
import copy
import functools
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_discovery import metrics

from kvcompass_ascend import vllm_plugin
from kvcompass_ascend.inprocess import ShadowRuntime
from kvcompass_ascend.vllm_plugin import audit_client, install, register

ROOT = Path(__file__).resolve().parents[1]


class Base:
    def __init__(self):
        self.client_count, self.client_index, self.eng_start_index = 1, 0, 0
        self.engine_ranks_managed = [0, 1]
        self.core_engines = [b"\0\0", b"\1\0"]
        self.lb_engines = [[0, 0, 0], [0, 0, 0]]
        self.reqs_in_flight, self.engine_inflight = {}, Counter()
        self.resources = SimpleNamespace(engine_dead=False)
        self.aborts = []
        self.shutdown_calls = 0
        self.fail_send = False

    async def _abort_requests(self, ids, engine):
        self.aborts.append((ids, engine))

    async def add_request_async(self, request):
        self.get_core_engine_for_request(request)
        if self.fail_send:
            raise RuntimeError("native send failure")

    def shutdown(self, timeout=None):
        self.shutdown_calls += 1
        return timeout


def source_type():
    path = ROOT / "evidence/upstream_vllm_v0_30_0/vllm/v1/engine/core_client.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DPLBAsyncMPClient")
    names = {"get_core_engine_for_request", "process_engine_outputs", "abort_requests_async"}
    methods = [
        n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names
    ]
    namespace = {
        "sys": sys,
        "defaultdict": defaultdict,
        "get_late_interaction_engine_index": lambda params, n: getattr(params, "engine_index", None),
    }
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)] + methods,
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    exec(compile(module, str(path), "exec"), namespace)
    return type("PinnedDPLB", (Base,), {n.name: namespace[n.name] for n in methods})


def request(rid="r", **kwargs):
    return SimpleNamespace(
        **{
            "request_id": rid,
            "external_req_id": rid,
            "data_parallel_rank": None,
            "prompt_token_ids": [1, 2, 3, 4, 5],
            "sampling_params": SimpleNamespace(extra_args=None),
            "pooling_params": None,
            "lora_request": None,
            "cache_salt": None,
            "prompt_embeds": None,
            "prompt_is_token_ids": None,
            "mm_features": None,
            **kwargs,
        }
    )


def setup_shadow(cfg, tmp_path, **kwargs):
    state = ShadowRuntime(cfg, tmp_path / "journal.jsonl", tmp_path / "status.json", {}, **kwargs)
    state.policy.update_metrics(metrics())
    state.policy.reserve = lambda *args: pytest.fail("shadow must never reserve work")
    cls = source_type()
    assert install(cls, lambda client, audit: state)
    return cls(), state


def batch(rid, rank, *, done=True, tokens=(42,), cached=4):
    return SimpleNamespace(
        engine_index=rank,
        finished_requests={rid} if done else None,
        outputs=[
            SimpleNamespace(
                request_id=rid,
                new_token_ids=list(tokens),
                finish_reason=0 if done else None,
                prefill_stats=None
                if cached is None
                else SimpleNamespace(num_cached_tokens=cached, num_local_cached_tokens=cached),
            )
        ],
    )


def test_installed_contract_matches_fixed_source():
    audit = audit_client(source_type())
    assert (
        audit["methods"]["get_core_engine_for_request"]["source_sha256"]
        == "f9f091f3c1ab38c4de60ff58e216379bd6587570ac9bc3862c74ff9134f06255"
    )


@pytest.mark.parametrize("mode", ["off", "typo"])
def test_plugin_default_off_and_unsupported_modes_do_not_import_vllm(monkeypatch, mode):
    import builtins

    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.startswith("vllm"):
            pytest.fail("mode must not import or patch vllm")
        return original(name, *args, **kwargs)

    monkeypatch.setenv("KVCOMPASS_INPROCESS_MODE", mode)
    monkeypatch.setattr(builtins, "__import__", guarded)
    register()


@pytest.mark.parametrize("field,value", [("engine_state_enabled", "0"), ("engine_state_offload", "1")])
def test_plugin_reports_discovery_mode_mismatch(cfg, tmp_path, monkeypatch, field, value):
    config, status = tmp_path / "config.json", tmp_path / "status.json"
    cfg.engine_state_enabled = True
    config.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    monkeypatch.setenv("KVCOMPASS_INPROCESS_MODE", "active")
    monkeypatch.setenv(f"KVCOMPASS_{field.upper()}", value)
    monkeypatch.setenv("KVCOMPASS_INPROCESS_CONFIG", str(config))
    monkeypatch.setenv("KVCOMPASS_INPROCESS_STATUS", str(status))
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.core_client", SimpleNamespace(DPLBAsyncMPClient=object))
    factories = []
    monkeypatch.setattr(vllm_plugin, "install", lambda cls, factory, **kwargs: factories.append(factory))
    register()
    with pytest.raises(ValueError, match=f"must match {field}"):
        factories[0](None, {})
    report = json.loads(status.read_text(encoding="utf-8"))
    assert report["effective_active"] is False
    assert report["readiness"]["disabled_reasons"] == ["runtime_initialization_failed"]


def test_changed_native_method_is_rejected_before_patching(cfg, tmp_path):
    cls = source_type()
    original_select = cls.get_core_engine_for_request
    original_outputs = cls.process_engine_outputs
    cls.get_core_engine_for_request = lambda self, request: self.core_engines[0]
    with pytest.raises(RuntimeError, match="unsupported installed DP method"):
        install(cls, lambda *args: None)
    assert cls.process_engine_outputs is original_outputs
    assert not getattr(cls, "_kvcompass_shadow_installed", False)
    cls.get_core_engine_for_request = functools.wraps(original_select)(lambda *args: None)
    with pytest.raises(RuntimeError, match="already wrapped"):
        install(cls, lambda *args: None)


def test_shadow_preserves_native_choices_counters_request_and_tie_rotation(cfg, tmp_path):
    baseline = source_type()()
    client, state = setup_shadow(cfg, tmp_path)
    state.policy.lookup = lambda tokens: ([0, 4], [0, 1])
    original_decide = state.policy.decide
    seen = []

    def decide(tokens):
        seen.append(tokens)
        return original_decide(tokens)

    state.policy.decide = decide
    for i in range(10):
        req = request(str(i), data_parallel_rank=1 if i == 4 else None)
        before = copy.deepcopy(vars(req))
        expected = baseline.get_core_engine_for_request(copy.deepcopy(req))
        assert client.get_core_engine_for_request(req) == expected
        assert vars(req) == before
        assert client.reqs_in_flight == baseline.reqs_in_flight
        assert client.engine_inflight == baseline.engine_inflight
        assert client.lb_engines == baseline.lb_engines
        assert client.eng_start_index == baseline.eng_start_index
        if i != 4:
            assert seen[-1] is req.prompt_token_ids
        assert not state.policy.reservations
    # Cache preference is allowed to disagree; it cannot affect native dispatch.
    dispatches = [r for r in state.rows if r["type"] == "dispatch"]
    assert any(r["recommended_rank"] != r["dispatch_rank"] for r in dispatches if r["decision"])
    assert all("prompt_token_ids" not in record for record in state.pending.values())


@pytest.mark.parametrize(
    "fields,reason",
    [
        ({"data_parallel_rank": 1}, "explicit_rank"),
        ({"pooling_params": SimpleNamespace(engine_index=1)}, "pooling_params"),
        ({"lora_request": object()}, "lora_request"),
        ({"mm_features": [object()]}, "mm_features"),
        ({"cache_salt": ""}, "cache_salt"),
        ({"prompt_embeds": object()}, "prompt_embeds"),
        ({"prompt_is_token_ids": [True]}, "prompt_is_token_ids"),
        ({"sampling_params": SimpleNamespace(extra_args={"kv_transfer_params": {}})}, "sampling_params"),
        ({"resumable": True}, "resumable"),
    ],
)
def test_unsupported_requests_use_original_selector_unchanged(cfg, tmp_path, fields, reason):
    client, state = setup_shadow(cfg, tmp_path)
    state.policy.decide = lambda *args: pytest.fail("unsupported affinity lookup")
    req = request(**fields)
    client.get_core_engine_for_request(req)
    assert state.pending["r"]["bypass"] == reason
    assert state.pending["r"]["decision"] is None
    assert sum(client.engine_inflight.values()) == 1


@pytest.mark.asyncio
async def test_output_and_abort_keep_native_ownership_and_drain_tracking(cfg, tmp_path):
    client, state = setup_shadow(cfg, tmp_path)
    client.get_core_engine_for_request(request())
    first = batch("r", 0, done=False, cached=None)
    await client.process_engine_outputs(client, first)
    assert state.pending["r"]["first_token_seen"]
    assert state.pending["r"]["actual_cached_tokens"] is None
    await client.abort_requests_async(["r"])
    assert client.aborts == [(["r"], client.core_engines[0])]
    assert "r" in client.reqs_in_flight and state.pending["r"]["abort_requested"]
    done = batch("r", 0, tokens=())
    await client.process_engine_outputs(client, done)
    await client.process_engine_outputs(client, done)  # Duplicate completion is idempotent.
    assert not client.reqs_in_flight and not state.pending
    assert sum(client.engine_inflight.values()) == 0
    assert state.counters["finished"] == state.counters["first_tokens"] == 1
    assert state.counters["actual_rank_mismatch"] == 0
    assert [r for r in state.rows if r["type"] == "finish"][0]["actual_cached_tokens"] == 4
    assert not state.policy.reservations
    assert client.shutdown(2) == 2 and client.shutdown_calls == 1
    assert state.status_path.is_file() and state.journal.is_file()


@pytest.mark.asyncio
@pytest.mark.parametrize("offload_engine_state", [False, True])
@pytest.mark.parametrize("local_tokens,expected_belief", [(0, 0.8), (2, 0.9), (None, 1.0)])
async def test_belief_uses_local_cache_feedback(
    cfg, tmp_path, local_tokens, expected_belief, offload_engine_state
):
    cfg.engine_state_enabled = cfg.engine_state_offload = offload_engine_state
    client, state = setup_shadow(cfg, tmp_path)
    state.policy.lookup = lambda tokens: ([4, 0], [1, 0])
    assert client.get_core_engine_for_request(request()) == client.core_engines[0]
    total_tokens = 2 if local_tokens is None else 4
    done = batch("r", 0, cached=total_tokens)
    external_tokens = None if local_tokens is None else 4 - local_tokens
    stats = done.outputs[0].prefill_stats
    stats.num_local_cached_tokens = local_tokens
    stats.num_external_cached_tokens = external_tokens
    await client.process_engine_outputs(client, done)
    assert state.policy.belief == pytest.approx([expected_belief, 1.0])
    finished = next(row for row in state.rows if row["type"] == "finish")
    assert finished["actual_cached_tokens"] == total_tokens
    assert finished["actual_local_cached_tokens"] == local_tokens
    assert finished["actual_external_cached_tokens"] == external_tokens


@pytest.mark.asyncio
async def test_finished_set_without_output_cleans_aborted_tracking(cfg, tmp_path):
    client, state = setup_shadow(cfg, tmp_path)
    client.get_core_engine_for_request(request())
    await client.abort_requests_async(["r"])
    await client.process_engine_outputs(
        client, SimpleNamespace(engine_index=0, outputs=[], finished_requests={"r"})
    )
    assert not state.pending and not client.reqs_in_flight
    assert [r for r in state.rows if r["type"] == "finish"][0]["actual_cached_tokens"] is None


@pytest.mark.asyncio
async def test_native_send_errors_are_propagated_without_observer_leak(cfg, tmp_path):
    client, state = setup_shadow(cfg, tmp_path)
    client.fail_send = True
    with pytest.raises(RuntimeError, match="native send failure"):
        await client.add_request_async(request())
    assert not state.pending and state.counters["send_failed"] == 1
    # Native owns this registration. Observation must not decrement/rewrite it.
    assert client.engine_inflight[client.core_engines[0]] == 1


def test_observer_exception_or_tracking_overflow_cannot_redirect_or_duplicate_native(cfg, tmp_path):
    client, state = setup_shadow(cfg, tmp_path, max_pending=1)
    client.get_core_engine_for_request(request("a"))
    client.get_core_engine_for_request(request("b"))
    assert state.counters["tracking_overflow_or_duplicate"] == 1
    state.policy.decide = lambda tokens: 1 / 0
    assert client.get_core_engine_for_request(request("c")) == client.core_engines[0]
    assert state.counters["observer_errors"] == 1
    assert sum(client.engine_inflight.values()) == 3
    assert not state.policy.reservations


def test_plugin_is_idempotent_and_preserves_native_invalid_rank_exception(cfg, tmp_path):
    client, state = setup_shadow(cfg, tmp_path)
    assert not install(type(client), lambda *args: pytest.fail("second installation"))
    with pytest.raises(IndexError):
        client.get_core_engine_for_request(request(data_parallel_rank=9))
    assert not client.reqs_in_flight and not state.pending


@pytest.mark.asyncio
async def test_cancelled_native_send_preserves_cancellation_and_native_finished_cleanup(cfg, tmp_path):
    cls = source_type()
    sending = asyncio.Event()

    async def add(client, req):
        client.get_core_engine_for_request(req)
        sending.set()
        await asyncio.Event().wait()

    cls.add_request_async = add
    state = ShadowRuntime(cfg, tmp_path / "log", tmp_path / "status", {})
    install(cls, lambda *args: state)
    client = cls()
    task = asyncio.create_task(client.add_request_async(request()))
    await sending.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not state.pending and state.counters["send_failed"] == 1
    assert client.engine_inflight[client.core_engines[0]] == 1
    await client.process_engine_outputs(client, batch("r", 0))
    assert not client.reqs_in_flight and not any(client.engine_inflight.values())


def test_runtime_rejects_unverified_tiers_and_smoke_does_not_pass_empty_evidence(cfg, tmp_path):
    cfg.cpu_enabled = True
    cfg.gamma_ms_per_token = 1
    with pytest.raises(ValueError, match="cpu_enabled=false"):
        ShadowRuntime(cfg, tmp_path / "log", tmp_path / "status", {})
    spec = importlib.util.spec_from_file_location("smoke_inprocess", ROOT / "scripts/smoke_inprocess.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.assess([], {}, 4, 640, 0)
    assert not result["passed"] and not result["checks"]["verified_prefix_recommendation"]


@pytest.mark.asyncio
async def test_smoke_accepts_drained_lifecycle_and_rejects_wrong_actual_engine(cfg, tmp_path):
    client, state = setup_shadow(cfg, tmp_path)
    state.policy.lookup = lambda tokens: ([0, 4], [0, 1])
    for rank in range(cfg.workers):
        state.discovery.heartbeat(rank)
    cases = [request("warm", data_parallel_rank=1)]
    cases += [request(f"native{i}") for i in range(8)]
    cases += [request(f"explicit{r}", data_parallel_rank=r) for r in range(cfg.workers)]
    cases += [request("salt", cache_salt="unique"), request("stream"), request("abort")]
    for req in cases:
        chosen = client.get_core_engine_for_request(req)
        rank = client.core_engines.index(chosen)
        if req.request_id == "abort":
            await client.abort_requests_async([req.request_id])
        await client.process_engine_outputs(client, batch(req.request_id, rank))
    spec = importlib.util.spec_from_file_location("smoke_inprocess", ROOT / "scripts/smoke_inprocess.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = list(state.rows)
    assert module.assess(rows, state.snapshot(), cfg.workers, 2, state.started_at)["passed"]
    corrupt = copy.deepcopy(rows)
    next(r for r in corrupt if r["type"] == "finish")["engine_index"] = 9
    result = module.assess(corrupt, state.snapshot(), cfg.workers, 2, state.started_at)
    assert not result["passed"] and not result["checks"]["actual_engines_match_native_dispatch"]
