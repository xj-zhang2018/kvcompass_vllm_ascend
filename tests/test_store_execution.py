import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_store_execution.py"
V1 = "(EngineCore_DP0 pid=88) Initializing a V1 LLM engine (v0.30.0) with config: "
DRAFT = "speculative_config=SpeculativeConfig(method='mtp', model='/fake', num_spec_tokens=3), "
GRAPH = "compilation_config={'mode': <CompilationMode.VLLM_COMPILE: 3>, " + (
    "'cudagraph_mode': <CUDAGraphMode.FULL_DECODE_ONLY: (2, 0)>, 'cudagraph_capture_sizes': [1, 4, 8]}"
)


@pytest.fixture
def execution(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    import check_store_execution

    return check_store_execution


def read(tmp_path, text):
    path = tmp_path / "vllm.log"
    path.write_text(text)
    return path


def cli(log, *args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--reference", log, *args], text=True, capture_output=True
    )


def test_real_v1_graph_repr_with_draft_only_eager(execution, tmp_path):
    args = {
        "speculative_config": {"method": "qwen3_5_mtp", "enforce_eager": True, "num_speculative_tokens": 3},
        "compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"},
    }
    v1 = V1 + "model='demo, enforce_eager=True, (test)', " + DRAFT + "enforce_eager=False, " + GRAPH
    log = read(tmp_path, f"\x1b[32mINFO\x1b[0m non-default args: {args!r}\n{v1}\n{v1}")
    assert execution.read_execution(log) == {
        "mode": "graph",
        "enforce_eager": False,
        "speculative_enforce_eager": True,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "num_speculative_tokens": 3,
        "sources": ["args", "v1"],
    }
    assert cli(log, "--mode-only").stdout == "graph\n"


@pytest.mark.parametrize(
    "text",
    [
        "non-default args: {'speculative_config': {'enforce_eager': True}}",
        V1 + "speculative_config=SpeculativeConfig(enforce_eager=True), " + "model='fake'",
        "INFO Enforce eager set, disabling torch.compile and CUDAGraphs.",
        "KVCOMPASS_LAYOUT {}",
        V1 + "enforce_eager=True\n" + V1 + "enforce_eager=False",
        V1 + "enforce_eager=True, " + GRAPH,
        V1 + "enforce_eager=False, compilation_config={'cudagraph_mode': 'NONE'}",
        "KVCOMPASS_LAYOUT " + json.dumps({"execution": {"enforce_eager": "false"}}),
    ],
)
def test_inconclusive_or_conflicting_logs_are_not_runnable(text, execution, tmp_path):
    with pytest.raises(ValueError):
        execution.read_execution(read(tmp_path, text))


@pytest.mark.parametrize("enum", ["FULL_DECODE_ONLY", "CUDAGraphMode.FULL_DECODE_ONLY"])
def test_layout_compares_with_v1_and_refuses_different_mtp(execution, tmp_path, enum):
    config = dict(
        enforce_eager=False,
        cudagraph_mode=enum,
        speculative_enforce_eager=True,
        num_speculative_tokens=3,
    )
    target = execution.read_execution(read(tmp_path, "KVCOMPASS_LAYOUT " + json.dumps({"execution": config})))
    ref = execution.read_execution(read(tmp_path, V1 + DRAFT + "enforce_eager=False, " + GRAPH))
    assert ref["num_speculative_tokens"] == 3
    assert execution.execution_differences(ref, target) == []
    assert execution.execution_differences(target, {**target, "speculative_enforce_eager": False}) == [
        "speculative_enforce_eager"
    ]
    disabled = execution.read_execution(read(tmp_path, V1 + "speculative_config=None, enforce_eager=False"))
    assert execution.execution_differences(ref, disabled) == ["num_speculative_tokens"]


def test_absent_mtp_in_layout_cannot_match_mtp3(tmp_path):
    reference = read(tmp_path, V1 + DRAFT + "enforce_eager=True")
    target = tmp_path / "target.log"
    target.write_text('KVCOMPASS_LAYOUT {"execution":{"enforce_eager":true,"num_speculative_tokens":null}}')
    result = cli(reference, "--compare", target)
    assert result.returncode == 1
    assert json.loads(result.stdout)["comparisons"][0]["differences"] == ["num_speculative_tokens"]


def test_nested_and_target_flags_are_independent(tmp_path, execution):
    path = read(
        tmp_path, """non-default args: {"speculative_config":{"enforce_eager":false},"enforce_eager":true}"""
    )
    assert execution.read_execution(path)["speculative_enforce_eager"] is False
    assert cli(path, "--mode-only").stdout == "eager\n"


def test_error_summary_covers_entire_log_and_does_not_echo_text(tmp_path, execution, monkeypatch):
    reference = read(tmp_path, V1 + "enforce_eager=False, " + GRAPH)
    eager = tmp_path / "eager.log"
    eager.write_text(
        V1
        + "enforce_eager=True, compilation_config={'cudagraph_mode': <CUDAGraphMode.NONE: 0>}\n"
        + "KVCompass state rank 2: unusable engine state: tier_evidence_stale\n" * 2
        + "KVCompass state rank 1: connector reported invalid blocks during KV receive\n"
        + "KVCompass state rank 1: private-request-data\n"
    )
    result = cli(reference, "--compare", reference, eager, "--compare", reference, "--summarize-errors")
    assert result.returncode == 1 and "private-request-data" not in result.stdout
    report = json.loads(result.stdout)
    assert not report["passed"]
    assert [row["matches"] for row in report["comparisons"]] == [True, False, True]
    state = report["comparisons"][1]["state_errors"]
    assert state["by_reason"] == {"tier_evidence_stale": 2, "invalid_blocks": 1, "other": 1}
    assert state["total"] == 4 and state["by_rank"]["2"] == {"tier_evidence_stale": 2}
    monkeypatch.setattr(execution, "_STARTUP_BYTES", 1)
    assert execution.summarize_errors(eager) == state
    assert execution.read_execution(eager)["mode"] == "eager"


def test_no_output_on_missing_input(tmp_path):
    result = cli(tmp_path / "unknown.log", "--mode-only")
    assert result.returncode == 1 and result.stdout == ""
