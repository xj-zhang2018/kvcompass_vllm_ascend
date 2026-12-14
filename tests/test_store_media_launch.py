"""Drive the paired-trial shell from preflight to cleanup without an NPU."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("arm", ["offonly", "adaptive"])
@pytest.mark.parametrize(
    "mode,bench_rc",
    [
        ("local-hbm", 0),
        ("host-shm", 0),
        ("host-shm-ssd", 0),
        ("hbm-dram-ssd", 0),
        ("local-hbm", 7),
        ("host-shm", "late_error"),
    ],
)
def test_stop_after_benchmark_only_owns_child(tmp_path, arm, mode, bench_rc):
    root = Path(__file__).resolve().parents[1]
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    launch = scripts / "start_store_v3.sh"
    shutil.copyfile(root / "scripts" / launch.name, launch)
    (scripts / "bench_store_hit50.sh").write_text(
        """if [[ $1 == --check-dataset ]]; then exit 0; fi
test -f "$RUN/live" || exit 99
echo "$@" > "$RUN/bench.args"
echo live > "$RUN/summary.txt"
touch "$RUN/evidence.tgz"
exit "$BENCH_RC"
"""
    )
    for name, code in {
        "git": "echo abc123",
        "python": """echo "$@" >> "$RUN/checks"
if [ "$1" = scripts/store_transport.py ]; then
    test -f "$RUN/stopped" || exit 2
    if [ "$LATE_ERROR" = 1 ]; then echo transport-error; exit 1; fi
fi
if [ "$1" = scripts/check_store_service.py ]; then touch "$RUN/execution-verified.json"; fi""",
        "curl": 'test -f "$RUN/live"',
        "setsid": """trap 'rm -f "$RUN/live"; touch "$RUN/stopped"; exit 0' TERM
echo "$@" > "$RUN/start.args"
printf '%s\\n' "$EXECUTION_MODE" "$COMPILATION_CONFIG" "$SPECULATIVE_CONFIG" "$DP_SIZE" "$TP_SIZE" \
    "$MAX_MODEL_LEN" "$MAX_NUM_BATCHED_TOKENS" "$MAX_NUM_SEQS" "$GPU_MEMORY_UTILIZATION" > "$RUN/settings"
touch "$RUN/live"
while true; do sleep 0.05; done""",
        "sleep": "exec /bin/sleep 0.05",
    }.items():
        file = tmp_path / name
        file.write_text("#!/bin/sh\n" + code + "\n")
        file.chmod(0o755)
    for name in ("config.py", "aisbench_test.py", "ds"):
        (tmp_path / name).write_text("stub\n")
    run = tmp_path / "new run"
    run.mkdir()
    late = bench_rc == "late_error"
    env = dict(
        os.environ,
        PATH=str(tmp_path) + os.pathsep + os.environ["PATH"],
        BENCH_RC="0" if late else str(bench_rc),
        LATE_ERROR=str(int(late)),
    )
    opts = ["--media", mode] + (["--offonly"] if arm == "offonly" else [])
    cmd = ["bash", launch, *opts, "--stop-after-benchmark", run]
    invalid = subprocess.run(cmd, env=env, timeout=5, capture_output=True)
    assert invalid.returncode == 2 and not (run / "service.pid").exists()
    result = subprocess.run(
        [*cmd, tmp_path, tmp_path / "ds"], env=env, timeout=8, text=True, capture_output=True
    )
    assert result.returncode == (1 if late else bench_rc), result.stderr
    if late:
        assert (run / "trial.exit").read_text().strip() == "1"
        assert "transport-error" in (run / "summary.txt").read_text()
        assert (run / "evidence-before-stop.tgz").exists()
    else:
        assert (run / "summary.txt").read_text().strip() == "live"
    graph, compilation, spec, *limits = (run / "settings").read_text().splitlines()
    assert graph == "graph" and json.loads(compilation)["cudagraph_mode"] == "FULL_DECODE_ONLY"
    assert json.loads(spec) == {"method": "mtp", "num_speculative_tokens": 3, "enforce_eager": True}
    assert limits == ["4", "2", "262144", "4096", "128", "0.9"]
    assert (run / "stopped").is_file() and not (run / "live").exists()
    assert " ".join(opts) in (run / "start.args").read_text()
    assert ("--offonly" in (run / "bench.args").read_text()) == (arm == "offonly")
    assert ("--before-benchmark" in (run / "checks").read_text()) == (arm == "adaptive")
