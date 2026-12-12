#!/usr/bin/env bash
# One fixed-output v3 hit50 trial against an already started adaptive server.
# Never deploy, clear the pool, modify the original client, or retry inference.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ $# != 3 ]]; then
    echo "usage: bash scripts/bench_store_hit50.sh RUN AISBENCH_DIR DATASET" >&2
    exit 2
fi
RUN=$(cd "$1" && pwd)
AIS=$(cd "$2" && pwd)
DS=$(realpath "$3")
CFG="$(dirname "$RUN")/active.json"
COMMIT=$(git rev-parse HEAD)
URL=http://127.0.0.1:8811
test -s "$DS" && test -s "$AIS/aisbench_test.py" && test -s "$AIS/config.py" || {
    echo '请检查 hit50 数据集和 AISBench 客户端路径' >&2
    exit 1
}
if [[ -e "$RUN/aisbench.stdout.log" || -e "$RUN/summary.txt" ]]; then
    echo "已有压测记录，不重复执行。结果目录 $RUN" >&2
    exit 1
fi
test "$(cat "$RUN/commit.txt")" = "$COMMIT"
python scripts/check_store_service.py --config "$CFG" --run "$RUN" \
    --expect-routing adaptive --before-benchmark
python - "$RUN" <<'PY'
import json
from pathlib import Path
import sys

run = Path(sys.argv[1])
status = json.loads((run / "status.json").read_text())
if "inflight_producers" not in status or not status.get("store_confidence"):
    raise SystemExit("请检查运行中的 KVCompass 版本")
if status.get("counters", {}).get("dispatches") or any(
    json.loads(line)["type"] == "dispatch" for line in (run / "journal.jsonl").read_text().splitlines()
):
    raise SystemExit("本轮已有推理流量，请保留现场")
PY
OUTPUT_BASE=${KVCOMPASS_TRIAL_OUTPUT_BASE:-/root/matrix_outputs}
mkdir -p "$OUTPUT_BASE"
OUT=$(mktemp -d "$OUTPUT_BASE/hit50_adaptive.XXXXXXXX")
echo "RUN=$RUN"
echo "OUT=$OUT"
mkdir "$OUT/client" "$OUT/results"
tar -C "$AIS" --exclude=./outputs --exclude=./.git --exclude=__pycache__ -cf - . |
    tar -C "$OUT/client" -xf -
(
    cd "$OUT/client"
    test ! -L config.py && test ! -L aisbench_result.csv || exit 1
    grep -q '^OUTPUT_DIR = ' config.py
    sed "s|^OUTPUT_DIR = .*|OUTPUT_DIR = \"$OUT/results\"|" config.py > config.py.trial
    mv config.py.trial config.py
    mkdir -p outputs
    touch aisbench_result.csv
)
# The lock is a permanent receipt for this service epoch, even after a failed bench.
mkdir "$RUN/bench.started"
echo "$OUT" > "$RUN/client-output.txt"
sha256sum "$DS" > "$RUN/dataset.sha256"
before=$(wc -l < "$OUT/client/aisbench_result.csv")
sleep 30
curl --noproxy '*' -fsS "$URL/metrics" > "$RUN/metrics.before.prom"
rc=0
(
    cd "$OUT/client" || exit 1
    timeout 4500 python aisbench_test.py --test_type stream --dataset "$DS" \
        --concurrency 64 --output_len 512 --dp 4 --npu_num 8
) > "$RUN/aisbench.stdout.log" 2>&1 || rc=$?
curl --noproxy '*' -fsS "$URL/metrics" > "$RUN/metrics.after.prom" || rc=1
tail -n "+$((before+1))" "$OUT/client/aisbench_result.csv" > "$RUN/result.rows.csv"
# Allow the last asynchronous journal flush. Never retry the benchmark.
for attempt in {1..10}; do
    if python scripts/audit_store_routing.py --run "$RUN" --aisbench-log "$RUN/aisbench.stdout.log" \
        --output-tokens 512 --expected-requests 233 > "$RUN/routing-audit.json" 2>"$RUN/audit.stderr.log"; then
        break
    fi
    if [[ "$attempt" == 10 ]]; then rc=1; break; fi
    sleep 1
done
printf '%s\n' "$rc" > "$RUN/trial.exit"
python scripts/summarize_store_trial.py --run "$RUN" --expected-requests 233 \
    --output-tokens 512 --expected-concurrency 64 --commit "$COMMIT" | tee "$RUN/summary.txt" || rc=1
tar -czf "$RUN/evidence.tgz" -C "$RUN" status.json journal.jsonl routing-audit.json \
    vllm.log execution-reference.json execution-verified.json dataset.sha256 \
    metrics.before.prom metrics.after.prom aisbench.stdout.log result.rows.csv commit.txt \
    summary.txt trial.exit audit.stderr.log
echo "请复制 $RUN/summary.txt 的内容。证据包仅保存在本机。"
exit "$rc"
