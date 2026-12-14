#!/usr/bin/env bash
# One fixed-output v3 hit80, hit50 or hit30 trial against an already started server.
# Never deploy, clear the pool, modify the original client, or retry inference.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
check_dataset() {
    python - "$1" <<'PYDATA'
import sys
from pathlib import Path
sys.path.insert(0, "scripts")
from summarize_store_trial import dataset_spec

try:
    print(*dataset_spec(Path(sys.argv[1])))
except OSError:
    raise SystemExit("无法读取 v3 数据集")
except ValueError as exc:
    raise SystemExit(str(exc))
PYDATA
}
if [[ $# == 2 && $1 == --check-dataset ]]; then
    check_dataset "$2"
    exit 0
fi
arm=adaptive
if [[ ${1:-} == --offonly ]]; then
    arm=offonly
    shift
fi
if [[ $# != 3 ]]; then
    echo "usage: bash scripts/bench_store_hit50.sh [--offonly] RUN AISBENCH_DIR DATASET | --check-dataset DATASET" >&2
    exit 2
fi
spec=$(check_dataset "$3")
read -r DATASET EXPECTED <<< "$spec"
[[ $DATASET =~ ^hit(80|50|30)$ && $EXPECTED =~ ^[0-9]+$ ]] || exit 2
RUN=$(cd "$1" && pwd)
AIS=$(cd "$2" && pwd)
DS=$(realpath "$3")
COMMIT=$(git rev-parse HEAD)
URL=http://127.0.0.1:8811
test -s "$DS" && test -s "$AIS/aisbench_test.py" && test -s "$AIS/config.py" || {
    echo '请检查 v3 数据集和 AISBench 客户端路径' >&2
    exit 1
}
if [[ -e "$RUN/aisbench.stdout.log" || -e "$RUN/summary.txt" || -e "$RUN/bench.started" ]]; then
    echo "已有压测记录，不重复执行。结果目录 $RUN" >&2
    exit 1
fi
test "$(cat "$RUN/commit.txt")" = "$COMMIT"
if [[ $arm == offonly ]]; then
    if [[ -e "$RUN/status.json" || -e "$RUN/journal.jsonl" ||
          ! -s "$RUN/deploy.log" || ! -s "$RUN/store-media.json" ]]; then
        echo "请使用具备部署日志和物理存储回执的独立纯卸载目录" >&2
        exit 1
    fi
    curl --noproxy '*' -fsS --max-time 5 "$URL/health" >/dev/null
    python scripts/store_media_check.py verify --run "$RUN" --offonly
else
    CFG="$(dirname "$RUN")/active.json"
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
fi
OUTPUT_BASE=${KVCOMPASS_TRIAL_OUTPUT_BASE:-/root/matrix_outputs}
mkdir -p "$OUTPUT_BASE"
OUT=$(mktemp -d "${OUTPUT_BASE}/${DATASET}_${arm}.XXXXXXXX")
echo "DATASET=$DATASET EXPECTED=$EXPECTED"
echo "RUN=$RUN"
echo "OUT=$OUT"
mkdir "$OUT/client" "$OUT/results"
tar -C "$AIS" --exclude=./outputs --exclude=./.git --exclude=__pycache__ -cf - . |
    tar -C "$OUT/client" -xf -
(
    cd "$OUT/client"
    test ! -L config.py && test ! -L config.py.trial && test ! -L aisbench_result.csv || exit 1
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
pool_snapshot() {
    if [[ -n "${KVCOMPASS_TRIAL_MMC_LOCAL:-}" ]]; then
        python - "$RUN/pool.$1.json" <<'PYPOOL'
import json
import sys
sys.path.insert(0, "scripts")
from store_calibration_pool import StorePool
with StorePool() as pool, open(sys.argv[1], "x") as output:
    json.dump(pool.counters(), output)
PYPOOL
    fi
}
sleep 30
pool_snapshot before
curl --noproxy '*' -fsS "$URL/metrics" > "$RUN/metrics.before.prom"
rc=0
(
    cd "$OUT/client" || exit 1
    # The business matrix owns this process group and signals it on cancellation.
    limit=(timeout)
    if [[ ${KVCOMPASS_BUSINESS_ARGS:-} == 1 ]]; then limit+=(--foreground); fi
    "${limit[@]}" 4500 python aisbench_test.py --test_type stream --dataset "$DS" \
        --concurrency 64 --output_len 512 --dp 4 --npu_num 8
) > "$RUN/aisbench.stdout.log" 2>&1 || rc=$?
curl --noproxy '*' -fsS "$URL/metrics" > "$RUN/metrics.after.prom" || rc=1
pool_snapshot after || rc=1
tail -n "+$((before+1))" "$OUT/client/aisbench_result.csv" > "$RUN/result.rows.csv"
summary=(--run "$RUN" --expected-requests "$EXPECTED" --output-tokens 512
         --expected-concurrency 64 --dataset-label "$DATASET" --commit "$COMMIT")
if [[ $arm == offonly ]]; then
    summary+=(--offonly)
    evidence=(deploy.log)
    if [[ -f "$RUN/execution-reference.json" ]]; then
        evidence+=(execution-reference.json)
    fi
else
    # Allow the last asynchronous journal flush. Never retry the benchmark.
    for attempt in {1..10}; do
        if python scripts/audit_store_routing.py --run "$RUN" --aisbench-log "$RUN/aisbench.stdout.log" \
            --output-tokens 512 --expected-requests "$EXPECTED" > "$RUN/routing-audit.json" 2>"$RUN/audit.stderr.log"; then
            break
        fi
        if [[ "$attempt" == 10 ]]; then rc=1; break; fi
        sleep 1
    done
    evidence=(status.json journal.jsonl routing-audit.json vllm.log execution-reference.json
              execution-verified.json audit.stderr.log)
fi
for counts in pool.before.json pool.after.json; do
    if [[ -f "$RUN/$counts" ]]; then evidence+=("$counts"); fi
done
if [[ -f "$RUN/cache-capacity.prom" ]]; then evidence+=(cache-capacity.prom); fi
if [[ -f "$RUN/store-media.json" ]]; then
    evidence+=(store-media.json)
    if [[ $arm == adaptive ]]; then
        # The normal vLLM shutdown hook marks the live status closed and
        # unready. Preserve this benchmark's final live state for paired audit.
        cp "$RUN/status.json" "$RUN/benchmark-status.json"
        evidence+=(benchmark-status.json)
    fi
fi
printf '%s\n' "$rc" > "$RUN/trial.exit"
python scripts/summarize_store_trial.py "${summary[@]}" | tee "$RUN/summary.txt" || rc=1
# Preserve a non-zero final outcome even if the AISBench command itself succeeded.
printf '%s\n' "$rc" > "$RUN/trial.exit"
tar -czf "$RUN/evidence.tgz" -C "$RUN" "${evidence[@]}" dataset.sha256 \
    metrics.before.prom metrics.after.prom aisbench.stdout.log result.rows.csv commit.txt \
    summary.txt trial.exit
echo "请复制 $RUN/summary.txt 的内容。证据包仅保存在本机。"
exit "$rc"
