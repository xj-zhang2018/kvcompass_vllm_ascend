#!/usr/bin/env bash
# Start only the verified v3 graph/MTP service. An optional AISBench path and
# dataset run a single trial in exactly the same shell environment.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
media=()
arm=()
stop_after=0
foreground=0
log=vllm.log
if [[ ${1:-} == --media && $# -ge 2 ]]; then
    case "$2" in
        local-hbm|host-shm|host-shm-ssd|hbm-dram-ssd) ;;
        *) echo '仅 HBM 使用 local-hbm，禁止使用旧的池内 HBM 配置。' >&2; exit 2 ;;
    esac
    media=(--media "$2")
    shift 2
    if [[ ${1:-} == --offonly ]]; then
        arm=(--offonly)
        log=deploy.log
        shift
    fi
    if [[ ${1:-} == --foreground ]]; then
        foreground=1
        shift
    fi
    if [[ ${1:-} == --stop-after-benchmark ]]; then
        stop_after=1
        shift
    fi
fi
if [[ $# != 3 && ( $# != 1 || $stop_after == 1 ) ]]; then
    echo 'usage: bash scripts/start_store_v3.sh [--media local-hbm|host-shm|host-shm-ssd|hbm-dram-ssd [--offonly] [--stop-after-benchmark]] NEW_RUN [AISBENCH_DIR V3_DATASET]' >&2
    exit 2
fi
export RUN
RUN=$(cd "$1" && pwd)
WORK=$(dirname "$RUN")
COMMIT=$(git rev-parse HEAD)
if [[ -n "$(ls -A "$RUN")" ]]; then
    echo "请使用原校准目录下新建的空 RUN 目录，已有结果保留在 $RUN" >&2
    exit 1
fi
if [[ $# == 3 ]]; then
    test -s "$2/aisbench_test.py" && test -s "$2/config.py" && test -s "$3" || {
        echo '请检查 AISBench 客户端和 v3 数据集路径' >&2
        exit 1
    }
    bash scripts/bench_store_hit50.sh --check-dataset "$3"
fi
if curl --noproxy '*' -s --max-time 2 http://127.0.0.1:8811/health >/dev/null; then
    echo '8811 已有 HTTP 服务，本次未启动或停止任何服务。' >&2
    exit 1
fi
python -m kvcompass_ascend.installation --source-root "$PWD" --quiet
export no_proxy="localhost,127.0.0.1,.huawei.com"
export NO_PROXY="$no_proxy"
export MODEL_PATH=/softwarePlatform/models_directory/Qwen3.8-9B-Distill
# The matrix passes a private per-trial config. The original v3 default is unchanged.
export MMC_LOCAL_CONFIG_PATH="${KVCOMPASS_TRIAL_MMC_LOCAL:-/usr/local/memcache_hybrid/latest/config/mmc-local.conf}"
export MMC_META_CONFIG_PATH="${KVCOMPASS_TRIAL_MMC_META:-/usr/local/memcache_hybrid/latest/config/mmc-meta.conf}"
export SERVED_MODEL_NAME=qwen3.8 DP_SIZE=4 TP_SIZE=2
export DEVICE_IDS=0,1,2,3,4,5,6,7 PYTHONHASHSEED=0
export MAX_MODEL_LEN=262144 MAX_NUM_BATCHED_TOKENS=4096 MAX_NUM_SEQS=128
export GPU_MEMORY_UTILIZATION=0.9 EXECUTION_MODE=graph
export COMPILATION_CONFIG='{"cudagraph_capture_sizes":[1,4,8,12,16,24,32,48,56,64,72,84,96,108,112,128,160,172,196,200,212,232,272,288,312,328,344,360,384,400,416,432,448,480,512],"cudagraph_mode":"FULL_DECODE_ONLY"}'
export SPECULATIVE_CONFIG='{"method":"mtp","num_speculative_tokens":3,"enforce_eager":true}'
unset VLLM_PLUGINS KV_TRANSFER_CONFIG KVCOMPASS_INPROCESS_MODE KVCOMPASS_INPROCESS_CONFIG \
  KVCOMPASS_INPROCESS_LOG KVCOMPASS_INPROCESS_STATUS KVCOMPASS_ACTIVE_DISABLE_FILE \
  KVCOMPASS_RECOVERY_REQUEST_FILE KVCOMPASS_KV_EVENTS_CONFIG
unset KVCOMPASS_STORE_MEDIA_MODE KVCOMPASS_STORE_MEDIA_SHA256
export KVCOMPASS_STORE_ROUTING=adaptive
export KVCOMPASS_STORE_REFERENCE_LOG="$WORK/bootstrap/vllm.log"
export CFG="$WORK/active.json"
python scripts/store_reference.py --reference "$KVCOMPASS_STORE_REFERENCE_LOG" \
  --config "$CFG" --check-env
if (( ${#media[@]} )); then
    python scripts/store_media_check.py prepare --run "$RUN" "${media[@]}" "${arm[@]}"
fi
printf '%s\n' "$COMMIT" > "$RUN/commit.txt"
echo "RUN=$RUN"
setsid python scripts/serve_store_tiers.py active --config "$CFG" --run "$RUN" \
  "${media[@]}" "${arm[@]}" </dev/null >"$RUN/$log" 2>&1 &
service_pid=$!
echo "$service_pid" >"$RUN/service.pid"
if (( stop_after || foreground )); then
    # Only signal this shell's own live job. Do not trust an old pid file or
    # kill processes by name/port. A failed trial must also release its server.
    stop_trial_server() {
        local exit_code=$? j
        trap - EXIT
        if jobs -pr | grep -Fxq "$service_pid"; then
            kill -TERM "$service_pid" 2>/dev/null || true
            for ((j=0; j<180; j++)); do
                if ! kill -0 "$service_pid" 2>/dev/null; then break; fi
                sleep 1
            done
            if kill -0 "$service_pid" 2>/dev/null; then
                echo "本轮服务仍在退出，请保留现场并暂停切换池配置。RUN=$RUN" >&2
                exit 1
            fi
            wait "$service_pid" 2>/dev/null || true
        fi
        if curl --noproxy '*' -s --max-time 2 http://127.0.0.1:8811/health >/dev/null; then
            echo "8811 仍有服务，请暂停切换池配置。" >&2
            exit 1
        fi
        # An asynchronous store error can arrive after the live summary.
        # A late fault must also prevent the next arm from being started.
        if (( stop_after && exit_code == 0 )) && ! python scripts/store_transport.py --log "$RUN/$log" >"$RUN/transport-final.txt"; then
            echo 1 >"$RUN/trial.exit"
            if [[ -f "$RUN/evidence.tgz" ]]; then
                mv "$RUN/evidence.tgz" "$RUN/evidence-before-stop.tgz"
            fi
            mv "$RUN/summary.txt" "$RUN/summary-before-stop.txt"
            {
                echo "【本轮无效】停服后传输日志复核失败，暂停后续压测。"
                cat "$RUN/transport-final.txt"
            } | tee "$RUN/summary.txt" >&2
            exit 1
        fi
        exit "$exit_code"
    }
    trap stop_trial_server EXIT
fi
for ((i=0;i<1500;i++)); do
  kill -0 "$(cat "$RUN/service.pid")" || { tail -60 "$RUN/$log"; exit 1; }
  if curl --noproxy '*' -fs --max-time 2 http://127.0.0.1:8811/health >/dev/null; then break; fi
  sleep 1
done
if (( ${#arm[@]} )); then
    python scripts/store_media_check.py verify --run "$RUN" --offonly
else
    python scripts/check_store_service.py --config "$CFG" --run "$RUN" \
      --expect-routing adaptive --before-benchmark
fi
curl --noproxy '*' -fsS http://127.0.0.1:8811/health
curl --noproxy '*' -fsS http://127.0.0.1:8811/v1/models
if (( ! ${#arm[@]} )); then cat "$RUN/execution-verified.json"; fi
echo
if [[ $# == 3 ]]; then
    bash scripts/bench_store_hit50.sh "${arm[@]}" "$RUN" "$2" "$3"
fi
if (( foreground )); then
    wait "$service_pid"
fi
