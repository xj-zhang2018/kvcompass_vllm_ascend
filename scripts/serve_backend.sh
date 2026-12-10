#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p logs results
MODEL_PATH="${MODEL_PATH:-/softwarePlatform/models_directory/qwen3.5-9b/}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3.8}"
DP_SIZE="${DP_SIZE:-4}"
TP_SIZE="${TP_SIZE:-2}"
DEVICE_IDS="${DEVICE_IDS:-0,1,2,3,4,5,6,7}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-128}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.9}"
# Retired component settings must not propagate into this standalone service.
for retired_name in "${!KVCOMPASS_OSCAR_@}" "${!OSCAR_@}"; do
    [[ -z "$retired_name" ]] || unset "$retired_name"
done
if [[ -v VLLM_PLUGINS ]]; then
    IFS=',' read -r -a requested_plugins <<< "$VLLM_PLUGINS"
    current_plugins=()
    for plugin in "${requested_plugins[@]}"; do
        [[ "$plugin" == kvcompass_oscar ]] || current_plugins+=("$plugin")
    done
    export VLLM_PLUGINS="$(IFS=','; echo "${current_plugins[*]}")"
fi
python -m kvcompass_ascend.installation --quiet
export KVCOMPASS_ENGINE_STATE_ENABLED="${KVCOMPASS_ENGINE_STATE_ENABLED:-1}"
export KVCOMPASS_ENGINE_STATE_BASE_PORT="${KVCOMPASS_ENGINE_STATE_BASE_PORT:-7557}"
case "$KVCOMPASS_ENGINE_STATE_ENABLED" in
    0|1) ;;
    *) echo "KVCOMPASS_ENGINE_STATE_ENABLED must be 0/1" >&2; exit 1 ;;
esac
if ! [[ "$KVCOMPASS_ENGINE_STATE_BASE_PORT" =~ ^[1-9][0-9]{0,4}$ ]] ||
   (( KVCOMPASS_ENGINE_STATE_BASE_PORT > 65520 )); then
    echo "KVCOMPASS_ENGINE_STATE_BASE_PORT must be in 1..65520" >&2; exit 1
fi
case "${KVCOMPASS_BATCH_PROFILE:-0}" in
    0) ;;
    1)
        [[ -n "${KVCOMPASS_NPU_PROFILE_DIR:-}" ]] || {
            echo "KVCOMPASS_BATCH_PROFILE requires KVCOMPASS_NPU_PROFILE_DIR" >&2; exit 1;
        }
        if [[ -v VLLM_PLUGINS && ",$VLLM_PLUGINS," != *,kvcompass_batch_profile,* ]]; then
            export VLLM_PLUGINS="${VLLM_PLUGINS:+$VLLM_PLUGINS,}kvcompass_batch_profile"
        fi ;;
    *) echo "KVCOMPASS_BATCH_PROFILE must be 0/1" >&2; exit 1 ;;
esac
if [[ -n "${NUM_GPU_BLOCKS_OVERRIDE:-}" ]] && ! [[ "$NUM_GPU_BLOCKS_OVERRIDE" =~ ^[1-9][0-9]*$ ]]; then
    echo "NUM_GPU_BLOCKS_OVERRIDE must be a positive integer or unset" >&2
    exit 1
fi
case "${KVCOMPASS_ACTIVE_PASSTHROUGH:-0}" in
    0) ;;
    1) [[ "${KVCOMPASS_INPROCESS_MODE:-off}" == active ]] || {
        echo "KVCOMPASS_ACTIVE_PASSTHROUGH=1 requires active mode" >&2; exit 1;
    } ;;
    *) echo "KVCOMPASS_ACTIVE_PASSTHROUGH must be 0 or 1" >&2; exit 1 ;;
esac
if ! [[ "${KVCOMPASS_PREFIX_AUDIT_ALIGNMENT:-0}" =~ ^(0|[1-9][0-9]*)$ ]] ||
   [[ "${KVCOMPASS_PREFIX_AUDIT_ALIGNMENT:-0}" != 0 && "${KVCOMPASS_ACTIVE_PASSTHROUGH:-0}" != 1 ]]; then
    echo "KVCOMPASS_PREFIX_AUDIT_ALIGNMENT must be nonnegative; nonzero requires active passthrough" >&2
    exit 1
fi
case "${KVCOMPASS_PREFIX_LEARNING:-off}" in
    off) [[ "${KVCOMPASS_PREFIX_LEARNING_ALIGNMENT:-0}" == 0 ]] || {
        echo "Prefix learning alignment requires observe/active mode" >&2; exit 1;
    } ;;
    observe|active)
        [[ "${KVCOMPASS_INPROCESS_MODE:-off}" == active &&
           "${KVCOMPASS_ACTIVE_PASSTHROUGH:-0}" == 0 &&
           "${KVCOMPASS_PREFIX_AUDIT_ALIGNMENT:-0}" == 0 &&
           "${KVCOMPASS_PREFIX_LEARNING_ALIGNMENT:-0}" =~ ^[1-9][0-9]*$ ]] || {
            echo "Prefix learning requires active mode, passthrough/audit off and positive alignment" >&2
            exit 1
        } ;;
    *) echo "KVCOMPASS_PREFIX_LEARNING must be off/observe/active" >&2; exit 1 ;;
esac
if ! [[ "$DP_SIZE" =~ ^[1-9][0-9]*$ && "$TP_SIZE" =~ ^[1-9][0-9]*$ && "$DEVICE_IDS" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "DP_SIZE/TP_SIZE must be positive integers; DEVICE_IDS must be comma-separated integers" >&2
    exit 1
fi
IFS=',' read -r -a devices <<< "$DEVICE_IDS"
if (( DP_SIZE > 16 || DP_SIZE * TP_SIZE != ${#devices[@]} )); then
    echo "Single-host DP_SIZE * TP_SIZE must equal the number of DEVICE_IDS, with DP_SIZE <= 16" >&2
    exit 1
fi
# Preserve the validated launch topology before vLLM creates replica-local parallel configs.
export KVCOMPASS_GLOBAL_DP_SIZE="$DP_SIZE"
declare -A used_devices=()
for device in "${devices[@]}"; do
    if [[ -v "used_devices[$device]" ]]; then
        echo "DEVICE_IDS must be unique" >&2
        exit 1
    fi
    used_devices[$device]=1
done
EXECUTION_MODE="${EXECUTION_MODE:-graph}"
KVCOMPASS_OBSERVE_EVENTS="${KVCOMPASS_OBSERVE_EVENTS:-1}"
case "$KVCOMPASS_OBSERVE_EVENTS" in
    0|1) ;;
    *) echo "KVCOMPASS_OBSERVE_EVENTS must be 0 or 1" >&2; exit 1 ;;
esac
case "${KVCOMPASS_CACHE_REPLACEMENT:-native}" in
    native|reuse_priority) ;;
    *) echo "KVCOMPASS_CACHE_REPLACEMENT must be native or reuse_priority" >&2; exit 1 ;;
esac
protected_fraction="${KVCOMPASS_CACHE_PROTECTED_FRACTION:-0.2}"
if ! [[ "$protected_fraction" =~ ^0?\.([0-4][0-9]*|50*)$ ]] || [[ "$protected_fraction" =~ ^0?\.0+$ ]]; then
    echo "KVCOMPASS_CACHE_PROTECTED_FRACTION must be a decimal in (0, 0.5]" >&2
    exit 1
fi
if [[ "$KVCOMPASS_OBSERVE_EVENTS" == 0 && "${KVCOMPASS_CACHE_REPLACEMENT:-native}" != native ]]; then
    echo "Cache replacement candidate requires KVCOMPASS_OBSERVE_EVENTS=1" >&2
    exit 1
fi
case "${KVCOMPASS_HYBRID_RETENTION:-observe}" in
    observe|semantic|resolved) ;;
    *) echo "KVCOMPASS_HYBRID_RETENTION must be observe, semantic or resolved" >&2; exit 1 ;;
esac
if [[ -n "${PREFIX_CACHE_RETENTION_INTERVAL:-}" ]] &&
   ! [[ "$PREFIX_CACHE_RETENTION_INTERVAL" =~ ^(0|[1-9][0-9]*)$ ]]; then
    echo "PREFIX_CACHE_RETENTION_INTERVAL must be a nonnegative integer or unset" >&2; exit 1
fi
if [[ "${KVCOMPASS_HYBRID_RETENTION:-observe}" == resolved &&
      ( "${PREFIX_CACHE_RETENTION_INTERVAL:-0}" == 0 || "$KVCOMPASS_OBSERVE_EVENTS" != 1 ||
        "${KVCOMPASS_PREFIX_LEARNING:-off}" != off || "${KVCOMPASS_CACHE_REPLACEMENT:-native}" != native ) ]]; then
    echo "Resolved periodic experiment requires an explicit positive interval, observation and no other candidates" >&2
    exit 1
fi
for trace_flag in "${KVCOMPASS_TRACE_CACHE_LOOKUPS:-0}" "${KVCOMPASS_TRACE_CACHE_GROUPS:-0}" "${KVCOMPASS_TRACE_CHECKPOINTS:-0}"; do
    [[ "$trace_flag" == 0 || "$trace_flag" == 1 ]] || { echo "Cache trace flags must be 0 or 1" >&2; exit 1; }
done
if [[ "${KVCOMPASS_TRACE_CACHE_GROUPS:-0}" == 1 && "${KVCOMPASS_TRACE_CACHE_LOOKUPS:-0}" != 1 ]]; then
    echo "Group tracing requires KVCOMPASS_TRACE_CACHE_LOOKUPS=1" >&2
    exit 1
fi
if [[ "$KVCOMPASS_OBSERVE_EVENTS" == 0 && ( "${KVCOMPASS_HYBRID_RETENTION:-observe}" != observe || "${KVCOMPASS_TRACE_CACHE_LOOKUPS:-0}" == 1 || "${KVCOMPASS_TRACE_CHECKPOINTS:-0}" == 1 ) ]]; then
    echo "Retention bridge/cache tracing requires the inspection scheduler (KVCOMPASS_OBSERVE_EVENTS=1)" >&2
    exit 1
fi
if [[ "$KVCOMPASS_OBSERVE_EVENTS" == 0 && "${KVCOMPASS_INPROCESS_MODE:-off}" != off ]]; then
    echo "shadow/active requires event observation; A0 must use mode=off" >&2
    exit 1
fi
help_text="$(vllm serve --help=all)"
for option in --kv-events-config --enable-prompt-tokens-details --mamba-cache-mode --scheduler-cls; do
    if ! [[ "$help_text" == *"$option"* ]]; then
        echo "Installed vLLM lacks required option: $option" >&2
        exit 1
    fi
done
execution=()
case "$EXECUTION_MODE" in
    graph)
        if [[ -n "${COMPILATION_CONFIG:-}" ]]; then
            execution+=(--compilation-config "$COMPILATION_CONFIG")
        else
            execution+=(--compilation-config '{"cudagraph_capture_sizes":[1,4,8,12,16,24,32,48,56,64,72,84,96,108,112,128],"cudagraph_mode":"FULL_DECODE_ONLY"}')
        fi ;;
    eager) execution+=(--enforce-eager) ;;
    *) echo "EXECUTION_MODE must be graph or eager" >&2; exit 1 ;;
esac
cmd=(vllm serve "$MODEL_PATH"
    --served-model-name "$SERVED_MODEL_NAME" --host "${KVCOMPASS_API_HOST:-0.0.0.0}" --port 8811
    --api-server-count 1 --distributed-executor-backend mp
    --data-parallel-size "$DP_SIZE" --data-parallel-size-local "$DP_SIZE" --tensor-parallel-size "$TP_SIZE"
    --max-model-len "$MAX_MODEL_LEN"
    --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" --max-num-seqs "$MAX_NUM_SEQS"
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
    --enable-prefix-caching --mamba-cache-mode align
    --enable-prompt-tokens-details
    --generation-config vllm --trust-remote-code --async-scheduling)
cmd+=("${execution[@]}")
if [[ "$help_text" == *"--device-ids"* ]]; then
    cmd+=(--device-ids "$DEVICE_IDS")
else
    # v0.23 slices the Ascend device environment when it starts each local DP rank.
    export ASCEND_RT_VISIBLE_DEVICES="$DEVICE_IDS"
fi
if [[ -n "${PREFIX_CACHE_RETENTION_INTERVAL:-}" ]]; then
    [[ "$help_text" == *"--prefix-cache-retention-interval"* ]] || {
        echo "Installed vLLM lacks --prefix-cache-retention-interval" >&2; exit 1;
    }
    cmd+=(--prefix-cache-retention-interval "$PREFIX_CACHE_RETENTION_INTERVAL")
fi
if [[ -n "${NUM_GPU_BLOCKS_OVERRIDE:-}" ]]; then
    [[ "$help_text" == *"--num-gpu-blocks-override"* ]] || {
        echo "Installed vLLM lacks --num-gpu-blocks-override" >&2; exit 1;
    }
    cmd+=(--num-gpu-blocks-override "$NUM_GPU_BLOCKS_OVERRIDE")
fi
if [[ -n "${QUANTIZATION:-}" ]]; then
    if ! [[ "$help_text" == *"--quantization"* ]]; then
        echo "Installed vLLM lacks --quantization" >&2
        exit 1
    fi
    cmd+=(--quantization "$QUANTIZATION")
fi
if [[ "$KVCOMPASS_OBSERVE_EVENTS" == 1 ]]; then
    default_events='{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:5557","replay_endpoint":"tcp://*:6557","topic":"kvcompass","buffer_steps":10000}'
    cmd+=(--scheduler-cls kvcompass_ascend.diagnostics.InspectAsyncScheduler
        --kv-events-config "${KVCOMPASS_KV_EVENTS_CONFIG:-$default_events}")
fi
if [[ -n "${KVCOMPASS_NPU_PROFILE_DIR:-}" ]]; then
    [[ "$help_text" == *"--profiler-config"* ]] || {
        echo "Installed vLLM lacks --profiler-config" >&2; exit 1;
    }
    export KVCOMPASS_NPU_PROFILE_DIR
    profiler_config="$(python -c 'import json, os; print(json.dumps({"profiler":"torch", "torch_profiler_dir":os.environ["KVCOMPASS_NPU_PROFILE_DIR"], "torch_profiler_with_stack":False}))')"
    cmd+=(--profiler-config "$profiler_config")
fi
# Foreground by design: launch under the user's existing supervisor/nohup.
if [[ -n "${KV_TRANSFER_CONFIG:-}" ]]; then
    cmd+=(--kv-transfer-config "$KV_TRANSFER_CONFIG")
fi
if [[ -n "${SPECULATIVE_CONFIG:-}" ]]; then
    cmd+=(--speculative-config "$SPECULATIVE_CONFIG")
fi
exec "${cmd[@]}" "$@"
