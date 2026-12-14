#!/usr/bin/env bash
# Single-host vLLM-Ascend 0.30. Never edit the installed MMC configuration.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# Vendor setup scripts can refer to previously unset shell variables.
source /usr/local/Ascend/cann/set_env.sh
# Local HBM also works on hosts without either MemCache package.
for setup in /usr/local/memfabric_hybrid/set_env.sh /usr/local/memcache_hybrid/set_env.sh; do
    if [[ -f "$setup" ]]; then source "$setup"; fi
done
set -euo pipefail
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONHASHSEED=0
run="${BUSINESS_ROOT:-$PWD/logs/business-quick}"
printf '工作目录 %s\n汇总文件 %s/report.txt\n' "$PWD" "$run"
exec python scripts/business_matrix.py --root "$run" "$@"
