#!/usr/bin/env bash
# Cleanly stop the router and all 4 Basalt DP=4 workers across the 4x DGX Spark cluster.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${SPARK_ENV:-$HOME/qwen4/spark_4x.env}"
# shellcheck source=/dev/null
[ -f "$ENV_FILE" ] && source "$ENV_FILE" || source "$SCRIPT_DIR/../configs/spark_4x.env.example"

pkill -f '[q]wen4_router\.py' 2>/dev/null || true
pkill -f '[q]wen4_router_cpp' 2>/dev/null || true
for idx in "${!SPARK_HOSTS[@]}"; do
  host="${SPARK_HOSTS[$idx]}"
  if [ "$idx" -eq 0 ]; then
    pkill -f '[b]asalt\.spark_dp1_opt' 2>/dev/null || true
    pkill -f '[b]asalt\.cubit_v2' 2>/dev/null || true
    pkill -f 'serve[/.]server' 2>/dev/null || true
  else
    ssh -n "$host" "pkill -f '[b]asalt\.spark_dp1_opt' 2>/dev/null || true; pkill -f '[b]asalt\.cubit_v2' 2>/dev/null || true; pkill -f 'serve[/.]server' 2>/dev/null || true"
  fi
done
sleep 0.5
echo "Stopped 4x DGX Spark DP=4 router and all 4 workers."
