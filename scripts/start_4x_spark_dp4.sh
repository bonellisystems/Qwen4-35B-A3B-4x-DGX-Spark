#!/usr/bin/env bash
# Start 4x NVIDIA DGX Spark DP=4 cluster (1,092 GB/s aggregate, 512 GB unified memory)
# over switchless dual-200G ConnectX-7 + Prefix-Aware Router (d=1, -loop, -max).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${SPARK_ENV:-$HOME/qwen4/spark_4x.env}"
# shellcheck source=/dev/null
[ -f "$ENV_FILE" ] && source "$ENV_FILE" || source "$SCRIPT_DIR/../configs/spark_4x.env.example"

# GB10 clock-latch safety warning
if [ -f /etc/chrony/chrony.conf ] && grep -Eq '^[[:space:]]*rtcsync([[:space:]]|$)' /etc/chrony/chrony.conf; then
  echo "[WARN] /etc/chrony/chrony.conf has active 'rtcsync' — GB10 GPUs can latch at 611MHz/12.5W." >&2
fi

"$SCRIPT_DIR/stop_4x_spark.sh"
mkdir -p "$HOME/qwen4/state/traces" "$HOME/qwen4/logs"

BACKENDS=()
for idx in "${!SPARK_HOSTS[@]}"; do
  host="${SPARK_HOSTS[$idx]}"
  bind="${SPARK_BIND_IPS[$idx]}"
  url="http://${bind}:${WORKER_PORT}"
  BACKENDS+=("$url")

  cmd="mkdir -p \$HOME/qwen4/logs && cd \"\$(dirname \"\$(dirname '${BASALT_BIN}')\")\" && \
    setsid -f '${BASALT_BIN}' serve '${MODEL_PACK}' \
      --host '${bind}' --port '${WORKER_PORT}' \
      --max-context '${MAX_CONTEXT}' --max-running '${MAX_RUNNING}' \
      --kv '${KV_DTYPE}' --ple-io ram --mmap-experts \
      --drafter dflash2 --vram-reserve-mib '${VRAM_RESERVE_MIB}' \
      --prefill '${PREFILL_CHUNK}' --vision dynamic --allowed-host '*' \
      > \$HOME/qwen4/logs/basalt_dp4.log 2>&1 < /dev/null"
  if [ "$idx" -eq 0 ]; then
    bash -c "$cmd"
  else
    ssh -n "$host" "$cmd"
  fi
  echo "Launched worker $host -> $url"
done

for u in "${BACKENDS[@]}"; do
  for i in $(seq 1 60); do
    curl -sf "${u}/health" >/dev/null && break
    sleep 1
  done
  curl -sf "${u}/health" >/dev/null
  echo "  READY: $u"
done

JOINED="$(IFS=,; echo "${BACKENDS[*]}")"
setsid -f "$PYTHON_BIN" "$REPO_DIR/router/qwen4_router.py" \
  --host "$ROUTER_HOST" --port "$ROUTER_PORT" \
  --backends "$JOINED" \
  --trace-dir "$HOME/qwen4/state/traces" \
  --dream-state-dir "$HOME/qwen4/state" \
  > "$HOME/qwen4/logs/router.log" 2>&1 < /dev/null

sleep 1
echo "4x DGX Spark DP=4 Cluster READY at http://${ROUTER_HOST}:${ROUTER_PORT}"
echo "  d=1 (fast, zero-overhead)   : qwen4-35b-a3b"
echo "  d=2 (opt-in loop, 51/51)    : qwen4-35b-a3b-loop"
echo "  d=2 (max-IQ 102/102 = 100%) : qwen4-35b-a3b-max"
curl -sS "http://${ROUTER_HOST}:${ROUTER_PORT}/v1/cluster/status"
echo ""
