#!/usr/bin/env bash
# Reproducible 4x DGX Spark vLLM TP=4 launcher over a switchless 400G ConnectX-7 RoCEv2 Ring.
# Uses Ray-free vLLM v1 --distributed-executor-backend mp + per-rank NCCL_GRAPH_FILE +
# NCCL_IB_SUBNET_AWARE_ROUTING=1 (30.8 us 4KB AllReduce across 4 Sparks).
#
# Required env:
#   MASTER_ADDR=<head_rendezvous_ip>  SPARK_HOSTS="spark1 spark2 spark3 spark4"
set -euo pipefail

MASTER_ADDR="${MASTER_ADDR:?Set MASTER_ADDR to head node IP reachable by all 4 Sparks}"
MASTER_PORT="${MASTER_PORT:-29530}"
SOCKET_IFNAME="${SOCKET_IFNAME:-enP7s7}"
MODEL_DIR="${MODEL_DIR:-$HOME/qwen4/models}"
IMAGE="${IMAGE:-vllm/vllm-openai:qwen4}"
HOSTS=(${SPARK_HOSTS:-spark1 spark2 spark3 spark4})

write_ring_graph() {
  local host=$1 rank=$2
  local xml="<graphs version=\"1\">
  <graph id=\"0\" pattern=\"4\" crossnic=\"1\" nchannels=\"4\" speedintra=\"12\" speedinter=\"12\" latencyinter=\"0\" typeintra=\"LOC\" typeinter=\"P2C\" samechannels=\"1\">
    <channel><net dev=\"1\"/><gpu dev=\"0\" rank=\"${rank}\"/><net dev=\"1\"/></channel>
    <channel><net dev=\"3\"/><gpu dev=\"0\" rank=\"${rank}\"/><net dev=\"3\"/></channel>
    <channel><net dev=\"1\"/><gpu dev=\"0\" rank=\"${rank}\"/><net dev=\"1\"/></channel>
    <channel><net dev=\"3\"/><gpu dev=\"0\" rank=\"${rank}\"/><net dev=\"3\"/></channel>
  </graph>
  <graph id=\"1\" pattern=\"3\" crossnic=\"1\" nchannels=\"4\" speedintra=\"12\" speedinter=\"12\" latencyinter=\"0\" typeintra=\"LOC\" typeinter=\"P2C\" samechannels=\"1\">
    <channel><net dev=\"1\"/><gpu dev=\"0\" rank=\"${rank}\"/><net dev=\"1\"/></channel>
    <channel><net dev=\"3\"/><gpu dev=\"0\" rank=\"${rank}\"/><net dev=\"3\"/></channel>
    <channel><net dev=\"1\"/><gpu dev=\"0\" rank=\"${rank}\"/><net dev=\"1\"/></channel>
    <channel><net dev=\"3\"/><gpu dev=\"0\" rank=\"${rank}\"/><net dev=\"3\"/></channel>
  </graph>
  <graph id=\"4\" pattern=\"6\" crossnic=\"0\" nchannels=\"0\" speedintra=\"0\" speedinter=\"0\" latencyinter=\"0\" typeintra=\"LOC\" typeinter=\"LOC\" samechannels=\"0\"/>
  <graph id=\"2\" pattern=\"3\" crossnic=\"0\" nchannels=\"0\" speedintra=\"0\" speedinter=\"0\" latencyinter=\"0\" typeintra=\"LOC\" typeinter=\"LOC\" samechannels=\"0\"/>
  <graph id=\"3\" pattern=\"5\" crossnic=\"0\" nchannels=\"0\" speedintra=\"0\" speedinter=\"0\" latencyinter=\"0\" typeintra=\"LOC\" typeinter=\"LOC\" samechannels=\"0\"/>
</graphs>"
  if [ "$rank" -eq 0 ]; then
    mkdir -p "$HOME/qwen4" && printf '%s\n' "$xml" > "$HOME/qwen4/nccl-graph-rank0.xml"
  else
    printf '%s\n' "$xml" | ssh "$host" "mkdir -p \$HOME/qwen4 && cat > \$HOME/qwen4/nccl-graph-rank${rank}.xml"
  fi
}

for r in 0 1 2 3; do
  write_ring_graph "${HOSTS[$r]}" "$r"
done

launch_rank() {
  local host=$1 rank=$2 extra=$3
  local cmd="docker rm -f qwen4-vllm-tp4 2>/dev/null || true; \
    mkdir -p \$HOME/.cache/vllm \$HOME/.cache/flashinfer && \
    docker run -d --name qwen4-vllm-tp4 \
      --gpus all --ipc=host --shm-size=16g --network=host \
      --cap-add IPC_LOCK --device=/dev/infiniband --ulimit memlock=-1 \
      -v '${MODEL_DIR}:/models:ro' \
      -v \$HOME/qwen4/nccl-graph-rank${rank}.xml:/nccl-graph.xml:ro \
      -v \$HOME/.cache/vllm:/root/.cache/vllm \
      -v \$HOME/.cache/flashinfer:/root/.cache/flashinfer \
      -e GLOO_SOCKET_IFNAME='${SOCKET_IFNAME}' \
      -e NCCL_SOCKET_IFNAME='${SOCKET_IFNAME}' \
      -e NCCL_IB_HCA=rocep1s0f0,rocep1s0f1,roceP2p1s0f0,roceP2p1s0f1 \
      -e NCCL_IB_GID_INDEX=3 \
      -e NCCL_ALGO=Ring \
      -e NCCL_IB_MERGE_NICS=0 \
      -e NCCL_GRAPH_FILE=/nccl-graph.xml \
      -e NCCL_IB_SUBNET_PREFIX_LEN=24 \
      -e NCCL_CROSS_NIC=1 \
      -e NCCL_IB_SUBNET_AWARE_ROUTING=1 \
      -e NCCL_P2P_DISABLE=1 \
      -e NCCL_SHM_DISABLE=1 \
      -e NCCL_MIN_NCHANNELS=4 \
      -e NCCL_MAX_NCHANNELS=4 \
      '${IMAGE}' \
      /models/qwen4-fp8 \
      --served-model-name qwen4-35b-a3b \
      --tensor-parallel-size 4 \
      --distributed-executor-backend mp \
      --nnodes 4 --node-rank ${rank} \
      --master-addr '${MASTER_ADDR}' --master-port '${MASTER_PORT}' \
      --trust-remote-code \
      --enable-prefix-caching \
      --max-model-len 262144 \
      --gpu-memory-utilization 0.80 \
      --kv-cache-dtype auto \
      --enable-auto-tool-choice \
      --tool-call-parser qwen4 \
      --reasoning-parser qwen4 \
      --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":3,\"index_share_for_mtp_iteration\":true}' \
      ${extra}"
  if [ "$rank" -eq 0 ]; then eval "$cmd"; else ssh -n "$host" "$cmd"; fi
}

launch_rank "${HOSTS[1]}" 1 "--headless"
launch_rank "${HOSTS[2]}" 2 "--headless"
launch_rank "${HOSTS[3]}" 3 "--headless"
launch_rank "${HOSTS[0]}" 0 "--host 127.0.0.1 --port 8090"
echo "Launched 4x DGX Spark vLLM TP=4 cluster; check http://127.0.0.1:8090/health"
