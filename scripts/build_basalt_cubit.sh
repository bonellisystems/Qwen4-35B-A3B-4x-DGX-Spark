#!/usr/bin/env bash
# Build native Arm64 sm_121 Basalt for NVIDIA DGX Spark (GB10, 273 GB/s),
# applying our lossless GB10 DP=1 kernel patch (patches/basalt-gb10-dp1-opt.patch)
# and selective cubit v6 SM121a SASS optimization.
#
# Complete cubit v6 TU policy on sm_121a:
#   - All CUDA TUs compiled with cubit v6 strict -T (0 excluded TUs; QMMA/OMMA :S08,
#     IMMA :S08 with 26-cycle RAW guard + IMMA_STRIP_NOP=0 + IMMA_SHADOW=0,
#     HMMA :S09 with 29-cycle RAW guard + HMMA_STRIP_NOP=0 + HMMA_SHADOW=0,
#     opt-in Pass 3C=0).
set -euo pipefail

ALLOW_STOCK_FALLBACK="${ALLOW_STOCK_FALLBACK:-0}"
for arg in "$@"; do
  case "$arg" in
    --allow-stock-fallback) ALLOW_STOCK_FALLBACK=1 ;;
    *) echo "Unknown argument: $arg" >&2; exit 1 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH_FILE="${PATCH_FILE:-$SCRIPT_DIR/../patches/basalt-gb10-dp1-opt.patch}"
BASALT_DIR="${BASALT_DIR:-$HOME/qwen4/basalt}"
BASALT_BASE_COMMIT="${BASALT_BASE_COMMIT:-ed381d20abdf0fc5a2edab29a1495b9e787f38e5}"
if [ -z "${CUBIT_NVCC:-}" ]; then
  for cand in "$HOME/cubit/bin/nvcc" "$HOME/cuda-cubit/bin/nvcc"; do
    if [ -x "$cand" ]; then
      CUBIT_NVCC="$cand"
      break
    fi
  done
fi
CUBIT_NVCC="${CUBIT_NVCC:-}"
STOCK_NVCC="${STOCK_NVCC:-/usr/local/cuda/bin/nvcc}"
BUILD_TESTING="${BUILD_TESTING:-ON}"
PARITY_TARGETS="${PARITY_TARGETS:-moe_ffn_parity qsa_dec_fused_parity mid_chain_parity q80_vhead_parity qsa_dec_attn_parity qsa_seg_parity qsa_verify_attn_parity qsa_prompt_attn_parity i8_gemm_epilogue_test gdn_chunk_parity bf16_gemv_parity q8_gemm_test prefill_fp4_test prefill_hc_up_mix_test q8_moe_prefill_test}"
JOBS="${JOBS:-12}"

if [ ! -d "$BASALT_DIR" ]; then
  git clone https://github.com/jesdga95/basalt.git "$BASALT_DIR"
  git -C "$BASALT_DIR" checkout "$BASALT_BASE_COMMIT"
fi
cd "$BASALT_DIR"

if [ -f "$PATCH_FILE" ]; then
  if git apply --reverse --check "$PATCH_FILE" 2>/dev/null; then
    echo "=== Lossless GB10 DP=1 patch already applied ==="
  elif git apply --check "$PATCH_FILE" 2>/dev/null; then
    echo "=== Applying lossless GB10 DP=1 patch ($PATCH_FILE) ==="
    git apply "$PATCH_FILE"
  else
    echo "[WARN] Patch $PATCH_FILE does not apply cleanly to current HEAD ($(git rev-parse --short HEAD))." >&2
    echo "       Checkout base commit $BASALT_BASE_COMMIT or resolve manually." >&2
    exit 1
  fi
fi

echo "=== 1. Building stock-ptxas native Arm64 sm_121 Basalt (with GB10 DP=1 patch) ==="
mkdir -p build/bin
CUDACXX="$STOCK_NVCC" \
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=121 \
  -DBASALT_MODELS=qwen4exp \
  -DBUILD_TESTING="$BUILD_TESTING" \
  -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="$BASALT_DIR/build/bin"
TEST_TARGETS=""
if [ "$BUILD_TESTING" = "ON" ]; then
  TEST_TARGETS="$PARITY_TARGETS"
fi
cmake --build build --target basalt basalt-bench basalt-probe basalt-vision $TEST_TARGETS -j "$JOBS"
[ -f bin/basalt ] && cp bin/basalt build/bin/basalt
[ -f bin/basalt-bench ] && cp bin/basalt-bench build/bin/basalt-bench
cp build/bin/basalt bin/basalt.dp1_ptxas

if [ -n "$CUBIT_NVCC" ] && [ -x "$CUBIT_NVCC" ]; then
  echo "=== 2. Building cubit v6 SM121a SASS-optimized Basalt (QMMA/OMMA=8, IMMA=8, HMMA=9, PASS3C=0) ==="
  export CUBIT_OPT_FILTER="${CUBIT_OPT_FILTER:-}"
  export CUBIT_OPT_MMA_STALL="${CUBIT_OPT_MMA_STALL:-8}"
  export CUBIT_OPT_HMMA_STALL="${CUBIT_OPT_HMMA_STALL:-9}"
  export CUBIT_OPT_HMMA_STRIP_NOP="${CUBIT_OPT_HMMA_STRIP_NOP:-0}"
  export CUBIT_OPT_HMMA_SHADOW="${CUBIT_OPT_HMMA_SHADOW:-0}"
  export CUBIT_OPT_IMMA_STALL="${CUBIT_OPT_IMMA_STALL:-8}"
  export CUBIT_OPT_IMMA_STRIP_NOP="${CUBIT_OPT_IMMA_STRIP_NOP:-0}"
  export CUBIT_OPT_IMMA_SHADOW="${CUBIT_OPT_IMMA_SHADOW:-0}"
  export CUBIT_OPT_ELIM_PLOP3="${CUBIT_OPT_ELIM_PLOP3:-0}"
  export CUBIT_OPT_PASS3C="${CUBIT_OPT_PASS3C:-0}"
  CUBIT_ENV_STR="CUBIT_NVCC=$CUBIT_NVCC|FILTER=$CUBIT_OPT_FILTER|MMA=$CUBIT_OPT_MMA_STALL|HMMA=$CUBIT_OPT_HMMA_STALL|HMMA_NOP=$CUBIT_OPT_HMMA_STRIP_NOP|HMMA_SHD=$CUBIT_OPT_HMMA_SHADOW|IMMA=$CUBIT_OPT_IMMA_STALL|IMMA_NOP=$CUBIT_OPT_IMMA_STRIP_NOP|IMMA_SHD=$CUBIT_OPT_IMMA_SHADOW|PLOP3=$CUBIT_OPT_ELIM_PLOP3|PASS3C=$CUBIT_OPT_PASS3C"
  mkdir -p build-cubit/bin
  if [ -d build-cubit/CMakeFiles ]; then
    if [ ! -f build-cubit/.cubit_env.stamp ] || [ "$(cat build-cubit/.cubit_env.stamp)" != "$CUBIT_ENV_STR" ]; then
      echo "CUBIT_OPT_* or CUBIT_NVCC changed; invalidating build-cubit CUDA objects..."
      find build-cubit/CMakeFiles -name "*.cu.o" -delete
    fi
  fi
  CUDACXX="$CUBIT_NVCC" \
  cmake -S . -B build-cubit \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=121 \
    -DBASALT_MODELS=qwen4exp \
    -DBUILD_TESTING="$BUILD_TESTING" \
    -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="$BASALT_DIR/build-cubit/bin"
  CUDACXX="$CUBIT_NVCC" \
  cmake --build build-cubit --target basalt basalt-bench $TEST_TARGETS -j "$JOBS"
  printf '%s\n' "$CUBIT_ENV_STR" > build-cubit/.cubit_env.stamp
  [ -f bin/basalt ] && cp bin/basalt build-cubit/bin/basalt
  [ -f bin/basalt-bench ] && cp bin/basalt-bench build-cubit/bin/basalt-bench
  cp build-cubit/bin/basalt bin/basalt.spark_dp1_opt
  cp build-cubit/bin/basalt bin/basalt.cubit_v2
  echo "Built: $BASALT_DIR/bin/basalt.spark_dp1_opt (GB10 DP=1 lossless decode+prefill patch + cubit v6 full-TU)"
elif [ "$ALLOW_STOCK_FALLBACK" = "1" ]; then
  echo "[WARN] cubit nvcc not found; --allow-stock-fallback enabled, copying stock build to bin/basalt.spark_dp1_opt" >&2
  cp build/bin/basalt bin/basalt.spark_dp1_opt
  cp build/bin/basalt bin/basalt.cubit_v2
else
  echo "[ERROR] cubit nvcc wrapper not found (checked CUBIT_NVCC='$CUBIT_NVCC', ~/cubit/bin/nvcc, ~/cuda-cubit/bin/nvcc). Set CUBIT_NVCC or pass --allow-stock-fallback." >&2
  exit 1
fi
