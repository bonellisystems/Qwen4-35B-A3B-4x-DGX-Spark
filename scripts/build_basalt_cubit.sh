#!/usr/bin/env bash
# Build native Arm64 sm_121 Basalt for NVIDIA DGX Spark (GB10, 273 GB/s),
# applying our lossless GB10 DP=1 kernel patch (patches/basalt-gb10-dp1-opt.patch)
# and selective cubit v5 SM121a SASS optimization.
#
# Complete cubit v5 TU bisect on sm_121a:
#   - All remaining CUDA TUs compiled with cubit v5 strict -T (including q8_mma.cu.o, hc_fp8_mix.cu.o, and window_gemm_nvfp4.cu.o)
#   - 5 CUDA TUs kept on stock ptxas for bit-exact speculative invariance (0.000000 spec2 == dflash2) & FP64 QSA oracle parity:
#       * window_gemm_f8.cu.o   (fails cubit v5)
#       * moe_tile.cu.o         (hybrid 1D Hardware TMA Bulk + CW=8 TmaCfg; stock ptxas guarantees 0.000000 invariance)
#       * dense_sk.cu.o         (bit-exact warp-shuffle reduction; stock ptxas guarantees 0.000000 vs stock)
#       * fp8_gemm.cu.o         (FP8 TMA GEMM; stock ptxas avoids SM121 TMA SASS reordering on T=2..8 verify)
#       * qsa_prompt_union.cu.o (zero-spill UQ=16 QSA union attention; cubit v5 corrupts fp16 bf16+gate+rowq to max_err=0.496 vs ptxas 0.00096)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH_FILE="${PATCH_FILE:-$SCRIPT_DIR/../patches/basalt-gb10-dp1-opt.patch}"
BASALT_DIR="${BASALT_DIR:-$HOME/qwen4/basalt}"
BASALT_BASE_COMMIT="${BASALT_BASE_COMMIT:-ed381d20abdf0fc5a2edab29a1495b9e787f38e5}"
CUBIT_NVCC="${CUBIT_NVCC:-$HOME/w13/cuda-cubit/bin/nvcc}"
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
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=121 \
  -DBASALT_MODELS=qwen4exp \
  -DBUILD_TESTING=OFF
cmake --build build --target basalt basalt-bench basalt-probe basalt-vision -j "$JOBS"
cp bin/basalt bin/basalt.dp1_ptxas

if [ -x "$CUBIT_NVCC" ]; then
  echo "=== 2. Building selective cubit v5 SM121a SASS-optimized Basalt ==="
  CUDACXX="$CUBIT_NVCC" \
  CUBIT_OPT_FILTER="" \
  CUBIT_OPT_MMA_STALL=8 \
  CUBIT_OPT_ELIM_PLOP3=0 \
  cmake -S . -B build-cubit \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=121 \
    -DBASALT_MODELS=qwen4exp \
    -DBUILD_TESTING=OFF
  CUDACXX="$CUBIT_NVCC" \
  CUBIT_OPT_FILTER="" \
  CUBIT_OPT_MMA_STALL=8 \
  CUBIT_OPT_ELIM_PLOP3=0 \
  cmake --build build-cubit --target basalt -j "$JOBS"

  # Keep stock ptxas for the 5 TUs that require it (window_gemm_f8, moe_tile, dense_sk, fp8_gemm, qsa_prompt_union);
  # keep cubit v5 strict -T for all remaining CUDA TUs (including q8_mma, hc_fp8_mix & window_gemm_nvfp4).
  for rel in \
    CMakeFiles/window_gemm.dir/src/kernels/cuda/window_gemm_f8.cu.o \
    CMakeFiles/kernels_tile.dir/src/kernels/cuda/moe_tile.cu.o \
    CMakeFiles/model_qwen4exp_kernels.dir/src/models/qwen4exp/kernels/dense_sk.cu.o \
    CMakeFiles/fp8_tma.dir/src/kernels/cuda/fp8_gemm.cu.o \
    CMakeFiles/model_qwen4exp_kernels.dir/src/models/qwen4exp/kernels/qsa_prompt_union.cu.o
  do
    cp "build/$rel" "build-cubit/$rel"
    touch "build-cubit/$rel"
  done
  cmake --build build-cubit --target basalt basalt-bench -j "$JOBS"
  cp bin/basalt bin/basalt.spark_dp1_opt
  cp bin/basalt bin/basalt.cubit_v2
  echo "Built: $BASALT_DIR/bin/basalt.spark_dp1_opt (GB10 DP=1 lossless decode+prefill patch + cubit v5 + 5 stock ptxas TUs)"
else
  cp bin/basalt.dp1_ptxas bin/basalt.spark_dp1_opt
  cp bin/basalt.dp1_ptxas bin/basalt.cubit_v2
  echo "cubit wrapper not found at $CUBIT_NVCC; using stock-ptxas patched binary at bin/basalt.spark_dp1_opt"
fi
