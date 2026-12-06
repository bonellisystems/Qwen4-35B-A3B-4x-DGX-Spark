#!/usr/bin/env bash
# Build native Arm64 sm_121 Basalt for DGX Spark (GB10), with optional cubit v5 SASS optimization.
# Excludes q8_mma.cu.o and window_gemm_{f8,nvfp4}.cu.o from SASS rewriting (required for DFlash2 stability).
set -euo pipefail

BASALT_DIR="${BASALT_DIR:-$HOME/qwen4/basalt}"
CUBIT_NVCC="${CUBIT_NVCC:-$HOME/w13/cuda-cubit/bin/nvcc}"
JOBS="${JOBS:-12}"

if [ ! -d "$BASALT_DIR" ]; then
  git clone --depth 1 https://github.com/jesdga95/basalt.git "$BASALT_DIR"
fi
cd "$BASALT_DIR"

echo "=== 1. Building stock native Arm64 sm_121 Basalt ==="
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=121 \
  -DBASALT_MODELS=qwen4exp \
  -DBUILD_TESTING=OFF
cmake --build build --target basalt basalt-bench basalt-probe basalt-vision -j "$JOBS"
cp bin/basalt bin/basalt.stock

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

  # Keep stock ptxas for DFlash2 GEMM TUs; keep cubit v5 strict -T for the remaining 19 prefill/QSA/GDN/HC TUs
  for rel in \
    CMakeFiles/kernels_tile.dir/src/kernels/cuda/q8_mma.cu.o \
    CMakeFiles/window_gemm.dir/src/kernels/cuda/window_gemm_f8.cu.o \
    CMakeFiles/window_gemm.dir/src/kernels/cuda/window_gemm_nvfp4.cu.o
  do
    cp "build/$rel" "build-cubit/$rel"
    touch "build-cubit/$rel"
  done
  cmake --build build-cubit --target basalt -j "$JOBS"
  cp bin/basalt bin/basalt.cubit_v2
  echo "Built: $BASALT_DIR/bin/basalt.cubit_v2 (19 cubit v5 SM121a TUs + stock DFlash2 GEMMs)"
else
  cp bin/basalt.stock bin/basalt.cubit_v2
  echo "cubit wrapper not found at $CUBIT_NVCC; using stock sm_121 binary at bin/basalt.cubit_v2"
fi
