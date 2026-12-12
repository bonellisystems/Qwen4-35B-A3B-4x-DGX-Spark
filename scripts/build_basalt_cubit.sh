#!/usr/bin/env bash
# Build native Arm64 sm_121 Basalt for NVIDIA DGX Spark (GB10, 273 GB/s),
# applying our lossless GB10 DP=1 kernel patch (patches/basalt-gb10-dp1-opt.patch)
# and cubit v6 SM121a SASS optimization (scripts/cubit_sass_opt.py).
#
# Complete cubit v6 TU policy on sm_121a:
#   - All CUDA TUs compiled with cubit v6 strict -T (0 excluded TUs; QMMA/OMMA :S08,
#     IMMA :S08 with 26-cycle RAW guard + IMMA_STRIP_NOP=0 + IMMA_SHADOW=0,
#     HMMA :S09 with 29-cycle RAW guard + HMMA_STRIP_NOP=0 + HMMA_SHADOW=0,
#     opt-in Pass 3C=0).
#
# Cubit wrapper resolution (automatic):
#   1. If CUBIT_NVCC is set and executable, uses it directly.
#   2. Otherwise, if ~/cuda-cubit/bin/nvcc exists and wraps cubit_sass_opt.py, uses it.
#   3. Otherwise, automatically invokes scripts/setup_cubit_wrapper.sh to synthesize
#      ~/cuda-cubit using upstream kacper-daftcode/cubit (discovered from CUBIT_REPO,
#      CUBIT_BIN, PATH, ~/cubit/target/release/cubit, etc.) + scripts/cubit_sass_opt.py.
#   4. Pass --allow-stock-fallback to build only the stock-ptxas binary when cubit is absent.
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
WRAPPER_DIR="${WRAPPER_DIR:-$HOME/cuda-cubit}"
CUBIT_SASS_OPT="${CUBIT_SASS_OPT:-$SCRIPT_DIR/cubit_sass_opt.py}"

if [ -z "${CUBIT_NVCC:-}" ]; then
  for cand in "$WRAPPER_DIR/bin/nvcc" "$HOME/cuda-cubit/bin/nvcc" "$HOME/cubit/bin/nvcc"; do
    if [ -x "$cand" ] && [ -x "$(dirname "$cand")/ptxas" ] && grep -q "cubit_sass_opt.py" "$(dirname "$cand")/ptxas" 2>/dev/null; then
      CUBIT_NVCC="$cand"
      break
    fi
  done
fi

if [ -z "${CUBIT_NVCC:-}" ] && [ -f "$SCRIPT_DIR/setup_cubit_wrapper.sh" ]; then
  if WRAPPER_DIR="$WRAPPER_DIR" CUBIT_SASS_OPT="$CUBIT_SASS_OPT" bash "$SCRIPT_DIR/setup_cubit_wrapper.sh"; then
    CUBIT_NVCC="$WRAPPER_DIR/bin/nvcc"
  fi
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
mkdir -p build/bin bin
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
  export CUBIT_SASS_OPT="$CUBIT_SASS_OPT"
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
  OPT_SHA="$(sha256sum "$CUBIT_SASS_OPT" 2>/dev/null | awk '{print $1}' || echo none)"
  CUBIT_ENV_STR="CUBIT_NVCC=$CUBIT_NVCC|OPT_SHA=$OPT_SHA|FILTER=$CUBIT_OPT_FILTER|MMA=$CUBIT_OPT_MMA_STALL|HMMA=$CUBIT_OPT_HMMA_STALL|HMMA_NOP=$CUBIT_OPT_HMMA_STRIP_NOP|HMMA_SHD=$CUBIT_OPT_HMMA_SHADOW|IMMA=$CUBIT_OPT_IMMA_STALL|IMMA_NOP=$CUBIT_OPT_IMMA_STRIP_NOP|IMMA_SHD=$CUBIT_OPT_IMMA_SHADOW|PLOP3=$CUBIT_OPT_ELIM_PLOP3|PASS3C=$CUBIT_OPT_PASS3C"
  mkdir -p build-cubit/bin bin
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
  echo "[WARN] cubit binary/wrapper not found; --allow-stock-fallback enabled, copying stock build to bin/basalt.spark_dp1_opt" >&2
  cp build/bin/basalt bin/basalt.spark_dp1_opt
  cp build/bin/basalt bin/basalt.cubit_v2
else
  echo "[ERROR] cubit binary/wrapper not found." >&2
  echo "        Build upstream kacper-daftcode/cubit first:" >&2
  echo "          git clone https://github.com/kacper-daftcode/cubit ~/cubit" >&2
  echo "          cargo build --release --manifest-path ~/cubit/Cargo.toml" >&2
  echo "        Then re-run ./scripts/build_basalt_cubit.sh (it auto-builds ~/cuda-cubit using scripts/cubit_sass_opt.py)," >&2
  echo "        or pass --allow-stock-fallback for the stock-ptxas patched build." >&2
  exit 1
fi
