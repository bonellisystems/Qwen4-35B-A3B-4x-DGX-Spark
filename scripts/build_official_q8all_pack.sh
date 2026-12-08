#!/usr/bin/env bash
# Build the Zero-4-Bit Official Alibaba BF16-HC + Q8_0-All + DFlash2 + Vision pack (~58.1 GiB)
# directly from Qwen/Qwen4-35B-A3B-FP8 + RadixArk/Qwen4-35B-A3B-Dflash2 (~84s on DGX Spark).
#
# Precision profile (strictly higher mantissa precision than MXFP8: 7-bit vs 3-bit):
#   - 0.754 GiB pure official Alibaba BF16: Hyper-Connections, routers, GDN alpha/beta, PLE KV, indexer
#   - 31.875 GiB Q8_0 routed experts (7-bit mantissa + FP16 scale per 32 elements)
#   - 23.417 GiB Q8_0 dense projections, lm_head, embeddings, and 20B PLE table
#   - 0.856 GiB official multimodal vision tower + MTP + RadixArk DFlash2 speculative drafter
#
# Requires patches/basalt-gb10-dp1-opt.patch applied to BASALT_DIR (adds --experts-q8-0).
set -euo pipefail

BASALT_DIR="${BASALT_DIR:-$HOME/qwen4/basalt}"
PYTHON_BIN="${PYTHON_BIN:-$BASALT_DIR/.venv/bin/python}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$HOME/qwen4/models/qwen4-fp8}"
DFLASH2_DIR="${DFLASH2_DIR:-$HOME/qwen4/models/dflash2}"
OUT_PACK="${OUT_PACK:-$HOME/qwen4/models/official-q8all/Qwen4-35B-A3B-Official-Q8All-BF16HC-Spark.basalt}"

mkdir -p "$(dirname "$OUT_PACK")"

echo "=== 1. Converting official Qwen4-35B-A3B-FP8 -> BF16-HC + Q8_0-All (Zero 4-Bit) ==="
"$PYTHON_BIN" "$BASALT_DIR/tools/convert/convert.py" \
  --checkpoint "$CHECKPOINT_DIR" \
  --dense-q8-0 --ple-q q8_0 --experts-q8-0 \
  --out "$OUT_PACK"

if [ -d "$DFLASH2_DIR" ]; then
  echo "=== 2. Attaching RadixArk DFlash2 speculative block drafter ==="
  "$PYTHON_BIN" "$BASALT_DIR/tools/convert/dflash2_attach.py" \
    --drafter "$DFLASH2_DIR" \
    --into "$OUT_PACK"
else
  echo "[WARN] DFLASH2_DIR ($DFLASH2_DIR) not found; skipping DFlash2 attachment." >&2
fi

ls -lh "$OUT_PACK"
echo "Done: $OUT_PACK"
echo "Launch with: QWEN4_PACK=official-q8all ./scripts/start_4x_spark_dp4.sh"
