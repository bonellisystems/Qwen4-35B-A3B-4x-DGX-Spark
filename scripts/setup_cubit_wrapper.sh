#!/usr/bin/env bash
# Synthesize a local CUDA toolchain shim directory (default: ~/cuda-cubit) whose
# bin/nvcc delegates to /usr/local/cuda/bin/nvcc and whose bin/ptxas wraps
# /usr/local/cuda/bin/ptxas with our strict -T SM121a SASS optimizer
# (scripts/cubit_sass_opt.py) powered by upstream kacper-daftcode/cubit v0.2.0.
#
# Prerequisites:
#   git clone https://github.com/kacper-daftcode/cubit ~/cubit
#   cargo build --release --manifest-path ~/cubit/Cargo.toml
#
# Usage:
#   ./scripts/setup_cubit_wrapper.sh
#   CUBIT_REPO=/path/to/cubit WRAPPER_DIR=~/cuda-cubit ./scripts/setup_cubit_wrapper.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
WRAPPER_DIR="${WRAPPER_DIR:-$HOME/cuda-cubit}"
CUBIT_SASS_OPT="${CUBIT_SASS_OPT:-$SCRIPT_DIR/cubit_sass_opt.py}"
CUBIT_REPO="${CUBIT_REPO:-}"

if [ ! -d "$CUDA_HOME/bin" ] || [ ! -x "$CUDA_HOME/bin/ptxas" ]; then
  echo "[ERROR] CUDA toolkit not found at CUDA_HOME='$CUDA_HOME' (missing bin/ptxas)." >&2
  exit 1
fi
if [ ! -f "$CUBIT_SASS_OPT" ]; then
  echo "[ERROR] cubit_sass_opt.py not found at '$CUBIT_SASS_OPT'." >&2
  exit 1
fi

# Resolve upstream kacper-daftcode/cubit binary
if [ -z "${CUBIT_BIN:-}" ]; then
  for cand in \
    "${CUBIT_REPO:+$CUBIT_REPO/target/release/cubit}" \
    "${CUBIT_REPO:+$CUBIT_REPO/cubit}" \
    "$(command -v cubit 2>/dev/null || true)" \
    "$HOME/cubit/target/release/cubit" \
    "$HOME/cubit/cubit" \
    "$HOME/src/cubit/target/release/cubit" \
    "$HOME/qwen4/cubit-tmp/cubit"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then
      CUBIT_BIN="$cand"
      break
    fi
  done
fi
CUBIT_BIN="${CUBIT_BIN:-}"

# Resolve sm121a.json.gz ISA table (shipped in kacper-daftcode/cubit/tables/sm121a.json.gz)
if [ -z "${CUBIT_SM121_TABLE:-}" ]; then
  BIN_DIR=""
  [ -n "$CUBIT_BIN" ] && [ -f "$CUBIT_BIN" ] && BIN_DIR="$(dirname "$(readlink -f "$CUBIT_BIN")")"
  for cand in \
    "${CUBIT_REPO:+$CUBIT_REPO/tables/sm121a.json.gz}" \
    "${BIN_DIR:+$BIN_DIR/../../tables/sm121a.json.gz}" \
    "${BIN_DIR:+$BIN_DIR/../tables/sm121a.json.gz}" \
    "${BIN_DIR:+$BIN_DIR/tables/sm121a.json.gz}" \
    "${BIN_DIR:+$BIN_DIR/sm121a.json.gz}" \
    "$HOME/cubit/tables/sm121a.json.gz" \
    "$HOME/src/cubit/tables/sm121a.json.gz" \
    "$HOME/qwen4/cubit-tmp/sm121a.json.gz"; do
    if [ -n "$cand" ] && [ -f "$cand" ]; then
      CUBIT_SM121_TABLE="$cand"
      break
    fi
  done
fi
CUBIT_SM121_TABLE="${CUBIT_SM121_TABLE:-}"

if [ -z "$CUBIT_BIN" ] || [ ! -x "$CUBIT_BIN" ]; then
  echo "[ERROR] Upstream 'cubit' binary not found." >&2
  echo "        Build kacper-daftcode/cubit first:" >&2
  echo "          git clone https://github.com/kacper-daftcode/cubit ~/cubit" >&2
  echo "          cargo build --release --manifest-path ~/cubit/Cargo.toml" >&2
  echo "        Or pass CUBIT_BIN=/path/to/cubit CUBIT_SM121_TABLE=/path/to/sm121a.json.gz" >&2
  exit 1
fi
if [ -z "$CUBIT_SM121_TABLE" ] || [ ! -f "$CUBIT_SM121_TABLE" ]; then
  echo "[ERROR] sm121a ISA table (tables/sm121a.json.gz) not found." >&2
  echo "        Set CUBIT_SM121_TABLE=/path/to/cubit/tables/sm121a.json.gz or CUBIT_REPO=/path/to/cubit" >&2
  exit 1
fi

CUBIT_BIN="$(readlink -f "$CUBIT_BIN")"
CUBIT_SM121_TABLE="$(readlink -f "$CUBIT_SM121_TABLE")"
CUBIT_SASS_OPT="$(readlink -f "$CUBIT_SASS_OPT")"

mkdir -p "$WRAPPER_DIR/bin"
for sub in include lib64 nvvm; do
  [ -e "$CUDA_HOME/$sub" ] && ln -sfn "$CUDA_HOME/$sub" "$WRAPPER_DIR/$sub"
done

for tool in "$CUDA_HOME"/bin/*; do
  base="$(basename "$tool")"
  [ "$base" = "ptxas" ] && continue
  ln -sfn "$tool" "$WRAPPER_DIR/bin/$base"
done

cat > "$WRAPPER_DIR/bin/ptxas" <<EOF
#!/usr/bin/env bash
set -euo pipefail
"${CUDA_HOME}/bin/ptxas" "\$@"
if [ "\${CUBIT_OPT_ENABLE:-1}" = "1" ]; then
  out=""
  prev=""
  for arg in "\$@"; do
    if [ "\$prev" = "-o" ]; then out="\$arg"; break; fi
    prev="\$arg"
  done
  if [ -n "\$out" ] && [ -f "\$out" ]; then
    export CUBIT_BIN="\${CUBIT_BIN:-${CUBIT_BIN}}"
    export CUBIT_SM121_TABLE="\${CUBIT_SM121_TABLE:-${CUBIT_SM121_TABLE}}"
    python3 "\${CUBIT_SASS_OPT:-${CUBIT_SASS_OPT}}" "\$out"
  fi
fi
EOF
chmod +x "$WRAPPER_DIR/bin/ptxas"

echo "Ready: $WRAPPER_DIR/bin/nvcc"
echo "  ptxas wrapper    : $WRAPPER_DIR/bin/ptxas"
echo "  cubit binary     : $CUBIT_BIN"
echo "  sm121a ISA table : $CUBIT_SM121_TABLE"
echo "  SASS optimizer   : $CUBIT_SASS_OPT"
