#!/usr/bin/env bash
# Remote worker for Study 25-C Wave 4. Run only on mercury2.
set -euo pipefail

REMOTE_DIR="/dfs/scratch0/brando9/tvdmi_exp25_grpo"
PY_BIN="/lfs/mercury2/0/brando9/lean4ai_exp04/venv/bin/python"
OUT="$REMOTE_DIR/out"
mkdir -p "$OUT"

cleanup() {
  echo "WAVE4_CLEANUP $(date -Is)"
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader || true
}
trap cleanup EXIT

CUDA_VISIBLE_DEVICES=0,2 "$PY_BIN" "$REMOTE_DIR/run_exp25_qwen7b_grpo.py" --seed 42 --out-dir "$OUT" > "$OUT/seed_42.log" 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=3,4 "$PY_BIN" "$REMOTE_DIR/run_exp25_qwen7b_grpo.py" --seed 137 --out-dir "$OUT" > "$OUT/seed_137.log" 2>&1 &
P2=$!
CUDA_VISIBLE_DEVICES=5,6 "$PY_BIN" "$REMOTE_DIR/run_exp25_qwen7b_grpo.py" --seed 2026 --out-dir "$OUT" > "$OUT/seed_2026.log" 2>&1 &
P3=$!
echo "launched seed42=$P1 seed137=$P2 seed2026=$P3"

fail=0
wait "$P1" || fail=1
echo "seed42_exit=$?"
wait "$P2" || fail=1
echo "seed137_exit=$?"
wait "$P3" || fail=1
echo "seed2026_exit=$?"

if [ "$fail" -ne 0 ]; then
  echo "WAVE4_SEED_FAILURE"
  exit 1
fi

"$PY_BIN" "$REMOTE_DIR/run_exp25_qwen7b_grpo.py" --aggregate-only --seeds 42,137,2026 --out-dir "$OUT"
echo "WAVE4_ALL_DONE"
