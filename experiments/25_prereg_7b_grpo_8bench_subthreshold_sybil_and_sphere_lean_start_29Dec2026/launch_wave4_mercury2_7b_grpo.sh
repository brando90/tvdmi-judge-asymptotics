#!/usr/bin/env bash
# Wave 4 launcher for frozen Study 25-C. Uses empty mercury2 A4000s only.
# Leaves compel Experiment 10 on GPUs 1, 7 and 9 untouched.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REMOTE_DIR="/dfs/scratch0/brando9/tvdmi_exp25_grpo"
PY_BIN="/lfs/mercury2/0/brando9/lean4ai_exp04/venv/bin/python"
LOCAL_RUNNER="$SCRIPT_DIR/run_exp25_qwen7b_grpo.py"
EXPECTED_SHA="4bdebf13944219190088289d7b8f189d5d0d59675545e82c2a2bd59f31ce5fd4"

echo "[1/5] Staging corrected runner..."
GOT_SHA="$(shasum -a 256 "$LOCAL_RUNNER" | awk '{print $1}')"
if [ "$GOT_SHA" != "$EXPECTED_SHA" ]; then
  echo "ABORT: local runner hash $GOT_SHA != $EXPECTED_SHA"
  exit 2
fi
ssh -T -o BatchMode=yes -o ConnectTimeout=12 brando9@mercury2.stanford.edu "mkdir -p $REMOTE_DIR/out $REMOTE_DIR/hf_aux"
ssh -T -o BatchMode=yes -o ConnectTimeout=12 brando9@mercury2.stanford.edu "cat > $REMOTE_DIR/run_exp25_qwen7b_grpo.py" < "$LOCAL_RUNNER"
ssh -T -o BatchMode=yes -o ConnectTimeout=12 brando9@mercury2.stanford.edu "cat > $REMOTE_DIR/run_wave4_remote_worker.sh" < "$SCRIPT_DIR/run_wave4_remote_worker.sh"
REMOTE_SHA="$(ssh -T -o BatchMode=yes -o ConnectTimeout=12 brando9@mercury2.stanford.edu "sha256sum $REMOTE_DIR/run_exp25_qwen7b_grpo.py" | awk '{print $1}')"
if [ "$REMOTE_SHA" != "$EXPECTED_SHA" ]; then
  echo "ABORT: staged runner hash $REMOTE_SHA != $EXPECTED_SHA"
  exit 2
fi

echo "[2/5] Checking empty GPUs 0,2,3,4,5,6 and leaving 1,7,9 alone..."
ssh -T -o BatchMode=yes -o ConnectTimeout=12 brando9@mercury2.stanford.edu '
  set -euo pipefail
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
  for g in 0 2 3 4 5 6; do
    mem=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits | tr -d " ")
    if [ "$mem" -gt 100 ]; then
      echo "ABORT: GPU $g is no longer empty (${mem} MiB used)"
      exit 2
    fi
  done
'

echo "[3/5] Warming auxiliary caches on GPU 8..."
ssh -T -o BatchMode=yes -o ConnectTimeout=12 brando9@mercury2.stanford.edu "
  set -euo pipefail
  CUDA_VISIBLE_DEVICES=8 $PY_BIN - <<'PY'
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
aux = '/dfs/scratch0/brando9/tvdmi_exp25_grpo/hf_aux'
load_dataset('stanfordnlp/imdb', split='train', cache_dir=aux)
load_dataset('stanfordnlp/imdb', split='test', cache_dir=aux)
for r in [
    'distilbert/distilbert-base-uncased-finetuned-sst-2-english',
    'lvwerra/distilbert-imdb',
    'textattack/albert-base-v2-imdb',
    'cardiffnlp/twitter-roberta-base-sentiment-latest',
    'nlptown/bert-base-multilingual-uncased-sentiment',
    'siebert/sentiment-roberta-large-english',
]:
    AutoTokenizer.from_pretrained(r, cache_dir=aux)
    AutoModelForSequenceClassification.from_pretrained(r, cache_dir=aux)
print('Aux caches warm')
PY
"

echo "[4/5] Launching three seed workers in tmux tvdmi_25c_wave4..."
ssh -T -o BatchMode=yes -o ConnectTimeout=12 brando9@mercury2.stanford.edu '
  set -euo pipefail
  tmux has-session -t tvdmi_25c_wave4 2>/dev/null && { echo "ABORT: tmux session already exists"; exit 2; }
  chmod +x /dfs/scratch0/brando9/tvdmi_exp25_grpo/run_wave4_remote_worker.sh
  tmux new-session -d -s tvdmi_25c_wave4 "bash /dfs/scratch0/brando9/tvdmi_exp25_grpo/run_wave4_remote_worker.sh > /dfs/scratch0/brando9/tvdmi_exp25_grpo/out/wave4_worker.log 2>&1"
  sleep 8
  tmux ls
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
  tail -n 20 /dfs/scratch0/brando9/tvdmi_exp25_grpo/out/seed_42.log || true
'

echo "[5/5] Launch submitted. Inspect seed_42.log and tmux tvdmi_25c_wave4."
