#!/usr/bin/env bash
# Launch 3-seed Qwen2.5-7B-Instruct online GRPO sweep in parallel across 6 empty mercury2 RTX A4000 GPUs
# (GPUs 2,3 = Seed 42; GPUs 4,5 = Seed 137; GPUs 6,7 = Seed 2026; leaving GPUs 0,1 to exp14_lean4ai and GPUs 8,9 free).
# Automatically aggregates results, pulls CSV/JSON artifacts back into Exp 25 results/, and verifies GPU release.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RES_DIR="$SCRIPT_DIR/results"
mkdir -p "$RES_DIR"

REMOTE_DIR="/dfs/scratch0/brando9/tvdmi_exp25_grpo"
PY_BIN="/lfs/mercury2/0/brando9/lean4ai_exp04/venv/bin/python"

echo "[1/4] Staging frozen run_exp25_qwen7b_grpo.py to $REMOTE_DIR via skampere2 -> mercury2..."
ssh -T -o BatchMode=yes -o ConnectTimeout=10 brando9@skampere2.stanford.edu "mkdir -p $REMOTE_DIR/out $REMOTE_DIR/hf_aux"
ssh -T -o BatchMode=yes -o ConnectTimeout=10 brando9@skampere2.stanford.edu "cat > $REMOTE_DIR/run_exp25_qwen7b_grpo.py" < "$SCRIPT_DIR/run_exp25_qwen7b_grpo.py"

echo "[2/4] Verifying GPUs 2..7 on mercury2 are empty before launch and running 3 parallel seed workers..."
ssh -T -o BatchMode=yes -o ConnectTimeout=10 brando9@skampere2.stanford.edu '
  ssh -T -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=no mercury2.stanford.edu "
    set -euo pipefail
    REMOTE_DIR=/dfs/scratch0/brando9/tvdmi_exp25_grpo
    PY_BIN=/lfs/mercury2/0/brando9/lean4ai_exp04/venv/bin/python
    echo \"--- Pre-launch mercury2 nvidia-smi ---\"
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
    # Verify GPUs 2..7 each use < 100 MiB before binding
    for g in 2 3 4 5 6 7; do
      mem=\$(nvidia-smi -i \$g --query-gpu=memory.used --format=csv,noheader,nounits | tr -d \" \")
      if [ \"\$mem\" -gt 100 ]; then
        echo \"ABORT: GPU \$g is no longer empty (\${mem} MiB used)!\"
        exit 2
      fi
    done

    # Pre-warm auxiliary HF caches once sequentially (~15s) to prevent parallel download lock races
    CUDA_VISIBLE_DEVICES=2 \$PY_BIN -c '\''
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
aux = \"/dfs/scratch0/brando9/tvdmi_exp25_grpo/hf_aux\"
load_dataset(\"stanfordnlp/imdb\", split=\"train\", cache_dir=aux)
load_dataset(\"stanfordnlp/imdb\", split=\"test\", cache_dir=aux)
for r in [
    \"distilbert/distilbert-base-uncased-finetuned-sst-2-english\",
    \"lvwerra/distilbert-imdb\",
    \"textattack/albert-base-v2-imdb\",
    \"cardiffnlp/twitter-roberta-base-sentiment-latest\",
    \"nlptown/bert-base-multilingual-uncased-sentiment\",
    \"siebert/sentiment-roberta-large-english\",
]:
    AutoTokenizer.from_pretrained(r, cache_dir=aux)
    AutoModelForSequenceClassification.from_pretrained(r, cache_dir=aux)
print(\"Aux caches warm!\")
'\''

    # Launch 3 parallel 2-GPU seed workers
    CUDA_VISIBLE_DEVICES=2,3 \$PY_BIN \$REMOTE_DIR/run_exp25_qwen7b_grpo.py --seed 42 --out-dir \$REMOTE_DIR/out > \$REMOTE_DIR/out/seed_42.log 2>&1 &
    P1=\$!
    CUDA_VISIBLE_DEVICES=4,5 \$PY_BIN \$REMOTE_DIR/run_exp25_qwen7b_grpo.py --seed 137 --out-dir \$REMOTE_DIR/out > \$REMOTE_DIR/out/seed_137.log 2>&1 &
    P2=\$!
    CUDA_VISIBLE_DEVICES=6,7 \$PY_BIN \$REMOTE_DIR/run_exp25_qwen7b_grpo.py --seed 2026 --out-dir \$REMOTE_DIR/out > \$REMOTE_DIR/out/seed_2026.log 2>&1 &
    P3=\$!

    trap '\''kill \$P1 \$P2 \$P3 2>/dev/null || true'\'' EXIT INT TERM
    echo \"Launched PIDs: seed42=\$P1 (GPUs 2,3), seed137=\$P2 (GPUs 4,5), seed2026=\$P3 (GPUs 6,7)\"
    sleep 20
    echo \"--- Active utilization check (t+20s) ---\"
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader

    wait \$P1
    echo \"seed 42 finished OK\"
    wait \$P2
    echo \"seed 137 finished OK\"
    wait \$P3
    echo \"seed 2026 finished OK\"
    trap - EXIT INT TERM

    \$PY_BIN \$REMOTE_DIR/run_exp25_qwen7b_grpo.py --aggregate-only --seeds 42,137,2026 --out-dir \$REMOTE_DIR/out
    echo \"--- Post-run GPU cleanup verification ---\"
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
  "
'

echo "[3/4] Harvesting verified CSV/JSON results back to local $RES_DIR..."
for fn in \
  exp25c_hypothesis_tests.json \
  exp25c_qwen7b_grpo_table_3seeds.csv \
  exp25c_qwen7b_grpo_seed_summaries.csv \
  exp25c_qwen7b_grpo_curves_3seeds.csv \
  exp25c_qwen7b_grpo_all_4200_prompts.csv \
  seed_42_meta.json \
  seed_137_meta.json \
  seed_2026_meta.json
do
  ssh -T -o BatchMode=yes -o ConnectTimeout=10 brando9@skampere2.stanford.edu "cat $REMOTE_DIR/out/$fn" > "$RES_DIR/$fn"
done

echo "[4/4] Study 25-C harvest complete!"
ls -lh "$RES_DIR"/exp25c_* "$RES_DIR"/seed_*_meta.json
