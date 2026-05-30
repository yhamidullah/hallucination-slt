#!/bin/bash
#SBATCH --job-name=ICLR2026_disturb_visual
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --array=0-17%6        # 18 runs total (6 groups × 3 phrases). Update if you change lists.
#SBATCH --time=6:00:00
#SBATCH --mem=50GB
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=RTX3090-MLT,RTXA6000-MLT,RTXA6000,RTX3090

# set -euo pipefail
mkdir -p logs

mkdir -p "visual_runs/${SLURM_ARRAY_TASK_ID:-0}"
cd "visual_runs/${SLURM_ARRAY_TASK_ID:-0}"

# --- Environment / code setup ---
source /netscratch/hamidullah/virtualenvs/spamo/bin/activate
bash /netscratch/hamidullah/scripts/add_ssh.sh

if [ -d "SpaMo/.git" ]; then
  git -C SpaMo pull --rebase
else
  git clone git@git.opendfki.de:yhamidullah/SpaMo.git
fi

cd SpaMo

## DEACTIVATE wandb log
wandb offline || true

# ---------------------------------------------------------
# PHRASE LISTS (exact strings passed to --wrong_start_word)
# ---------------------------------------------------------
# starting word (1 word)
START1_MOST=("am" "und" "im")
START1_LEAST=("abschied" "allein" "alleine")

# starting 2 words
START2_MOST=("und nun" "heute nacht" "am tag")
START2_LEAST=("ab den" "ab sonntagnachmittag" "abends gibt")

# starting 3 words
START3_MOST=("und nun die" "in der nacht" "der wind weht")
START3_LEAST=("ab den mittagsstunden" "ab dienstag erreichen" "ab dienstag wieder")

# ---------------------------------------------------------
# Build flattened run list (one entry per array index)
# Format: "<startN>|<freq>|<phrase>"
# ---------------------------------------------------------
declare -a RUNS=()

for v in "${START1_MOST[@]}";  do RUNS+=("start1|most|$v");  done
for v in "${START1_LEAST[@]}"; do RUNS+=("start1|least|$v"); done

for v in "${START2_MOST[@]}";  do RUNS+=("start2|most|$v");  done
for v in "${START2_LEAST[@]}"; do RUNS+=("start2|least|$v"); done

for v in "${START3_MOST[@]}";  do RUNS+=("start3|most|$v");  done
for v in "${START3_LEAST[@]}"; do RUNS+=("start3|least|$v"); done

TOTAL_RUNS="${#RUNS[@]}"

# Common config
CFG=configs/finetune_shak.yaml
CKPT=/netscratch/hamidullah/spamo.ckpt
BASE_OUT=/netscratch/hamidullah/projects/hal_gg_iclr2026/outputs/phoenix/spamo/lm_greedy

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
if (( TASK_ID < 0 || TASK_ID >= TOTAL_RUNS )); then
  echo "[ERROR] SLURM_ARRAY_TASK_ID=${TASK_ID} out of range (TOTAL_RUNS=${TOTAL_RUNS})."
  echo "[HINT] Update '#SBATCH --array=0-$((${TOTAL_RUNS}-1))%<concurrency>' to match."
  exit 1
fi

# Pick this task's item
IFS='|' read -r STARTN FREQ WRONG_START_WORD <<< "${RUNS[$TASK_ID]}"

# Sanitize phrase for directory name (replace spaces and slashes)
TAG="${WRONG_START_WORD// /_}"
TAG="${TAG//\//_}"

export OUTPUT_DIR="${BASE_OUT}/out_domain/${STARTN}/${FREQ}/${TAG}"
mkdir -p "$OUTPUT_DIR"

echo "[INFO] $(date) | task_id=${TASK_ID}/${TOTAL_RUNS} start=${STARTN} freq=${FREQ} phrase='${WRONG_START_WORD}'"
echo "[INFO] OUTPUT_DIR=${OUTPUT_DIR}"

python main.py \
  -c "$CFG" \
  -e bleu \
  --train False \
  --test True \
  --ckpt "$CKPT" \
  --wrong_start_word "${WRONG_START_WORD}"

echo "[INFO] Done."
