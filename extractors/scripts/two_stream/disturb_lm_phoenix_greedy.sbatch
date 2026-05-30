#!/bin/bash
#SBATCH --job-name=twostream_startphrases
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --array=0-17%6
#SBATCH --time=6:00:00
#SBATCH --mem=50GB
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=V100-32GB,batch
#SBATCH --container-mounts=/netscratch/$USER:/netscratch/$USER,/ds/videos:/ds/videos,/ds/models:/ds/models
#SBATCH --container-image=/netscratch/hamidullah/container_with_conda_init.sqsh
set -euo pipefail
mkdir -p logs

# Per-task scratch dir
mkdir -p "visual_runs/${SLURM_ARRAY_TASK_ID:-0}"
cd "visual_runs/${SLURM_ARRAY_TASK_ID:-0}"

# (Best-effort) system dependency; ignore if not permitted on the node
apt-get update -y || true
apt-get install -y libx11-6 || true

# Clone or update repo
if [ -d "two-stream/.git" ]; then
  git -C two-stream pull --rebase
else
  git clone git@git.opendfki.de:yhamidullah/two-stream.git
fi

cd two-stream

if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  source /opt/conda/etc/profile.d/conda.sh
elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
fi

# Activate the conda env robustly in non-interactive shells
if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
fi
conda activate /netscratch/hamidullah/virtualenvs/conda-two-stream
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

CFG="experiments/configs/TwoStream/phoenix-2014t_s2t_joint.yaml"
BASE_OUT="/netscratch/hamidullah/projects/hal_gg_iclr2026/outputs/phoenix/two-stream/lm_greedy"

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
if (( TASK_ID < 0 || TASK_ID >= TOTAL_RUNS )); then
  echo "[ERROR] SLURM_ARRAY_TASK_ID=${TASK_ID} out of range (TOTAL_RUNS=${TOTAL_RUNS})."
  echo "[HINT] Update '#SBATCH --array=0-$((${TOTAL_RUNS}-1))%<concurrency>' to match."
  exit 1
fi

# Pick this task's item
IFS='|' read -r STARTN FREQ PHRASE <<< "${RUNS[$TASK_ID]}"

# Sanitize phrase for directory names
TAG="${PHRASE// /_}"
TAG="${TAG//\//_}"

OUTDIR="${BASE_OUT}/${STARTN}/${FREQ}/${TAG}"
mkdir -p "$OUTDIR"

echo "[INFO] $(date) | task_id=${TASK_ID}/${TOTAL_RUNS} start=${STARTN} freq=${FREQ} phrase='${PHRASE}'"
echo "[INFO] OUTPUT_DIR=${OUTDIR}"

export RELOUT=$OUTDIR
python prediction.py \
  --config "$CFG" \
  --save_subdir "$OUTDIR" \
  --wrong_start_word "${PHRASE}"

echo "[INFO] Done."
