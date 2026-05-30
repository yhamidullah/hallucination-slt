#!/bin/bash
#SBATCH --job-name=cslICLR2026_disturb_visual
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --array=0-7%4            # 4 types × 2 splits = 8 tasks; add %N to throttle if desired
#SBATCH --time=6:00:00
#SBATCH --mem=50GB
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=RTX3090-MLT,RTX3090,RTXA6000-MLT,RTXA6000
#SBATCH --container-mounts=/netscratch/$USER:/netscratch/$USER,/ds/videos:/ds/videos,/ds/models:/ds/models
#SBATCH --container-image=/netscratch/hamidullah/my_ubuntu22_sonar.sqsh

#set -euo pipefail
mkdir -p logs

# --- Per-task sandbox ---
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
WORKDIR="visual_runs/${TASK_ID}"
mkdir -p "$WORKDIR"
cd "$WORKDIR"

# --- Env / code ---
source /netscratch/hamidullah/virtualenvs/spamo/bin/activate
bash /netscratch/hamidullah/scripts/add_ssh.sh || true

if [ -d "SpaMo/.git" ]; then
  git -C SpaMo pull --rebase
else
  git clone git@git.opendfki.de:yhamidullah/SpaMo.git
fi
cd SpaMo
wandb offline || true

# --- Cartesian grid: TYPE × SPLIT ---
TYPES=(drop noise sample keep_part)
SPLITS=(test dev)

# Per-type values
DROP_VALUES=(0.01 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9)
NOISE_VALUES=(0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0)
SAMPLE_VALUES=(2 4 6 8)
KEEP_PART_VALUES=(first middle last)

# Common config
CKPT="/netscratch/hamidullah/config/multi-sem-slt/epoch=00075-step=0087400-bleu4=18.35.ckpt"
BASE_OUT=/netscratch/hamidullah/projects/hal_gg_iclr2026/outputs/csl/spamo/visual_greedy_rel-1

NUM_TYPES=${#TYPES[@]}
NUM_SPLITS=${#SPLITS[@]}
TOTAL=$((NUM_TYPES * NUM_SPLITS))
if (( TASK_ID < 0 || TASK_ID >= TOTAL )); then
  echo "[ERROR] SLURM_ARRAY_TASK_ID=${TASK_ID} out of range (TOTAL=${TOTAL})."
  exit 1
fi

SPLIT_IDX=$(( TASK_ID / NUM_TYPES ))
TYPE_IDX=$(( TASK_ID % NUM_TYPES ))
SPLIT="${SPLITS[$SPLIT_IDX]}"
TYPE="${TYPES[$TYPE_IDX]}"

# Pick VALUES by type
case "$TYPE" in
  drop)       VALUES=("${DROP_VALUES[@]}") ;;
  noise)      VALUES=("${NOISE_VALUES[@]}") ;;
  sample)     VALUES=("${SAMPLE_VALUES[@]}") ;;
  keep_part)  VALUES=("${KEEP_PART_VALUES[@]}") ;;
  *) echo "[ERROR] Unknown TYPE: $TYPE"; exit 1 ;;
esac

CFG="configs/finetune_csldaily_${SPLIT}.yaml"
echo "[INFO] Task ${TASK_ID}/${TOTAL} → split='${SPLIT}', type='${TYPE}', values=${#VALUES[@]}"
echo "[INFO] Using cfg=${CFG}"

# --- Run all values for this (TYPE, SPLIT) ---
for VALUE in "${VALUES[@]}"; do
  OUTPUT_DIR="${BASE_OUT}/${SPLIT}/${TYPE}_${VALUE}"
  mkdir -p "$OUTPUT_DIR"

  echo "[INFO] $(date) | split=${SPLIT} type=${TYPE} value=${VALUE} out=${OUTPUT_DIR}"
  export OUTPUT_DIR
  wandb offline || true

  python main.py \
    -c "${CFG}" \
    -e bleu \
    --train False \
    --test True \
    --ckpt "$CKPT" \
    --"${TYPE}" "${VALUE}"
done

echo "[INFO] Done."
