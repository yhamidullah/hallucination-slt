#!/bin/bash
#SBATCH --job-name=ICLR2026_disturb_visual
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --array=0-3%4
#SBATCH --time=6:00:00
#SBATCH --mem=50GB
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=RTX3090-MLT,RTXA6000-MLT,RTXA6000,RTX3090

#set -euo pipefail
mkdir -p logs

mkdir -p visual_runs/${SLURM_ARRAY_TASK_ID:-0}
cd visual_runs/${SLURM_ARRAY_TASK_ID:-0}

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
wandb offline
# -------------------------------
# TYPES (one per array index)
# -------------------------------
TYPES=(drop noise sample keep_part)

# Per-type values (edit as needed)
#DROP_VALUES=(0.01 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9)
NOISE_VALUES=(0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0)
#SAMPLE_VALUES=(2 4 6 8)
#KEEP_PART_VALUES=(first middle last)

# Common config
CFG=configs/finetune_shak.yaml
CKPT=/netscratch/hamidullah/spamo.ckpt
BASE_OUT=/netscratch/hamidullah/projects/hal_gg_iclr2026/outputs/phoenix/spamo/visual_greedy

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
if (( TASK_ID < 0 || TASK_ID >= ${#TYPES[@]} )); then
  echo "[ERROR] SLURM_ARRAY_TASK_ID=${TASK_ID} out of range for TYPES size ${#TYPES[@]}."
  exit 1
fi

TYPE="${TYPES[$TASK_ID]}"
case "$TYPE" in
  drop)       VALUES=("${DROP_VALUES[@]}") ;;
  noise)      VALUES=("${NOISE_VALUES[@]}") ;;
  sample)     VALUES=("${SAMPLE_VALUES[@]}") ;;
  keep_part)  VALUES=("${KEEP_PART_VALUES[@]}") ;;
  *) echo "[ERROR] Unknown type: $TYPE"; exit 1 ;;
esac

echo "[INFO] Array task ${TASK_ID} running type='${TYPE}' over ${#VALUES[@]} values."

for VALUE in "${VALUES[@]}"; do
  export OUTPUT_DIR="${BASE_OUT}/${TYPE}_${VALUE}"
  mkdir -p "$OUTPUT_DIR"

  echo "[INFO] $(date) | type=${TYPE} value=${VALUE} out=${OUTPUT_DIR}"
  wandb offline
  python main.py \
    -c "$CFG" \
    -e bleu \
    --train False \
    --test True \
    --ckpt "$CKPT" \
    --"${TYPE}" "${VALUE}"
done

echo "[INFO] Done."
