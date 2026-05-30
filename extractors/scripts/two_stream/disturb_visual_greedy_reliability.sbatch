#!/bin/bash
#SBATCH --job-name=phoenix_twostream_visual_types
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --array=0-3%4                 # one index per TYPE (update if you change TYPES)
#SBATCH --time=6:00:00
#SBATCH --mem=48GB
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=V100-32GB,batch
#SBATCH --container-mounts=/netscratch/$USER:/netscratch/$USER,/ds/videos:/ds/videos,/ds/models:/ds/models
#SBATCH --container-image=/netscratch/hamidullah/container_with_conda_init.sqsh

#set -euo pipefail
bash /netscratch/hamidullah/scripts/add_ssh.sh
mkdir -p logs

# (Best-effort) system dep; ignore if not permitted on the node
apt-get update -y || true
apt-get install -y libx11-6 || true

# Per-task working dir
mkdir -p "visual_runs/${SLURM_ARRAY_TASK_ID:-0}"
cd "visual_runs/${SLURM_ARRAY_TASK_ID:-0}"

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

# -------------------------------
# TYPES (one per array index)
# -------------------------------
TYPES=(drop noise sample keep_part)

# Per-type values (edit as needed)
DROP_VALUES=(0.01 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9)
NOISE_VALUES=(0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0)
SAMPLE_VALUES=(2 4 6 8)
KEEP_PART_VALUES=(first middle last)

CFG=experiments/configs/TwoStream/phoenix-2014t_s2t_joint.yaml
BASE_OUT=/netscratch/hamidullah/projects/hal_gg_iclr2026/outputs/phoenix/two-stream/visual_greedy_rel-1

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
  OUTDIR="${BASE_OUT}/${TYPE}_${VALUE}"
  mkdir -p "$OUTDIR"

  echo "[INFO] $(date) | type=${TYPE} value=${VALUE} out=${OUTDIR}"

  # Build CLI flag pair: --<type> <value> (keep_part has string values; others numeric)
  export RELOUT=$OUTDIR
  python prediction.py \
    --config "$CFG" \
    --save_subdir "$OUTDIR" \
    --"${TYPE}" "${VALUE}"
done

echo "[INFO] Done."
