#!/bin/bash
#SBATCH --job-name=NewtonVQLS_v5
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=logs_v5/%x_%A_%a.out
#SBATCH --error=logs_v5/%x_%A_%a.err

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

source .venv/bin/activate

export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

MANIFEST="$1"
OFFSET="${2:-0}"

INDEX=$((OFFSET+SLURM_ARRAY_TASK_ID))

echo "Manifest: $MANIFEST"
echo "Experiment index: $INDEX"

python -u cluster_task_v5.py \
    "$MANIFEST" "$INDEX"
