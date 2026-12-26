#!/bin/bash
#SBATCH --job-name=temporal-vqls
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
# Activate the project's environment. Load the site's Python module before submission.
source "${VQLS_VENV:-$PWD/.venv}/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1
group="${1:?Pass experiment group, e.g. G9}"
offset="${2:-0}"
python -u run_case.py "$group" --index "$((SLURM_ARRAY_TASK_ID + offset))"
