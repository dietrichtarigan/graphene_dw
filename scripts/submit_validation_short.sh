#!/usr/bin/env bash
#SBATCH --job-name=graphene-val
#SBATCH --partition=short
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=1
#SBATCH --output=/mgpfs/home/dtarigan/_scratch/graphene_dw/logs/validation_%j.out
#SBATCH --error=/mgpfs/home/dtarigan/_scratch/graphene_dw/logs/validation_%j.err

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRATCH_ROOT="${BRIN_SCRATCH_ROOT:-/mgpfs/home/dtarigan/_scratch/graphene_dw}"
MODULE_NAME="${BRIN_MODULE_NAME:-Anaconda/3-2023.09-0}"
ENV_DIR="${BRIN_ENV_DIR:-$SCRATCH_ROOT/env/graphene_dw}"
RESULT_DIR="$SCRATCH_ROOT/results/validation_short/${SLURM_JOB_ID}"

mkdir -p "$SCRATCH_ROOT/logs" "$RESULT_DIR" "$SCRATCH_ROOT/tmp"
cd "$REPO_ROOT"

if ! command -v module >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source /etc/profile.d/modules.sh 2>/dev/null || true
fi

module purge
module load "$MODULE_NAME"

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_DIR"

python "$REPO_ROOT/scripts/run_validation.py" \
  --small-config "$REPO_ROOT/configs/hpc_validation.yaml" \
  --medium-config "$REPO_ROOT/configs/hpc_validation.yaml" \
  --outdir "$RESULT_DIR"

echo "Validation outputs written to: $RESULT_DIR"
