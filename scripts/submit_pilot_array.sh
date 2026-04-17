#!/usr/bin/env bash
#SBATCH --job-name=graphene-pilot
#SBATCH --partition=short
#SBATCH --array=0-23
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=1
#SBATCH --output=/mgpfs/home/dtarigan/_scratch/graphene_dw/logs/pilot_%A_%a.out
#SBATCH --error=/mgpfs/home/dtarigan/_scratch/graphene_dw/logs/pilot_%A_%a.err

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRATCH_ROOT="${BRIN_SCRATCH_ROOT:-/mgpfs/home/dtarigan/_scratch/graphene_dw}"
MODULE_NAME="${BRIN_MODULE_NAME:-Anaconda/3-2023.09-0}"
ENV_DIR="${BRIN_ENV_DIR:-$SCRATCH_ROOT/env/graphene_dw}"
TASK_TABLE="${BRIN_TASK_TABLE:-$SCRATCH_ROOT/tasks/pilot_task_table.json}"
RESULT_DIR="${BRIN_PILOT_RESULTS_DIR:-$SCRATCH_ROOT/results/pilot_sweep/${SLURM_ARRAY_JOB_ID}}"

mkdir -p "$SCRATCH_ROOT/logs" "$SCRATCH_ROOT/tmp" "$RESULT_DIR"
cd "$REPO_ROOT"

if ! command -v module >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source /etc/profile.d/modules.sh 2>/dev/null || true
fi

module purge
module load "$MODULE_NAME"

if [[ ! -f "$TASK_TABLE" ]]; then
  echo "ERROR: task table not found: $TASK_TABLE" >&2
  echo "Generate it first with: python scripts/make_task_table.py --config configs/hpc_pilot_sweep.yaml" >&2
  exit 2
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_DIR"

python "$REPO_ROOT/scripts/run_point.py" \
  --config "$REPO_ROOT/configs/hpc_pilot_sweep.yaml" \
  --task-table "$TASK_TABLE" \
  --task-index "$SLURM_ARRAY_TASK_ID" \
  --output-dir "$RESULT_DIR"

echo "Array task $SLURM_ARRAY_TASK_ID completed."
echo "Results directory: $RESULT_DIR"
