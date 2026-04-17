#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "ERROR: run_interactive_smoketest.sh must be launched inside an interactive SLURM allocation." >&2
  echo "Start with: srun --partition=interactive --pty /bin/bash" >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRATCH_ROOT="${BRIN_SCRATCH_ROOT:-/mgpfs/home/dtarigan/_scratch/graphene_dw}"
MODULE_NAME="${BRIN_MODULE_NAME:-Anaconda/3-2023.09-0}"
ENV_DIR="${BRIN_ENV_DIR:-$SCRATCH_ROOT/env/graphene_dw}"
RESULT_DIR="$SCRATCH_ROOT/results/smoke/${SLURM_JOB_ID}"
LOG_DIR="$SCRATCH_ROOT/logs"
LOG_FILE="$LOG_DIR/smoke_${SLURM_JOB_ID}.log"

mkdir -p "$RESULT_DIR" "$LOG_DIR"

exec > >(tee -a "$LOG_FILE") 2>&1

echo "Interactive smoke test started on: $(hostname)"
echo "Result directory: $RESULT_DIR"
echo "Log file: $LOG_FILE"

if [[ ! -d "$ENV_DIR" ]]; then
  echo "ERROR: environment not found at $ENV_DIR" >&2
  echo "Run scripts/setup_env_brin.sh first from the login node." >&2
  exit 2
fi

if ! command -v module >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source /etc/profile.d/modules.sh 2>/dev/null || true
fi

module purge
module load "$MODULE_NAME"

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_DIR"

python "$REPO_ROOT/scripts/run_point.py" \
  --config "$REPO_ROOT/configs/hpc_validation.yaml" \
  --output-dir "$RESULT_DIR" \
  --label interactive_smoke

echo "Smoke test completed successfully."
echo "Results written to: $RESULT_DIR"
