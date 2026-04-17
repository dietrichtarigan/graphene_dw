#!/usr/bin/env bash
set -euo pipefail

# Login-node preparation only: clone/update code, setup env, and generate pilot task table.
# This script does not run heavy simulation compute.

SCRATCH_ROOT="${BRIN_SCRATCH_ROOT:-/mgpfs/home/dtarigan/_scratch/graphene_dw}"
REPO_URL="${BRIN_REPO_URL:-https://github.com/dietrichtarigan/graphene_dw.git}"
SRC_ROOT="${BRIN_SRC_ROOT:-$SCRATCH_ROOT/src}"
REPO_DIR="${BRIN_REPO_DIR:-$SRC_ROOT/graphene_dw}"

mkdir -p "$SCRATCH_ROOT" "$SRC_ROOT"

if ! command -v module >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source /etc/profile.d/modules.sh 2>/dev/null || true
fi

module purge
module load "${BRIN_MODULE_NAME:-Anaconda/3-2023.09-0}"

if ! command -v git >/dev/null 2>&1; then
  echo "ERROR: git is not available on this node. Load the site git module or ask admin." >&2
  exit 2
fi

if [[ -d "$REPO_DIR/.git" ]]; then
  echo "Updating existing repository: $REPO_DIR"
  git -C "$REPO_DIR" fetch --all --prune
  git -C "$REPO_DIR" pull --ff-only
else
  echo "Cloning repository into: $REPO_DIR"
  git clone "$REPO_URL" "$REPO_DIR"
fi

export BRIN_REPO_ROOT="$REPO_DIR"

bash "$REPO_DIR/scripts/setup_env_brin.sh"

# Generate a small pilot task table on the login node (safe metadata/preparation step).
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${BRIN_ENV_DIR:-$SCRATCH_ROOT/env/graphene_dw}"

python "$REPO_DIR/scripts/make_task_table.py" \
  --config "$REPO_DIR/configs/hpc_pilot_sweep.yaml" \
  --out "$SCRATCH_ROOT/tasks/pilot_task_table.json"

echo
printf 'Login-node preparation complete.\n'
printf 'Repository: %s\n' "$REPO_DIR"
printf 'Task table: %s\n' "$SCRATCH_ROOT/tasks/pilot_task_table.json"
printf 'Next step (still login node): sbatch %s/scripts/submit_validation_short.sh\n' "$REPO_DIR"
printf 'Or request an interactive node: srun --partition=interactive --pty /bin/bash\n'
