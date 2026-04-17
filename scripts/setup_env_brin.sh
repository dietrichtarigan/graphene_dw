#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${BRIN_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SCRATCH_ROOT="${BRIN_SCRATCH_ROOT:-/mgpfs/home/dtarigan/_scratch/graphene_dw}"
MODULE_NAME="${BRIN_MODULE_NAME:-Anaconda/3-2023.09-0}"
ENV_DIR="${BRIN_ENV_DIR:-$SCRATCH_ROOT/env/graphene_dw}"

mkdir -p "$SCRATCH_ROOT" "$SCRATCH_ROOT/env" "$SCRATCH_ROOT/logs" "$SCRATCH_ROOT/results" "$SCRATCH_ROOT/figures" "$SCRATCH_ROOT/tasks" "$SCRATCH_ROOT/tmp"

if ! command -v module >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source /etc/profile.d/modules.sh 2>/dev/null || true
fi

module purge
module load "$MODULE_NAME"

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: conda was not found after loading module '$MODULE_NAME'." >&2
  exit 2
fi

if [[ ! -d "$ENV_DIR" ]]; then
  echo "Creating conda environment at: $ENV_DIR"
  conda create -y -p "$ENV_DIR" python=3.11 pip
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_DIR"

python -m pip install --upgrade pip setuptools wheel
python -m pip install -e "$REPO_ROOT"

python - <<'PY'
import sys
print(f"Python executable: {sys.executable}")
print(f"Python version: {sys.version}")
if sys.version_info < (3, 11):
    raise SystemExit("ERROR: this project requires Python 3.11+ on BRIN.")
PY

echo
printf 'Environment ready.\n'
printf 'Activate later with: source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate "%s"\n' "$ENV_DIR"
printf 'Scratch root: %s\n' "$SCRATCH_ROOT"
