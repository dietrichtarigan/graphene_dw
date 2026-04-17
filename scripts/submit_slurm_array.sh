#!/bin/bash
#SBATCH --job-name=graphene-dw
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --array=0-47
#SBATCH --output=logs/slurm_%A_%a.out

set -euo pipefail

CONFIG=${1:-configs/sweep_hpc.yaml}

module purge
module load python/3.11

# User should adapt environment activation for their cluster.
source .venv/bin/activate

mkdir -p logs

python - "$CONFIG" "$SLURM_ARRAY_TASK_ID" <<'PY'
import json
import yaml
import sys
from pathlib import Path
from itertools import product

config_path = Path(sys.argv[1])
idx = int(sys.argv[2])
with open(config_path, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

sweep = cfg.get("sweep", {})
keys = sorted(sweep)
vals = [v if isinstance(v, list) else [v] for v in [sweep[k] for k in keys]]
points = [{k: x for k, x in zip(keys, combo)} for combo in product(*vals)]

if idx >= len(points):
    raise SystemExit(0)

point = points[idx]
run_cfg = cfg.copy()
run_cfg["sweep"] = {}
run_cfg["model"] = {**cfg.get("model", {}), **point}

tmp_cfg = Path(".slurm_point_config.json")
with open(tmp_cfg, "w", encoding="utf-8") as out:
    json.dump(run_cfg, out)
print(tmp_cfg)
PY

python -m graphene_dw.cli run --config .slurm_point_config.json --log-level INFO
rm -f .slurm_point_config.json
