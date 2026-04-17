from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

from graphene_dw.sweep import load_config
from graphene_dw.utils import stable_hash_dict

SCRATCH_ROOT_DEFAULT = "/mgpfs/home/dtarigan/_scratch/graphene_dw"


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else [value]


def build_tasks(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    model = cfg.get("model", {})
    sweep = cfg.get("sweep", {})
    keys = sorted(sweep)
    if not keys:
        return [{"task_index": 0, "point": model, "hash": stable_hash_dict(model)}]

    values = [_as_list(sweep[k]) for k in keys]
    tasks: list[dict[str, Any]] = []
    for idx, combo in enumerate(itertools.product(*values)):
        point = dict(model)
        point.update({k: v for k, v in zip(keys, combo)})
        tasks.append(
            {
                "task_index": idx,
                "point": point,
                "hash": stable_hash_dict(point),
                "output_name": f"point_{stable_hash_dict(point)}.h5",
            }
        )
    return tasks


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a modest BRIN pilot sweep task table")
    parser.add_argument("--config", default="configs/hpc_pilot_sweep.yaml")
    parser.add_argument("--out", default=None, help="Output JSON path")
    args = parser.parse_args()

    cfg = load_config(args.config)
    tasks = build_tasks(cfg)
    out_path = Path(args.out or f"{SCRATCH_ROOT_DEFAULT}/tasks/pilot_task_table.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(tasks, indent=2, sort_keys=True), encoding="utf-8")

    print(f"Wrote task table: {out_path}")
    print(f"Number of tasks: {len(tasks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
