from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from graphene_dw.io import atomic_save_hdf5
from graphene_dw.sweep import load_config, run_simulation_point
from graphene_dw.utils import SweepPoint, stable_hash_dict

SCRATCH_ROOT_DEFAULT = "/mgpfs/home/dtarigan/_scratch/graphene_dw"


def _require_slurm_allocation() -> None:
    if any(os.environ.get(key) for key in ("SLURM_JOB_ID", "SLURM_STEP_ID", "SLURM_ARRAY_TASK_ID")):
        return
    raise SystemExit(
        "ERROR: heavy compute must run inside an interactive SLURM allocation or an sbatch job."
    )


def _load_task(table_path: str | Path, index: int) -> dict[str, Any]:
    data = json.loads(Path(table_path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Task table must be a JSON list of parameter dictionaries.")
    if index < 0 or index >= len(data):
        raise IndexError(f"task index {index} out of range for table of length {len(data)}")
    entry = data[index]
    if not isinstance(entry, dict):
        raise ValueError("Each task table entry must be a JSON object.")
    return entry


def _make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run one graphene_dw parameter point")
    parser.add_argument("--config", required=True, help="Base YAML/JSON configuration")
    parser.add_argument("--task-table", default=None, help="Optional JSON task table")
    parser.add_argument("--task-index", type=int, default=None, help="Index into the task table")
    parser.add_argument("--output-dir", default=None, help="Override output directory")
    parser.add_argument("--label", default="pilot", help="Label added to metadata")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _make_parser()
    args = parser.parse_args(argv)

    if args.task_table is not None and args.task_index is None:
        parser.error("--task-index is required when --task-table is provided")

    # Heavy computation must happen only inside a compute-node SLURM context.
    _require_slurm_allocation()

    cfg = load_config(args.config)
    runtime = cfg.setdefault("runtime", {})
    if args.output_dir:
        runtime["output_dir"] = args.output_dir
    runtime.setdefault("output_dir", f"{SCRATCH_ROOT_DEFAULT}/results/pilot_sweep")
    runtime.setdefault("resume", True)

    task_values: dict[str, Any] = {}
    task_hash = ""
    if args.task_table is not None:
        task_entry = _load_task(args.task_table, args.task_index)
        task_hash = str(task_entry.get("hash", ""))
        raw_point = task_entry.get("point", task_entry)
        if not isinstance(raw_point, dict):
            raise ValueError("Invalid task table format: point must be a JSON object")
        task_values = raw_point

    # Merge the task point into the model section so the current project code can use it.
    model = cfg.setdefault("model", {})
    model.update(task_values)
    if "seed" not in model:
        model["seed"] = 0

    point = SweepPoint(values={k: v for k, v in model.items() if k in {"nx", "ny", "W", "m0", "lambda_dw", "seed", "periodic_x", "mass_type", "y0", "t", "disorder_distribution"}})
    params, arrays, scalars = run_simulation_point(cfg, point)

    out_dir = Path(runtime["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    output_hash = task_hash or stable_hash_dict({"config": Path(args.config).name, **task_values, "seed": model.get("seed", 0)})
    output_path = out_dir / f"point_{output_hash}.h5"

    if output_path.exists() and runtime.get("resume", True):
        print(f"Skipping existing output: {output_path}")
        return 0

    saved = atomic_save_hdf5(
        output_path,
        params=params,
        arrays=arrays,
        scalars=scalars,
        metadata_extra={
            "config_path": str(args.config),
            "task_table": str(args.task_table) if args.task_table else "",
            "task_index": args.task_index if args.task_index is not None else -1,
            "label": args.label,
        },
        manifest={
            "config_path": str(args.config),
            "task_table": str(args.task_table) if args.task_table else None,
            "task_index": args.task_index,
            "task_values": task_values,
            "task_hash": task_hash,
            "label": args.label,
            "output_path": str(output_path),
        },
    )

    print(f"Saved result to: {saved}")
    print(f"Parameters: {json.dumps(params, sort_keys=True)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
