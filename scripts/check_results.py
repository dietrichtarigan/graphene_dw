from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

from graphene_dw.io import load_hdf5_result

SCRATCH_ROOT_DEFAULT = "/mgpfs/home/dtarigan/_scratch/graphene_dw"


def _load_task_table(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Task table must be a JSON list")
    return [entry for entry in data if isinstance(entry, dict)]


def _sacct_summary(job_id: str) -> str:
    try:
        result = subprocess.run(
            ["sacct", "-j", job_id, "--format=JobID,State,ExitCode", "--parsable2", "--noheader"],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except Exception as exc:
        return f"sacct unavailable: {exc}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize BRIN pilot results stored in scratch")
    parser.add_argument("--results-dir", default=f"{SCRATCH_ROOT_DEFAULT}/results/pilot_sweep")
    parser.add_argument("--task-table", default=f"{SCRATCH_ROOT_DEFAULT}/tasks/pilot_task_table.json")
    parser.add_argument("--job-id", default=None, help="Optional SLURM job id for sacct summary")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    tasks = _load_task_table(Path(args.task_table))
    result_files = sorted(results_dir.rglob("point_*.h5"))

    loaded = []
    failed = []
    for path in result_files:
        try:
            loaded.append(load_hdf5_result(path))
        except Exception:
            failed.append(path)

    completed = len(loaded)
    missing = max(len(tasks) - completed, 0)

    low_energy_iprs = [
        float(item["scalars"].get("mean_low_energy_ipr", item["scalars"].get("mean_ipr", 0.0)))
        for item in loaded
        if "scalars" in item
    ]
    mean_ipr = sum(low_energy_iprs) / len(low_energy_iprs) if low_energy_iprs else 0.0
    near_zero = [int(item["scalars"].get("near_zero_count", 0)) for item in loaded if "scalars" in item]
    mean_near_zero = sum(near_zero) / len(near_zero) if near_zero else 0.0

    print("RESULT SUMMARY")
    print("--------------")
    print(f"Task table entries : {len(tasks)}")
    print(f"Completed outputs  : {completed}")
    print(f"Failed/corrupt outs: {len(failed)}")
    print(f"Missing tasks      : {missing}")
    print(f"Mean low-energy IPR: {mean_ipr:.6f}")
    print(f"Mean near-zero count: {mean_near_zero:.2f}")

    if failed:
        print("Failed files:")
        for path in failed:
            print(f"- {path}")

    if args.job_id:
        print()
        print(f"SLURM sacct summary for job {args.job_id}:")
        print(_sacct_summary(args.job_id))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
