from __future__ import annotations

import argparse

from graphene_dw.sweep import run_sweep_from_config
from graphene_dw.utils import setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="MPI-friendly sweep runner")
    parser.add_argument("--config", required=True, help="Sweep YAML/JSON config")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(args.log_level)
    files = run_sweep_from_config(args.config)
    print(f"MPI sweep complete on this rank. New files written: {len(files)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
