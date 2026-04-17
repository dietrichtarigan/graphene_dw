from __future__ import annotations

import argparse
from pathlib import Path

from .plotting import make_standard_plots, plot_sweep_summary
from .sweep import run_single_from_config, run_sweep_from_config
from .utils import setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="graphene-dw", description="Graphene domain-wall disorder study")
    parser.add_argument("--log-level", default="INFO", help="Logging level (DEBUG, INFO, WARNING)")

    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run one configuration point")
    p_run.add_argument("--config", required=True, help="Path to YAML/JSON config")
    p_run.add_argument("--output", default=None, help="Optional output HDF5 path")

    p_sweep = sub.add_parser("sweep", help="Run parameter sweep")
    p_sweep.add_argument("--config", required=True, help="Path to YAML/JSON sweep config")

    p_plot = sub.add_parser("plot", help="Create publication-style plots")
    p_plot.add_argument("--input", required=True, help="Input HDF5 file")
    p_plot.add_argument("--out", required=True, help="Output figure directory")
    p_plot.add_argument("--summary-glob", default=None, help="Optional glob of sweep HDF5 files for summary map")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(args.log_level)

    if args.command == "run":
        out = run_single_from_config(args.config, output_path=args.output)
        print(f"Saved single run to: {out}")
        return 0

    if args.command == "sweep":
        files = run_sweep_from_config(args.config)
        print(f"Sweep completed. New points written: {len(files)}")
        return 0

    if args.command == "plot":
        made = make_standard_plots(args.input, args.out)
        if args.summary_glob:
            files = sorted(Path().glob(args.summary_glob))
            if files:
                summary = plot_sweep_summary(files, Path(args.out) / "sweep_summary.png")
                made.append(summary)
        print("Generated figures:")
        for path in made:
            print(f" - {path}")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
