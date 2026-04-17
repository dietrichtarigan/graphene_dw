from __future__ import annotations

import argparse
from pathlib import Path

from graphene_dw.plotting import make_standard_plots, plot_sweep_summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Post-process HDF5 output into figures")
    parser.add_argument("--input", required=True, help="Input HDF5 file for standard plots")
    parser.add_argument("--out", required=True, help="Output figure directory")
    parser.add_argument("--sweep-glob", default=None, help="Optional glob for sweep summary files")
    args = parser.parse_args()

    out_dir = Path(args.out)
    made = make_standard_plots(args.input, out_dir)

    if args.sweep_glob:
        files = sorted(Path().glob(args.sweep_glob))
        if files:
            made.append(plot_sweep_summary(files, out_dir / "sweep_summary.png"))

    print("Created figures:")
    for p in made:
        print(f" - {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
