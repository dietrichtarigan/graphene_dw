from __future__ import annotations

from pathlib import Path

from graphene_dw.plotting import make_standard_plots
from graphene_dw.sweep import run_single_from_config


def write_config(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main() -> int:
    base = Path("configs")
    out_cfg = base / "_generated"

    uniform_cfg = out_cfg / "clean_uniform.yaml"
    domain_wall_cfg = out_cfg / "clean_domain_wall.yaml"
    dw_disorder_cfg = out_cfg / "domain_wall_disorder.yaml"

    common = """
solver:
  k: 40
  sigma: 0.0
  use_shift_invert: true
  tol: 1.0e-9
  dense_threshold: 220

observables:
  ldos_e0: 0.0
  ldos_de: 0.18
  dos_bins: 180
  dos_broadening: 0.03
  dos_grid_points: 1400

runtime:
  output_dir: results/sample_runs
  base_seed: 20260417
  resume: true
""".strip()

    write_config(
        uniform_cfg,
        """
model:
  nx: 12
  ny: 10
  periodic_x: false
  t: 1.0
  m0: 0.45
  mass_type: uniform
  W: 0.0
  seed: 1
""".strip()
        + "\n\n"
        + common
        + "\n",
    )

    write_config(
        domain_wall_cfg,
        """
model:
  nx: 12
  ny: 10
  periodic_x: false
  t: 1.0
  m0: 0.45
  mass_type: domain_wall
  lambda_dw: 0.8
  W: 0.0
  seed: 2
""".strip()
        + "\n\n"
        + common
        + "\n",
    )

    write_config(
        dw_disorder_cfg,
        """
model:
  nx: 12
  ny: 10
  periodic_x: false
  t: 1.0
  m0: 0.45
  mass_type: domain_wall
  lambda_dw: 0.8
  W: 0.9
  seed: 3
""".strip()
        + "\n\n"
        + common
        + "\n",
    )

    scenarios = [
        ("clean_uniform_mass", uniform_cfg),
        ("clean_domain_wall", domain_wall_cfg),
        ("domain_wall_disorder", dw_disorder_cfg),
    ]

    for name, cfg in scenarios:
        out_h5 = Path("results") / "sample_runs" / f"{name}.h5"
        run_single_from_config(cfg, output_path=out_h5)
        make_standard_plots(out_h5, Path("figs") / name)

    print("Generated sample result files in results/sample_runs and figures in figs/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
