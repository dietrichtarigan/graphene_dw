from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from graphene_dw.hamiltonian import HamiltonianConfig, build_hamiltonian, is_hermitian
from graphene_dw.lattice import BrickWallLattice, build_brick_wall_lattice
from graphene_dw.observables import (
    density_of_states,
    inverse_participation_ratio,
    ldos_in_window,
    ldos_linecut_y,
)
from graphene_dw.solvers import SolverConfig, solve_spectrum
from graphene_dw.sweep import load_config


@dataclass(frozen=True)
class CaseResult:
    name: str
    lattice: str
    m0: float
    lambda_dw: float | None
    W: float
    seed: int
    hermiticity_max_dev: float
    hermiticity_pass: bool
    estimated_gap: float
    near_zero_count: int
    mean_ipr: float
    ldos_center_ratio: float | None = None
    wall_ldos_peak: float | None = None
    interpretation: str = ""
    evals: np.ndarray | None = None
    evecs: np.ndarray | None = None
    ldos: np.ndarray | None = None
    dos_energy: np.ndarray | None = None
    dos: np.ndarray | None = None
    coords: np.ndarray | None = None
    y_line: np.ndarray | None = None
    ldos_line: np.ndarray | None = None


def _ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _build_case_hamiltonian(
    lattice: BrickWallLattice,
    *,
    t: float,
    m0: float,
    mass_type: str,
    lambda_dw: float,
    y0: float | None,
    W: float,
    seed: int,
) -> tuple[Any, Any]:
    cfg = HamiltonianConfig(
        t=t,
        m0=m0,
        mass_type=mass_type,
        lambda_dw=lambda_dw,
        y0=y0,
        disorder_strength=W,
        seed=seed,
    )
    ham = build_hamiltonian(lattice, cfg)
    return cfg, ham


def _solve(ham, *, k: int, dense_threshold: int, sigma: float = 0.0) -> tuple[np.ndarray, np.ndarray, str]:
    solver = SolverConfig(k=k, sigma=sigma, use_shift_invert=True, dense_threshold=dense_threshold)
    return solve_spectrum(ham, solver)


def _max_hermiticity_deviation(ham) -> float:
    diff = ham - ham.getH()
    if diff.nnz == 0:
        return 0.0
    return float(np.max(np.abs(diff.data)))


def _center_vs_edge_ratio(lattice: BrickWallLattice, ldos: np.ndarray) -> float:
    y = lattice.y
    y0 = float(np.mean(y))
    span = float(np.max(y) - np.min(y))
    if span <= 0:
        return 1.0
    center_mask = np.abs(y - y0) <= 0.15 * span
    edge_mask = np.logical_or(y <= np.min(y) + 0.2 * span, y >= np.max(y) - 0.2 * span)
    center = float(np.mean(ldos[center_mask])) if np.any(center_mask) else 0.0
    edge = float(np.mean(ldos[edge_mask])) if np.any(edge_mask) else 1e-16
    return center / max(edge, 1e-16)


def _plot_dos(ax, energy: np.ndarray, dos: np.ndarray, label: str) -> None:
    ax.plot(energy, dos, lw=2, label=label)
    ax.set_xlabel("Energy E")
    ax.set_ylabel("DOS(E)")


def _plot_ldos_map(ax, lattice: BrickWallLattice, ldos: np.ndarray, title: str) -> None:
    sc = ax.scatter(lattice.coords[:, 0], lattice.coords[:, 1], c=ldos, s=24, cmap="magma")
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal", adjustable="box")
    return sc


def _save_uniform_mass_figures(out_dir: Path, case: CaseResult) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    _plot_dos(ax, case.dos_energy, case.dos, "uniform mass")
    ax.axvline(0.0, color="k", lw=0.8, alpha=0.5)
    ax.set_title("Uniform mass DOS")
    fig.tight_layout()
    fig.savefig(out_dir / "uniform_mass_dos.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.3, 4.5))
    sc = _plot_ldos_map(ax, build_brick_wall_lattice(*map(int, case.lattice.split("x"))), case.ldos, "Uniform mass LDOS")
    fig.colorbar(sc, ax=ax, label="LDOS window weight")
    fig.tight_layout()
    fig.savefig(out_dir / "uniform_mass_ldos.png", dpi=220)
    plt.close(fig)


def _save_domain_wall_figures(out_dir: Path, case: CaseResult) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    _plot_dos(ax, case.dos_energy, case.dos, "domain wall")
    ax.axvline(0.0, color="k", lw=0.8, alpha=0.5)
    ax.set_title("Domain-wall DOS")
    fig.tight_layout()
    fig.savefig(out_dir / "domain_wall_dos.png", dpi=220)
    plt.close(fig)

    lattice = build_brick_wall_lattice(*map(int, case.lattice.split("x")))
    fig, ax = plt.subplots(figsize=(6.3, 4.5))
    sc = _plot_ldos_map(ax, lattice, case.ldos, "Domain-wall LDOS")
    fig.colorbar(sc, ax=ax, label="LDOS window weight")
    fig.tight_layout()
    fig.savefig(out_dir / "domain_wall_ldos.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(case.y_line, case.ldos_line, marker="o", lw=1.5)
    ax.set_xlabel("y")
    ax.set_ylabel("<LDOS>_x")
    ax.set_title("Domain-wall LDOS line cut")
    fig.tight_layout()
    fig.savefig(out_dir / "domain_wall_linecut.png", dpi=220)
    plt.close(fig)


def _save_disorder_comparison_figures(out_dir: Path, clean: CaseResult, dis1: CaseResult, dis2: CaseResult) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    _plot_dos(ax, clean.dos_energy, clean.dos, "clean")
    _plot_dos(ax, dis1.dos_energy, dis1.dos, "W=0.2")
    _plot_dos(ax, dis2.dos_energy, dis2.dos, "W=0.4")
    ax.axvline(0.0, color="k", lw=0.8, alpha=0.5)
    ax.legend(frameon=True)
    ax.set_title("DOS comparison: clean vs disorder")
    fig.tight_layout()
    fig.savefig(out_dir / "disorder_comparison_dos.png", dpi=220)
    plt.close(fig)

    lattice = build_brick_wall_lattice(*map(int, clean.lattice.split("x")))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    panels = [(clean, "clean"), (dis1, "W=0.2"), (dis2, "W=0.4")]
    last = None
    for ax, (case, title) in zip(axes, panels):
        last = _plot_ldos_map(ax, lattice, case.ldos, title)
    if last is not None:
        fig.colorbar(last, ax=axes, label="LDOS window weight", shrink=0.9)
    fig.suptitle("LDOS comparison: clean vs disorder", y=1.02)
    fig.savefig(out_dir / "disorder_comparison_ldos.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def _summary_dos(evals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return density_of_states(evals, bins=120, broadening=0.03, grid_points=1200)


def _make_case(
    name: str,
    lattice: BrickWallLattice,
    *,
    t: float,
    m0: float,
    mass_type: str,
    lambda_dw: float,
    y0: float | None,
    W: float,
    seed: int,
    dense_threshold: int,
    k: int,
    window: float,
) -> CaseResult:
    _, ham = _build_case_hamiltonian(
        lattice,
        t=t,
        m0=m0,
        mass_type=mass_type,
        lambda_dw=lambda_dw,
        y0=y0,
        W=W,
        seed=seed,
    )
    evals, evecs, method = _solve(ham, k=k, dense_threshold=dense_threshold)
    ldos = ldos_in_window(evals, evecs, e0=0.0, de=window)
    y_line, ldos_line = ldos_linecut_y(lattice, ldos)
    ipr = inverse_participation_ratio(evecs)
    dos_energy, dos = _summary_dos(evals)
    max_dev = _max_hermiticity_deviation(ham)
    gap = float(np.min(np.abs(evals)))
    near_zero_count = int(np.sum(np.abs(evals) <= window))
    mean_ipr = float(np.mean(ipr[np.abs(evals) <= window])) if np.any(np.abs(evals) <= window) else float(np.mean(ipr))
    ratio = None
    wall_peak = None
    interpretation = ""
    if mass_type == "domain_wall":
        ratio = _center_vs_edge_ratio(lattice, ldos)
        wall_peak = float(np.max(ldos_line)) if ldos_line.size else 0.0
        interpretation = "Wall-localized low-energy weight is enhanced if the line cut peaks near the center."
    elif mass_type == "uniform":
        interpretation = "Uniform mass should suppress near-zero weight and open a gap around E = 0."
    else:
        interpretation = "Disorder should broaden the spectrum and increase localization tendency."

    return CaseResult(
        name=name,
        lattice=f"{lattice.nx}x{lattice.ny}",
        m0=m0,
        lambda_dw=lambda_dw if mass_type == "domain_wall" else None,
        W=W,
        seed=seed,
        hermiticity_max_dev=max_dev,
        hermiticity_pass=max_dev <= 1e-10,
        estimated_gap=gap,
        near_zero_count=near_zero_count,
        mean_ipr=mean_ipr,
        ldos_center_ratio=ratio,
        wall_ldos_peak=wall_peak,
        interpretation=interpretation,
        evals=evals,
        evecs=evecs,
        ldos=ldos,
        dos_energy=dos_energy,
        dos=dos,
        coords=lattice.coords,
        y_line=y_line,
        ldos_line=ldos_line,
    )


def _as_dict(case: CaseResult) -> dict[str, Any]:
    payload = case.__dict__.copy()
    for key in ("evals", "evecs", "ldos", "dos_energy", "dos", "coords", "y_line", "ldos_line"):
        if payload.get(key) is not None:
            payload[key] = np.asarray(payload[key]).tolist()
    return payload


def _print_report(
    herm: CaseResult,
    uniform: CaseResult,
    wall: CaseResult,
    dis1: CaseResult,
    dis2: CaseResult,
    final_status: str,
) -> str:
    lines = [
        "VALIDATION REPORT",
        "-----------------",
        "Case 1: Hermiticity",
        f"- max deviation = {herm.hermiticity_max_dev:.3e}",
        f"- status = {'PASS' if herm.hermiticity_pass else 'FAIL'}",
        "",
        "Case 2: Clean uniform mass",
        f"- lattice = {uniform.lattice}",
        f"- m0 = {uniform.m0:.3f}",
        f"- estimated gap = {uniform.estimated_gap:.6f}",
        f"- near-zero eigenvalue count = {uniform.near_zero_count}",
        f"- interpretation = {uniform.interpretation}",
        "",
        "Case 3: Clean domain wall",
        f"- lattice = {wall.lattice}",
        f"- m0 = {wall.m0:.3f}",
        f"- lambda = {wall.lambda_dw:.3f}",
        f"- estimated gap = {wall.estimated_gap:.6f}",
        f"- near-zero eigenvalue count = {wall.near_zero_count}",
        f"- wall LDOS peak = {wall.wall_ldos_peak:.6f}",
        f"- interpretation = {wall.interpretation}",
        "",
        "Case 4: Weak disorder example 1",
        f"- W = {dis1.W:.3f}",
        f"- seed = {dis1.seed}",
        f"- mean IPR = {dis1.mean_ipr:.6f}",
        f"- interpretation = {dis1.interpretation}",
        "",
        "Case 5: Weak disorder example 2",
        f"- W = {dis2.W:.3f}",
        f"- seed = {dis2.seed}",
        f"- mean IPR = {dis2.mean_ipr:.6f}",
        f"- interpretation = {dis2.interpretation}",
        "",
        f"FINAL STATUS: {final_status}",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Local validation for graphene-like domain-wall disorder model")
    parser.add_argument("--small-config", default="configs/validation_small.yaml")
    parser.add_argument("--medium-config", default="configs/validation_medium.yaml")
    parser.add_argument("--outdir", default=None)
    args = parser.parse_args()

    small_cfg = load_config(args.small_config)
    medium_cfg = load_config(args.medium_config)
    outdir = _ensure_dir(args.outdir or small_cfg.get("runtime", {}).get("output_dir", "validation_results"))

    small_model = small_cfg["model"]
    med_model = medium_cfg["model"]
    small_val = small_cfg.get("validation", {})
    med_val = medium_cfg.get("validation", {})
    window = float(small_cfg.get("observables", {}).get("ldos_de", 0.18))
    gap_window = float(small_val.get("gap_window", 0.05))
    wall_window = float(small_val.get("wall_peak_window", 0.15))
    disorder_examples = medium_cfg.get("validation", {}).get("disorder_examples", small_val.get("disorder_examples", []))

    small_lat = build_brick_wall_lattice(int(small_model["nx"]), int(small_model["ny"]), bool(small_model.get("periodic_x", False)))
    med_lat = build_brick_wall_lattice(int(med_model["nx"]), int(med_model["ny"]), bool(med_model.get("periodic_x", False)))

    t = float(small_model.get("t", 1.0))
    m0 = float(small_model.get("m0", 0.35))
    y0_small = float(np.mean(small_lat.y))
    y0_med = float(np.mean(med_lat.y))
    lambda_dw = float(small_model.get("lambda_dw", 1.2))
    base_seed = int(small_cfg.get("runtime", {}).get("base_seed", 0))

    herm_lat = build_brick_wall_lattice(8, 6, periodic_x=False)
    herm_case = _make_case(
        "hermiticity",
        herm_lat,
        t=t,
        m0=m0,
        mass_type="domain_wall",
        lambda_dw=lambda_dw,
        y0=float(np.mean(herm_lat.y)),
        W=0.2,
        seed=base_seed,
        dense_threshold=1000,
        k=20,
        window=gap_window,
    )

    uniform_small = _make_case(
        "uniform_small",
        small_lat,
        t=t,
        m0=m0,
        mass_type="uniform",
        lambda_dw=lambda_dw,
        y0=None,
        W=0.0,
        seed=base_seed,
        dense_threshold=1000,
        k=28,
        window=gap_window,
    )
    uniform_med = _make_case(
        "uniform_medium",
        med_lat,
        t=t,
        m0=m0,
        mass_type="uniform",
        lambda_dw=lambda_dw,
        y0=None,
        W=0.0,
        seed=base_seed,
        dense_threshold=40,
        k=40,
        window=gap_window,
    )

    wall_small = _make_case(
        "wall_small",
        small_lat,
        t=t,
        m0=m0,
        mass_type="domain_wall",
        lambda_dw=lambda_dw,
        y0=y0_small,
        W=0.0,
        seed=base_seed,
        dense_threshold=1000,
        k=28,
        window=window,
    )
    wall_med = _make_case(
        "wall_medium",
        med_lat,
        t=t,
        m0=m0,
        mass_type="domain_wall",
        lambda_dw=lambda_dw,
        y0=y0_med,
        W=0.0,
        seed=base_seed,
        dense_threshold=40,
        k=40,
        window=window,
    )

    disorder_results: list[CaseResult] = []
    for idx, ex in enumerate(disorder_examples):
        disorder_results.append(
            _make_case(
                f"disorder_{idx+1}",
                med_lat,
                t=t,
                m0=m0,
                mass_type="domain_wall",
                lambda_dw=lambda_dw,
                y0=y0_med,
                W=float(ex["W"]),
                seed=int(ex["seed"]),
                dense_threshold=40,
                k=40,
                window=window,
            )
        )

    # Representative figures use the medium lattice.
    _save_uniform_mass_figures(outdir, uniform_med)
    _save_domain_wall_figures(outdir, wall_med)
    _save_disorder_comparison_figures(outdir, wall_med, disorder_results[0], disorder_results[1])

    clean_ipr = wall_med.mean_ipr
    disorder_avg_ipr = float(np.mean([case.mean_ipr for case in disorder_results]))
    herm_ok = herm_case.hermiticity_pass
    uniform_ok = uniform_med.estimated_gap > gap_window
    wall_ok = (wall_med.ldos_center_ratio is not None and wall_med.ldos_center_ratio > 1.05)
    disorder_ok = disorder_avg_ipr >= clean_ipr * 0.95
    output_ok = all(
        (outdir / fname).exists()
        for fname in [
            "uniform_mass_dos.png",
            "uniform_mass_ldos.png",
            "domain_wall_dos.png",
            "domain_wall_ldos.png",
            "domain_wall_linecut.png",
            "disorder_comparison_dos.png",
            "disorder_comparison_ldos.png",
        ]
    )

    overall_ready = herm_ok and uniform_ok and wall_ok and disorder_ok and output_ok
    final_status = "READY" if overall_ready else "NOT READY FOR HPC"

    summary = {
        "case_1_hermiticity": _as_dict(herm_case),
        "case_2_uniform_small": _as_dict(uniform_small),
        "case_2_uniform_medium": _as_dict(uniform_med),
        "case_3_wall_small": _as_dict(wall_small),
        "case_3_wall_medium": _as_dict(wall_med),
        "case_4_disorder_1": _as_dict(disorder_results[0]),
        "case_5_disorder_2": _as_dict(disorder_results[1]),
        "validation_thresholds": {
            "gap_window": gap_window,
            "wall_peak_window": wall_window,
            "hermiticity_tol": 1e-10,
        },
        "overall_ready": overall_ready,
        "final_status": final_status,
        "outputs": {
            "uniform_mass_dos": str(outdir / "uniform_mass_dos.png"),
            "uniform_mass_ldos": str(outdir / "uniform_mass_ldos.png"),
            "domain_wall_dos": str(outdir / "domain_wall_dos.png"),
            "domain_wall_ldos": str(outdir / "domain_wall_ldos.png"),
            "domain_wall_linecut": str(outdir / "domain_wall_linecut.png"),
            "disorder_comparison_dos": str(outdir / "disorder_comparison_dos.png"),
            "disorder_comparison_ldos": str(outdir / "disorder_comparison_ldos.png"),
        },
    }

    summary_path = outdir / "validation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    report = _print_report(herm_case, uniform_med, wall_med, disorder_results[0], disorder_results[1], final_status)
    print(report)
    print(f"\nSummary written to: {summary_path}")

    return 0 if overall_ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
