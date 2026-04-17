from __future__ import annotations

import itertools
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .hamiltonian import HamiltonianConfig, build_hamiltonian, is_hermitian
from .io import atomic_save_hdf5
from .lattice import build_brick_wall_lattice
from .observables import (
    density_of_states,
    inverse_participation_ratio,
    ldos_in_window,
    ldos_linecut_y,
    low_energy_state_summary_table,
    localization_length_proxy,
    sublattice_polarization,
)
from .solvers import SolverConfig, solve_spectrum
from .utils import SweepPoint, combined_seed, stable_hash_dict

LOGGER = logging.getLogger(__name__)


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        if str(path).endswith(".json"):
            return json.load(f)
        return yaml.safe_load(f)


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    return [value]


def generate_parameter_points(cfg: dict[str, Any]) -> list[SweepPoint]:
    sweep = cfg.get("sweep", {})
    keys = sorted(sweep.keys())
    if not keys:
        return [SweepPoint(values={})]

    values = [_as_list(sweep[k]) for k in keys]
    points: list[SweepPoint] = []
    for combo in itertools.product(*values):
        points.append(SweepPoint(values={k: v for k, v in zip(keys, combo)}))
    return points


def assign_points(points: list[SweepPoint], rank: int, world_size: int) -> list[SweepPoint]:
    return [pt for i, pt in enumerate(points) if i % world_size == rank]


def _mpi_rank_and_size() -> tuple[int, int]:
    try:
        from mpi4py import MPI  # type: ignore

        comm = MPI.COMM_WORLD
        return int(comm.Get_rank()), int(comm.Get_size())
    except Exception:
        return 0, 1


def _merged_params(base: dict[str, Any], point: SweepPoint) -> dict[str, Any]:
    out = dict(base)
    out.update(point.values)
    return out


def run_simulation_point(cfg: dict[str, Any], point: SweepPoint) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    model = cfg.get("model", {})
    solver_cfg = cfg.get("solver", {})
    obs_cfg = cfg.get("observables", {})
    runtime_cfg = cfg.get("runtime", {})

    p = _merged_params(model, point)
    nx = int(p["nx"])
    ny = int(p["ny"])
    periodic_x = bool(p.get("periodic_x", False))
    seed_base = int(runtime_cfg.get("base_seed", 0))
    seed_local = int(p.get("seed", 0))

    lat = build_brick_wall_lattice(nx=nx, ny=ny, periodic_x=periodic_x)

    ham_cfg = HamiltonianConfig(
        t=float(p.get("t", 1.0)),
        m0=float(p.get("m0", 0.0)),
        mass_type=str(p.get("mass_type", "uniform")),
        y0=p.get("y0", None),
        lambda_dw=float(p.get("lambda_dw", 1.0)),
        disorder_strength=float(p.get("disorder_strength", p.get("W", 0.0))),
        disorder_distribution=str(p.get("disorder_distribution", "uniform")),
        seed=combined_seed(seed_base, seed_local, int(nx), int(ny), int(abs(1000 * p.get("m0", 0.0)))),
    )
    ham = build_hamiltonian(lat, ham_cfg)

    solver = SolverConfig(
        k=int(solver_cfg.get("k", 24)),
        sigma=float(solver_cfg.get("sigma", 0.0)),
        use_shift_invert=bool(solver_cfg.get("use_shift_invert", True)),
        tol=float(solver_cfg.get("tol", 1e-10)),
        maxiter=solver_cfg.get("maxiter", None),
        dense_threshold=int(solver_cfg.get("dense_threshold", 180)),
    )

    evals, evecs, method = solve_spectrum(ham, solver)

    e0 = float(obs_cfg.get("ldos_e0", 0.0))
    de = float(obs_cfg.get("ldos_de", 0.2))
    dos_e, dos_val = density_of_states(
        evals,
        bins=int(obs_cfg.get("dos_bins", 200)),
        broadening=obs_cfg.get("dos_broadening", None),
        grid_points=int(obs_cfg.get("dos_grid_points", 1200)),
    )
    ldos = ldos_in_window(evals, evecs, e0=e0, de=de)
    y_line, ldos_line = ldos_linecut_y(lat, ldos)
    ipr = inverse_participation_ratio(evecs)
    pol = sublattice_polarization(evecs, lat.sublattice)
    low_energy_table = low_energy_state_summary_table(evals, ipr, pol, e0=e0, de=de)

    arrays = {
        "evals": evals,
        "evecs": evecs,
        "dos_energy": dos_e,
        "dos": dos_val,
        "ldos": ldos,
        "coords": lat.coords,
        "y_line": y_line,
        "ldos_line": ldos_line,
        "ipr": ipr,
        "sublattice_polarization": pol,
        "low_energy_table": low_energy_table,
    }

    scalars = {
        "n_sites": lat.n_sites,
        "solver_method": method,
        "hermitian": is_hermitian(ham),
        "near_zero_count": int(np.sum(np.abs(evals) <= 0.5 * de)),
        "mean_ipr": float(np.mean(ipr)) if ipr.size else 0.0,
        "mean_low_energy_ipr": float(np.mean(low_energy_table["ipr"])) if low_energy_table.size else 0.0,
        "mean_low_energy_participation_number": float(np.mean(low_energy_table["participation_number"])) if low_energy_table.size else 0.0,
        "localization_length_proxy": localization_length_proxy(lat, ldos),
    }

    params = {
        **p,
        "resolved_seed": ham_cfg.seed,
        "point_hash": stable_hash_dict(point.values if point.values else p),
    }
    return params, arrays, scalars


def run_single_from_config(config_path: str | Path, output_path: str | Path | None = None) -> Path:
    cfg = load_config(config_path)
    out_dir = Path(cfg.get("runtime", {}).get("output_dir", "results"))
    out_dir.mkdir(parents=True, exist_ok=True)

    point = SweepPoint(values={})
    params, arrays, scalars = run_simulation_point(cfg, point)

    out_path = Path(output_path) if output_path else out_dir / "single_run.h5"
    manifest = {
        "config": cfg,
        "mode": "single",
        "output_path": str(out_path),
    }
    return atomic_save_hdf5(
        out_path,
        params=params,
        arrays=arrays,
        scalars=scalars,
        metadata_extra={"config_path": str(config_path), "mode": "single"},
        manifest=manifest,
    )


def run_sweep_from_config(config_path: str | Path) -> list[Path]:
    cfg = load_config(config_path)
    out_dir = Path(cfg.get("runtime", {}).get("output_dir", "results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    resume = bool(cfg.get("runtime", {}).get("resume", True))

    points = generate_parameter_points(cfg)
    rank, size = _mpi_rank_and_size()
    my_points = assign_points(points, rank=rank, world_size=size)

    LOGGER.info("Sweep points total=%d | rank=%d/%d has %d", len(points), rank, size, len(my_points))

    written: list[Path] = []
    for i, point in enumerate(my_points, start=1):
        key = point.key
        out_path = out_dir / f"point_{key}.h5"

        if resume and out_path.exists():
            LOGGER.info("[%d/%d][rank=%d] skip existing %s", i, len(my_points), rank, out_path.name)
            continue

        params, arrays, scalars = run_simulation_point(cfg, point)
        manifest = {
            "config": cfg,
            "mode": "sweep",
            "rank": rank,
            "world_size": size,
            "point_values": point.values,
            "point_key": key,
            "output_path": str(out_path),
        }
        saved = atomic_save_hdf5(
            out_path,
            params=params,
            arrays=arrays,
            scalars=scalars,
            metadata_extra={
                "config_path": str(config_path),
                "mode": "sweep",
                "rank": rank,
                "world_size": size,
            },
            manifest=manifest,
        )
        written.append(saved)
        LOGGER.info("[%d/%d][rank=%d] wrote %s", i, len(my_points), rank, saved.name)

    return written
