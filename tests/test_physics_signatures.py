import numpy as np

from graphene_dw.hamiltonian import HamiltonianConfig, build_hamiltonian
from graphene_dw.lattice import build_brick_wall_lattice
from graphene_dw.observables import inverse_participation_ratio, ldos_in_window
from graphene_dw.solvers import SolverConfig, solve_spectrum


def _center_vs_edge_ldos_ratio(y: np.ndarray, ldos: np.ndarray) -> float:
    y0 = float(np.mean(y))
    y_span = float(np.max(y) - np.min(y))
    center_half_width = 0.15 * y_span
    edge_margin = 0.2 * y_span

    center_mask = np.abs(y - y0) <= center_half_width
    edge_mask = np.logical_or(y <= (np.min(y) + edge_margin), y >= (np.max(y) - edge_margin))

    center_mean = float(np.mean(ldos[center_mask])) if np.any(center_mask) else 0.0
    edge_mean = float(np.mean(ldos[edge_mask])) if np.any(edge_mask) else 1e-16
    return center_mean / max(edge_mean, 1e-16)


def test_domain_wall_enhances_ldos_near_wall() -> None:
    lat = build_brick_wall_lattice(nx=10, ny=10, periodic_x=False)
    solver_cfg = SolverConfig(k=50, use_shift_invert=True, sigma=0.0, dense_threshold=120)

    ham_uniform = build_hamiltonian(
        lat,
        HamiltonianConfig(t=1.0, m0=0.5, mass_type="uniform", disorder_strength=0.0),
    )
    ham_wall = build_hamiltonian(
        lat,
        HamiltonianConfig(t=1.0, m0=0.5, mass_type="domain_wall", lambda_dw=0.8, disorder_strength=0.0),
    )

    evals_u, evecs_u, _ = solve_spectrum(ham_uniform, solver_cfg)
    evals_w, evecs_w, _ = solve_spectrum(ham_wall, solver_cfg)

    ldos_u = ldos_in_window(evals_u, evecs_u, e0=0.0, de=0.2)
    ldos_w = ldos_in_window(evals_w, evecs_w, e0=0.0, de=0.2)

    ratio_uniform = _center_vs_edge_ldos_ratio(lat.y, ldos_u)
    ratio_wall = _center_vs_edge_ldos_ratio(lat.y, ldos_w)

    assert ratio_wall > ratio_uniform


def test_disorder_increases_localization_tendency() -> None:
    lat = build_brick_wall_lattice(nx=8, ny=8, periodic_x=False)
    solver_cfg = SolverConfig(k=50, use_shift_invert=True, sigma=0.0, dense_threshold=120)

    ham_clean = build_hamiltonian(
        lat,
        HamiltonianConfig(t=1.0, m0=0.0, mass_type="uniform", disorder_strength=0.0, seed=2),
    )
    ham_dis = build_hamiltonian(
        lat,
        HamiltonianConfig(t=1.0, m0=0.0, mass_type="uniform", disorder_strength=1.2, seed=2),
    )

    evals_clean, evecs_clean, _ = solve_spectrum(ham_clean, solver_cfg)
    evals_dis, evecs_dis, _ = solve_spectrum(ham_dis, solver_cfg)

    # Compare localization in the same low-energy window around E=0.
    mask_clean = np.abs(evals_clean) <= 0.3
    mask_dis = np.abs(evals_dis) <= 0.3

    ipr_clean = inverse_participation_ratio(evecs_clean)
    ipr_dis = inverse_participation_ratio(evecs_dis)

    mean_clean = float(np.mean(ipr_clean[mask_clean])) if np.any(mask_clean) else 0.0
    mean_dis = float(np.mean(ipr_dis[mask_dis])) if np.any(mask_dis) else 0.0

    assert mean_dis > mean_clean
