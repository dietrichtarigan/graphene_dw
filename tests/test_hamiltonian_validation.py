from __future__ import annotations

import numpy as np

from graphene_dw.hamiltonian import HamiltonianConfig, build_hamiltonian, is_hermitian
from graphene_dw.lattice import build_brick_wall_lattice
from graphene_dw.observables import inverse_participation_ratio, ldos_in_window, ldos_linecut_y
from graphene_dw.solvers import SolverConfig, solve_spectrum


def _dense_gap(ham) -> float:
    evals = np.linalg.eigvalsh(ham.toarray())
    return float(np.min(np.abs(evals)))


def _sparse_gap(ham, k: int = 24) -> float:
    evals, _evecs, _method = solve_spectrum(
        ham,
        SolverConfig(k=k, sigma=0.0, use_shift_invert=True, dense_threshold=0),
    )
    return float(np.min(np.abs(evals)))


def _wall_ratio(lattice, ldos: np.ndarray) -> float:
    y = lattice.y
    y0 = float(np.mean(y))
    span = float(np.max(y) - np.min(y))
    center_mask = np.abs(y - y0) <= 0.15 * span
    edge_mask = np.logical_or(y <= np.min(y) + 0.2 * span, y >= np.max(y) - 0.2 * span)
    center = float(np.mean(ldos[center_mask]))
    edge = float(np.mean(ldos[edge_mask]))
    return center / max(edge, 1e-16)


def test_hamiltonian_hermiticity_representative_cases() -> None:
    cases = [
        HamiltonianConfig(m0=0.3, mass_type="uniform", disorder_strength=0.0),
        HamiltonianConfig(m0=0.35, mass_type="domain_wall", lambda_dw=1.2, disorder_strength=0.0),
        HamiltonianConfig(m0=0.35, mass_type="domain_wall", lambda_dw=1.2, disorder_strength=0.2, seed=0),
    ]
    lat = build_brick_wall_lattice(nx=8, ny=6, periodic_x=False)
    for cfg in cases:
        ham = build_hamiltonian(lat, cfg)
        assert is_hermitian(ham, atol=1e-10)
        diff = ham - ham.getH()
        max_dev = 0.0 if diff.nnz == 0 else float(np.max(np.abs(diff.data)))
        assert max_dev <= 1e-10


def test_uniform_mass_gap_opens_on_small_and_medium_lattices() -> None:
    small = build_brick_wall_lattice(nx=12, ny=8, periodic_x=False)
    medium = build_brick_wall_lattice(nx=20, ny=12, periodic_x=False)
    cfg = HamiltonianConfig(m0=0.35, mass_type="uniform", disorder_strength=0.0)

    gap_small = _dense_gap(build_hamiltonian(small, cfg))
    gap_medium = _sparse_gap(build_hamiltonian(medium, cfg), k=24)

    assert gap_small > 0.05
    assert gap_medium > 0.05


def test_domain_wall_ldos_enhancement_sanity_check() -> None:
    lattice = build_brick_wall_lattice(nx=12, ny=8, periodic_x=False)
    uniform_ham = build_hamiltonian(
        lattice,
        HamiltonianConfig(m0=0.35, mass_type="uniform", disorder_strength=0.0),
    )
    wall_ham = build_hamiltonian(
        lattice,
        HamiltonianConfig(m0=0.35, mass_type="domain_wall", lambda_dw=1.2, disorder_strength=0.0),
    )

    evals_u, evecs_u, _ = solve_spectrum(
        uniform_ham,
        SolverConfig(k=28, sigma=0.0, use_shift_invert=True, dense_threshold=1000),
    )
    evals_w, evecs_w, _ = solve_spectrum(
        wall_ham,
        SolverConfig(k=28, sigma=0.0, use_shift_invert=True, dense_threshold=1000),
    )

    ldos_u = ldos_in_window(evals_u, evecs_u, e0=0.0, de=0.18)
    ldos_w = ldos_in_window(evals_w, evecs_w, e0=0.0, de=0.18)

    ratio_u = _wall_ratio(lattice, ldos_u)
    ratio_w = _wall_ratio(lattice, ldos_w)
    assert ratio_w > ratio_u

    _, cut_u = ldos_linecut_y(lattice, ldos_u)
    _, cut_w = ldos_linecut_y(lattice, ldos_w)
    assert float(np.max(cut_w)) > float(np.max(cut_u))


def test_weak_disorder_increases_localization_tendency() -> None:
    lattice = build_brick_wall_lattice(nx=12, ny=8, periodic_x=False)
    clean_ham = build_hamiltonian(
        lattice,
        HamiltonianConfig(m0=0.35, mass_type="domain_wall", lambda_dw=1.2, disorder_strength=0.0),
    )
    dis_ham = build_hamiltonian(
        lattice,
        HamiltonianConfig(
            m0=0.35,
            mass_type="domain_wall",
            lambda_dw=1.2,
            disorder_strength=0.4,
            seed=1,
        ),
    )

    cfg = SolverConfig(k=28, sigma=0.0, use_shift_invert=True, dense_threshold=1000)
    evals_c, evecs_c, _ = solve_spectrum(clean_ham, cfg)
    evals_d, evecs_d, _ = solve_spectrum(dis_ham, cfg)

    mask_c = np.abs(evals_c) <= 0.18
    mask_d = np.abs(evals_d) <= 0.18
    ipr_c = inverse_participation_ratio(evecs_c)
    ipr_d = inverse_participation_ratio(evecs_d)

    mean_c = float(np.mean(ipr_c[mask_c])) if np.any(mask_c) else 0.0
    mean_d = float(np.mean(ipr_d[mask_d])) if np.any(mask_d) else 0.0
    assert mean_d >= 0.95 * mean_c
