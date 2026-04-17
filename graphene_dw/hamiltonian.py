from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .lattice import BrickWallLattice
from .utils import make_rng


@dataclass(frozen=True)
class HamiltonianConfig:
    t: float = 1.0
    m0: float = 0.0
    mass_type: str = "uniform"  # uniform or domain_wall
    y0: float | None = None
    lambda_dw: float = 1.0
    disorder_strength: float = 0.0
    disorder_distribution: str = "uniform"
    seed: int | None = None


def _mass_profile(y: np.ndarray, cfg: HamiltonianConfig) -> np.ndarray:
    if cfg.mass_type == "uniform":
        return np.full_like(y, fill_value=cfg.m0, dtype=float)
    if cfg.mass_type == "domain_wall":
        if cfg.lambda_dw <= 0:
            raise ValueError("lambda_dw must be > 0 for domain_wall profile")
        y0 = float(np.mean(y) if cfg.y0 is None else cfg.y0)
        return cfg.m0 * np.tanh((y - y0) / cfg.lambda_dw)
    raise ValueError(f"Unsupported mass_type={cfg.mass_type}")


def _disorder(n_sites: int, cfg: HamiltonianConfig) -> np.ndarray:
    if cfg.disorder_strength < 0:
        raise ValueError("disorder_strength W must be >= 0")
    if cfg.disorder_strength == 0:
        return np.zeros(n_sites, dtype=float)

    rng = make_rng(cfg.seed)
    w = cfg.disorder_strength
    if cfg.disorder_distribution == "uniform":
        return rng.uniform(-0.5 * w, 0.5 * w, size=n_sites)
    if cfg.disorder_distribution == "normal":
        return rng.normal(0.0, 0.5 * w, size=n_sites)
    raise ValueError(f"Unsupported disorder_distribution={cfg.disorder_distribution}")


def build_onsite_potential(lattice: BrickWallLattice, cfg: HamiltonianConfig) -> np.ndarray:
    """Build V_i = s_i m(y_i) + w_i with s_i=+1(A), -1(B)."""
    s = np.where(lattice.sublattice == "A", 1.0, -1.0)
    m_y = _mass_profile(lattice.y, cfg)
    w_i = _disorder(lattice.n_sites, cfg)
    return s * m_y + w_i


def build_hamiltonian(lattice: BrickWallLattice, cfg: HamiltonianConfig) -> sparse.csr_matrix:
    """Construct sparse tight-binding Hamiltonian in CSR format."""
    n = lattice.n_sites
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []

    for i, j in lattice.bonds:
        rows.extend([int(i), int(j)])
        cols.extend([int(j), int(i)])
        data.extend([-cfg.t, -cfg.t])

    onsite = build_onsite_potential(lattice, cfg)
    rows.extend(range(n))
    cols.extend(range(n))
    data.extend(onsite.tolist())

    ham = sparse.coo_matrix((data, (rows, cols)), shape=(n, n), dtype=float).tocsr()
    return ham


def is_hermitian(ham: sparse.spmatrix, atol: float = 1e-10) -> bool:
    diff = (ham - ham.getH()).tocoo()
    if diff.nnz == 0:
        return True
    return bool(np.max(np.abs(diff.data)) <= atol)
