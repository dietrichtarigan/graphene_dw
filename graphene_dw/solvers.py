from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import ArpackNoConvergence, eigsh

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class SolverConfig:
    k: int = 24
    sigma: float = 0.0
    use_shift_invert: bool = True
    tol: float = 1e-10
    maxiter: int | None = None
    dense_threshold: int = 180


def dense_eigensystem(ham: sparse.spmatrix) -> tuple[np.ndarray, np.ndarray]:
    """Exact dense diagonalization for tiny systems and validation."""
    dense = ham.toarray()
    evals, evecs = np.linalg.eigh(dense)
    return evals, evecs


def sparse_low_energy(
    ham: sparse.spmatrix,
    cfg: SolverConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute near-zero eigenpairs using sparse Hermitian ARPACK solver."""
    n = ham.shape[0]
    k = min(cfg.k, n - 2)
    if k <= 0:
        raise ValueError("k must satisfy 1 <= k <= n-2 for sparse eigsh")

    which = "LM" if cfg.use_shift_invert else "SM"
    sigma = cfg.sigma if cfg.use_shift_invert else None
    # Keep sparse formats explicit for scalability and robust ARPACK behavior.
    ham_sparse = ham.asfptype().tocsc() if cfg.use_shift_invert else ham.asfptype().tocsr()

    try:
        evals, evecs = eigsh(
            ham_sparse,
            k=k,
            sigma=sigma,
            which=which,
            tol=cfg.tol,
            maxiter=cfg.maxiter,
            return_eigenvectors=True,
        )
        order = np.argsort(evals)
        return evals[order], evecs[:, order]
    except ArpackNoConvergence as exc:
        LOGGER.warning(
            "ARPACK did not fully converge; using %d converged eigenpairs", len(exc.eigenvalues)
        )
        if exc.eigenvalues is None or exc.eigenvectors is None or len(exc.eigenvalues) == 0:
            raise RuntimeError("Sparse solver failed with zero converged eigenpairs") from exc
        order = np.argsort(exc.eigenvalues)
        return exc.eigenvalues[order], exc.eigenvectors[:, order]


def solve_spectrum(ham: sparse.spmatrix, cfg: SolverConfig) -> tuple[np.ndarray, np.ndarray, str]:
    """Select dense vs sparse strategy based on matrix size."""
    n = ham.shape[0]
    if n <= cfg.dense_threshold:
        evals, evecs = dense_eigensystem(ham)
        return evals, evecs, "dense"

    evals, evecs = sparse_low_energy(ham, cfg)
    return evals, evecs, "sparse"
