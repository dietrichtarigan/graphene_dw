from __future__ import annotations

import numpy as np

from .lattice import BrickWallLattice


def inverse_participation_ratio(evecs: np.ndarray) -> np.ndarray:
    """IPR_n = sum_i |psi_i^(n)|^4 for normalized eigenvectors."""
    prob = np.abs(evecs) ** 2
    return np.sum(prob**2, axis=0)


def sublattice_polarization(evecs: np.ndarray, sublattice: np.ndarray) -> np.ndarray:
    """P_n = sum_A |psi|^2 - sum_B |psi|^2 for each eigenstate n."""
    is_a = sublattice == "A"
    prob = np.abs(evecs) ** 2
    p_a = np.sum(prob[is_a, :], axis=0)
    p_b = np.sum(prob[~is_a, :], axis=0)
    return p_a - p_b


def density_of_states(
    evals: np.ndarray,
    bins: int = 200,
    e_min: float | None = None,
    e_max: float | None = None,
    broadening: float | None = None,
    grid_points: int = 1200,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute DOS from eigenvalues with histogram or Gaussian broadening."""
    if evals.size == 0:
        return np.array([]), np.array([])

    lo = float(np.min(evals) if e_min is None else e_min)
    hi = float(np.max(evals) if e_max is None else e_max)

    if broadening is None or broadening <= 0:
        hist, edges = np.histogram(evals, bins=bins, range=(lo, hi), density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        return centers, hist

    grid = np.linspace(lo, hi, grid_points)
    dos = np.zeros_like(grid)
    pref = 1.0 / (np.sqrt(2.0 * np.pi) * broadening)
    for en in evals:
        dos += pref * np.exp(-0.5 * ((grid - en) / broadening) ** 2)
    dos /= evals.size
    return grid, dos


def ldos_in_window(evals: np.ndarray, evecs: np.ndarray, e0: float, de: float) -> np.ndarray:
    """LDOS_i = sum_{n in window} |psi_i^(n)|^2 for |E_n - E0| <= dE/2."""
    if de <= 0:
        raise ValueError("de must be > 0")
    mask = np.abs(evals - e0) <= 0.5 * de
    if not np.any(mask):
        return np.zeros(evecs.shape[0], dtype=float)
    return np.sum(np.abs(evecs[:, mask]) ** 2, axis=1)


def ldos_linecut_y(lattice: BrickWallLattice, ldos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average LDOS over x for each unique y coordinate (domain-wall linecut)."""
    y_vals = lattice.y
    unique_y = np.unique(y_vals)
    cut = np.zeros_like(unique_y)
    for i, y in enumerate(unique_y):
        mask = np.isclose(y_vals, y)
        cut[i] = float(np.mean(ldos[mask]))
    return unique_y, cut


def localization_length_proxy(lattice: BrickWallLattice, ldos: np.ndarray) -> float:
    """RMS spread of LDOS around its center of mass as localization proxy."""
    total = np.sum(ldos)
    if total <= 0:
        return 0.0
    x = lattice.x
    y = lattice.y
    x0 = float(np.sum(x * ldos) / total)
    y0 = float(np.sum(y * ldos) / total)
    r2 = (x - x0) ** 2 + (y - y0) ** 2
    return float(np.sqrt(np.sum(r2 * ldos) / total))


def low_energy_state_summary_table(
    evals: np.ndarray,
    ipr: np.ndarray,
    polarization: np.ndarray,
    e0: float,
    de: float,
) -> np.ndarray:
    """Structured table for states in the target low-energy window.

    Fields:
    - state_index: eigenpair column index
    - energy: E_n
    - abs_energy: |E_n - E0|
    - ipr: inverse participation ratio
    - participation_number: 1 / IPR
    - polarization: sublattice polarization
    """
    if de <= 0:
        raise ValueError("de must be > 0")

    mask = np.abs(evals - e0) <= 0.5 * de
    idx = np.flatnonzero(mask)

    dtype = np.dtype(
        [
            ("state_index", np.int64),
            ("energy", np.float64),
            ("abs_energy", np.float64),
            ("ipr", np.float64),
            ("participation_number", np.float64),
            ("polarization", np.float64),
        ]
    )
    table = np.zeros(idx.size, dtype=dtype)
    if idx.size == 0:
        return table

    table["state_index"] = idx
    table["energy"] = evals[idx]
    table["abs_energy"] = np.abs(evals[idx] - e0)
    table["ipr"] = ipr[idx]
    table["participation_number"] = np.where(ipr[idx] > 0, 1.0 / ipr[idx], 0.0)
    table["polarization"] = polarization[idx]
    return table
