from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class BrickWallLattice:
    """Finite bipartite brick-wall representation of a honeycomb-like lattice.

    Sites are indexed as (x, y, s) where s in {A, B}. The graph is bipartite,
    and nearest-neighbor bonds only connect A to B.
    """

    nx: int
    ny: int
    periodic_x: bool
    coords: np.ndarray
    sublattice: np.ndarray
    bonds: np.ndarray

    @property
    def n_sites(self) -> int:
        return int(self.coords.shape[0])

    @property
    def x(self) -> np.ndarray:
        return self.coords[:, 0]

    @property
    def y(self) -> np.ndarray:
        return self.coords[:, 1]


def site_index(nx: int, x: int, y: int, sub: Literal["A", "B"]) -> int:
    """Linear index for a lattice site."""
    base = 2 * (y * nx + x)
    return base if sub == "A" else base + 1


def build_brick_wall_lattice(nx: int, ny: int, periodic_x: bool = False) -> BrickWallLattice:
    """Build coordinates and nearest-neighbor adjacency for brick-wall lattice.

    Bond pattern (open y):
    - A(x, y) -- B(x, y)
    - A(x, y) -- B(x-1, y) with optional periodic wrap in x
    - A(x, y) -- B(x, y-1)
    """
    if nx <= 0 or ny <= 0:
        raise ValueError("nx and ny must be positive integers")

    n_sites = 2 * nx * ny
    coords = np.zeros((n_sites, 2), dtype=float)
    sublattice = np.empty(n_sites, dtype="U1")

    sqrt3 = np.sqrt(3.0)
    for y in range(ny):
        for x in range(nx):
            ia = site_index(nx, x, y, "A")
            ib = site_index(nx, x, y, "B")
            # Geometric embedding with honeycomb-like offsets for plotting.
            coords[ia] = (1.5 * x, sqrt3 * y)
            coords[ib] = (1.5 * x + 0.5, sqrt3 * y + 0.5 * sqrt3)
            sublattice[ia] = "A"
            sublattice[ib] = "B"

    bonds: list[tuple[int, int]] = []
    for y in range(ny):
        for x in range(nx):
            ia = site_index(nx, x, y, "A")

            # Bond 1: intra-cell.
            bonds.append((ia, site_index(nx, x, y, "B")))

            # Bond 2: left neighbor B(x-1, y), optionally periodic in x.
            if x > 0:
                bonds.append((ia, site_index(nx, x - 1, y, "B")))
            elif periodic_x:
                bonds.append((ia, site_index(nx, nx - 1, y, "B")))

            # Bond 3: lower neighbor B(x, y-1).
            if y > 0:
                bonds.append((ia, site_index(nx, x, y - 1, "B")))

    return BrickWallLattice(
        nx=nx,
        ny=ny,
        periodic_x=periodic_x,
        coords=coords,
        sublattice=sublattice,
        bonds=np.asarray(bonds, dtype=np.int64),
    )
