import numpy as np

from graphene_dw.lattice import build_brick_wall_lattice


def test_lattice_site_count_and_sublattice_balance() -> None:
    lat = build_brick_wall_lattice(nx=5, ny=4, periodic_x=False)
    assert lat.n_sites == 2 * 5 * 4
    assert np.sum(lat.sublattice == "A") == np.sum(lat.sublattice == "B")


def test_bonds_are_bipartite() -> None:
    lat = build_brick_wall_lattice(nx=4, ny=3, periodic_x=True)
    for i, j in lat.bonds:
        assert lat.sublattice[i] != lat.sublattice[j]
