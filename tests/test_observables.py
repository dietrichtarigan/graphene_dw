import numpy as np

from graphene_dw.lattice import build_brick_wall_lattice
from graphene_dw.observables import (
    density_of_states,
    inverse_participation_ratio,
    ldos_in_window,
    localization_length_proxy,
)


def test_ipr_bounds() -> None:
    evecs = np.array(
        [
            [1.0, 1.0 / np.sqrt(2)],
            [0.0, 1.0 / np.sqrt(2)],
        ]
    )
    ipr = inverse_participation_ratio(evecs)
    assert np.all(ipr >= (0.5 - 1e-12))
    assert np.all(ipr <= 1.0)


def test_ldos_window_selection() -> None:
    evals = np.array([-0.3, -0.01, 0.02, 0.4])
    evecs = np.eye(4)
    ldos = ldos_in_window(evals, evecs, e0=0.0, de=0.1)
    assert np.allclose(ldos, np.array([0.0, 1.0, 1.0, 0.0]))


def test_dos_nonempty() -> None:
    evals = np.linspace(-1, 1, 50)
    e, d = density_of_states(evals, bins=20)
    assert e.size == d.size
    assert e.size > 0


def test_localization_length_proxy() -> None:
    lat = build_brick_wall_lattice(nx=3, ny=3)
    ldos = np.zeros(lat.n_sites)
    ldos[0] = 1.0
    xi = localization_length_proxy(lat, ldos)
    assert xi >= 0.0
