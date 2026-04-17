import numpy as np

from graphene_dw.hamiltonian import HamiltonianConfig, build_hamiltonian
from graphene_dw.lattice import build_brick_wall_lattice


def test_chiral_like_spectral_symmetry_for_clean_massless_case() -> None:
    lat = build_brick_wall_lattice(nx=4, ny=4, periodic_x=False)
    ham = build_hamiltonian(
        lat,
        HamiltonianConfig(
            t=1.0,
            m0=0.0,
            mass_type="uniform",
            disorder_strength=0.0,
        ),
    )

    evals = np.linalg.eigvalsh(ham.toarray())
    # Bipartite nearest-neighbor model without onsite terms has +/- E pairing.
    assert np.allclose(np.sort(evals), np.sort(-evals), atol=1e-10)
