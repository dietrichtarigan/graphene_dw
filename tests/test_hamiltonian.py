import numpy as np

from graphene_dw.hamiltonian import HamiltonianConfig, build_hamiltonian, is_hermitian
from graphene_dw.lattice import build_brick_wall_lattice


def test_hamiltonian_is_hermitian() -> None:
    lat = build_brick_wall_lattice(nx=6, ny=4, periodic_x=True)
    cfg = HamiltonianConfig(t=1.0, m0=0.25, mass_type="domain_wall", lambda_dw=0.8, disorder_strength=0.4, seed=42)
    ham = build_hamiltonian(lat, cfg)
    assert is_hermitian(ham)


def test_uniform_mass_opens_gap_tendency() -> None:
    lat = build_brick_wall_lattice(nx=4, ny=3, periodic_x=False)
    ham_m0 = build_hamiltonian(lat, HamiltonianConfig(m0=0.4, mass_type="uniform", disorder_strength=0.0))
    ham_0 = build_hamiltonian(lat, HamiltonianConfig(m0=0.0, mass_type="uniform", disorder_strength=0.0))

    e0 = np.linalg.eigvalsh(ham_0.toarray())
    em = np.linalg.eigvalsh(ham_m0.toarray())

    gap0 = np.min(np.abs(e0))
    gapm = np.min(np.abs(em))
    assert gapm >= gap0
