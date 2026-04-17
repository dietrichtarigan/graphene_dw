# Local electronic signatures of disorder and domain walls in a graphene-like lattice

Research-grade Python code for computing low-energy electronic signatures in finite bipartite (graphene-like) tight-binding lattices with sublattice mass, mass domain walls, and onsite disorder.

This repository is designed as an internship/research portfolio project: scientifically explicit, numerically scalable, and HPC-ready.

## 1. Scientific motivation

Spatially varying mass terms and quenched disorder compete in controlling low-energy states in Dirac-like lattice systems. A mass domain wall can nucleate near-zero spectral weight localized near the wall, while disorder broadens spectra and can drive localization. This project addresses the core question:

**How do domain walls and disorder generate or suppress low-energy localized electronic signatures in a graphene-like bipartite model?**

## 2. Theoretical model

We use a finite bipartite honeycomb-like lattice represented in a brick-wall embedding with sublattices `A` and `B`, nearest-neighbor hopping, and site-dependent onsite potential.

- finite `Nx x Ny` geometry
- open boundary in `y`
- open or periodic boundary in `x`
- one orbital per site

## 3. Hamiltonian definition

\[
H = -t\sum_{\langle i,j \rangle}(c_i^\dagger c_j + h.c.) + \sum_i V_i c_i^\dagger c_i
\]

with

\[
V_i = s_i\,m(y_i) + w_i,
\]

where `s_i = +1` on sublattice `A` and `s_i = -1` on sublattice `B`.

## 4. Mass and disorder terms

### Uniform mass

\[
m(y) = m_0
\]

Generically opens a low-energy gap around `E = 0` in the clean bipartite system.

### Domain-wall mass

\[
m(y) = m_0\tanh\left(\frac{y-y_0}{\lambda}\right)
\]

Interpolates between opposite mass signs across `y_0`, with wall width `\lambda`; expected to enhance low-energy spectral weight near the wall.

### Onsite disorder

`w_i` is sampled per site (default uniform in `[-W/2, W/2]`, optional normal distribution). Increasing `W` broadens spectral features and tends to increase localization (higher IPR).

## 5. Observables

### DOS

`DOS(E)` from either histogram or Gaussian broadening of eigenvalues.

### LDOS

Local density in energy window `|E_n - E0| <= dE/2`:

\[
LDOS_i(E_0, dE) = \sum_{n \in \mathrm{window}} |\psi_i^{(n)}|^2
\]

Used for spatial maps and wall-crossing line cuts.

### IPR

For eigenstate `n`:

\[
IPR_n = \sum_i |\psi_i^{(n)}|^4
\]

Large `IPR` indicates stronger real-space localization.

## 6. Numerical methods and scalability

- Hamiltonians are assembled as SciPy sparse matrices (CSR/CSC).
- Near-zero spectrum is computed with `scipy.sparse.linalg.eigsh`.
- Shift-invert (`sigma = 0`) is used for efficient targeting of low-energy states.
- Dense diagonalization is retained only for very small validation systems.
- ARPACK non-convergence fallback uses converged partial eigenpairs.

Why sparse eigensolvers: for research-relevant sizes, dense diagonalization has prohibitive `O(N^3)` cost and memory scaling. Sparse iterative solvers target only required low-energy eigenpairs and are practical for parameter sweeps/HPC deployment.

## 7. Local usage

### Installation

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

pip install -e .[dev]
```

### Run one point

```bash
python -m graphene_dw.cli run --config configs/small_demo.yaml
```

### Run a sweep

```bash
python -m graphene_dw.cli sweep --config configs/sweep_medium.yaml
```

### Plot outputs

```bash
python -m graphene_dw.cli plot --input results/small_demo/single_run.h5 --out figs/small_demo
```

### Tests

```bash
python -m pytest
```

## 8. HPC usage

### Slurm job-array mode

```bash
sbatch scripts/submit_slurm_array.sh configs/sweep_hpc.yaml
```

- each array index maps to one parameter point
- each task writes one HDF5 file
- resume safety via existing-file skip and atomic write (`.tmp` then rename)

### MPI distributed mode

```bash
pip install -e .[hpc]
mpirun -n 8 python scripts/run_sweep_mpi.py --config configs/sweep_hpc.yaml
```

- sweep points are partitioned by index modulo world size
- each rank processes a disjoint subset

## 9. Output file structure (HDF5)

Each simulation point is stored in one HDF5 file:

- `/params` (attributes): physical and numerical parameters
- `/metadata` (attributes): timestamp, host, platform, Python, git commit, package versions
- `/manifest/json`: reproducibility manifest (config + run context + metadata snapshot)
- `/scalars` (attributes): summary metrics (`near_zero_count`, `mean_ipr`, localization proxies, etc.)
- `/arrays/*` datasets:
  - `evals`, `evecs`
  - `dos_energy`, `dos`
  - `ldos`, `coords`
  - `y_line`, `ldos_line`
  - `ipr`, `sublattice_polarization`
  - `low_energy_table` (structured per-state summary)

## 10. Interpreting example figures

Representative scenarios are provided in `figs/`:

- `clean_uniform_mass`: DOS shows reduced near-zero weight; LDOS is not wall-focused.
- `clean_domain_wall`: LDOS concentrates near wall region and line-cut peaks near the wall center.
- `domain_wall_disorder`: DOS broadens; LDOS signatures become rougher; mean IPR typically increases, indicating stronger localization tendency.

These trends provide a compact phase-space narrative: wall-induced low-energy structure versus disorder-induced localization/broadening.

## 11. Future extensions

### Transport

- Landauer transport and conductance fluctuations with Kwant.
- Disorder-averaged two-terminal signatures of wall modes.

### Topology

- Berry curvature proxies and local real-space topological markers.
- Edge/wall mode robustness under disorder and finite-size scaling.

### BdG superconductivity

- Extend to Bogoliubov-de Gennes Hamiltonians with pairing terms.
- Study coexistence of domain-wall modes, disorder, and superconducting coherence.

## Project structure

```text
graphene_dw/
  lattice.py        # geometry, coordinates, bipartite bonds
  hamiltonian.py    # sparse Hamiltonian assembly
  solvers.py        # sparse eigensolvers + shift-invert
  observables.py    # DOS, LDOS, IPR, summary tables
  io.py             # HDF5 I/O + reproducibility manifest
  sweep.py          # parameter generation, MPI partition, resume-safe sweeps
  plotting.py       # publication-style plots and line cuts
  cli.py            # run/sweep/plot commands
```

## Validation status

Implemented tests explicitly cover:

- Hermiticity of `H`
- gap opening tendency under uniform mass
- enhanced low-energy LDOS near a domain wall
- increased localization tendency with disorder

Current status: test suite passes.
