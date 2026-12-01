# Code overview & dependencies

This document explains every source file, what it provides, and exactly what it
depends on — both external packages and other modules in the package.

## Dependencies at a glance

| Purpose | Packages | Python |
|---|---|---|
| **Runtime (required)** | `numpy >= 1.23` | `>= 3.10` |
| **Plotting (optional)** | `matplotlib >= 3.6` | — |
| **JAX backend (optional)** | `jax >= 0.4.20` | — |
| **PyTorch backend (optional)** | `torch >= 2.1` | — |
| **Tests** | `pytest >= 7.0`, `pytest-cov >= 4.0` | — |
| **Dev / quality** | `ruff >= 0.5`, `mypy >= 1.8`, `pre-commit >= 3.5` | — |
| **Build** | `setuptools >= 68`, `wheel`, `build` | — |

Install profiles (declared in `pyproject.toml`):

```bash
pip install -e .            # numpy only — the full numerical core works
pip install -e ".[plot]"    # + matplotlib, for the plotting helpers and examples' --plot
pip install -e ".[test]"    # + pytest, pytest-cov
pip install -e ".[dev]"     # everything above + ruff, mypy, pre-commit
```

**Key point:** the entire numerical core (grids, covariances, solvers,
inference, Langevin sampling) needs **only NumPy**. `matplotlib` is imported
*lazily* inside `plotting.py`, so importing `thermalbayes` never requires it;
you only need it to draw figures.

## Package layout

```
src/thermalbayes/
    __init__.py     public API and version
    backend.py      pluggable NumPy / JAX / PyTorch array backend
    grids.py        periodic 1-D/2-D/3-D lattices and their Fourier structure
    spectra.py      power spectra (kernels + power-law)
    operators.py    FFT-diagonal covariance and posterior-precision operators
    solvers.py      conjugate-gradient linear solver
    inference.py    Wiener filter, evidence, empirical Bayes
    langevin.py     phi^4 field theory + Langevin (MALA) sampler
    plotting.py     physics figures (lazy matplotlib)
    cli.py          `thermalbayes-demo` command-line entry point
```

## Mapping to the notes (chapter references)

Each piece of code implements a specific part of the notes *Bayesian statistics
and thermal field theory*. Chapter numbers below refer to that document.

| Code | Notes chapter(s) | Topic |
|---|---|---|
| `grids.py`, `spectra.py` | **1** | From a parameter to a field (what the "data" and "field" are) |
| `operators.StationaryCovariance`, `power_spectrum` | **1, 3** | the field prior; the propagator / two-point function |
| `inference.posterior_mean` | **3** | The free field and the Wiener filter |
| `solvers.conjugate_gradient` | **3** | solving the Wiener system matrix-free |
| `inference.log_evidence` | **2, 6** | the partition function is the evidence; saddle point / Occam factor |
| `inference.estimate_amplitude` | **2, 4** | evidence maximisation (empirical Bayes); temperature as a tempering parameter |
| `operators.StationaryCovariance.scaled` | **4** | tempering / coupling rescaling |
| `langevin.ScalarFieldTheory` | **7** | Interactions: non-Gaussian priors, the end of the Wiener filter |
| `langevin.LangevinSampler` (MALA) | **7, 26** | sampling `e^{−S}`; SGLD / posterior sampling |
| `langevin.scan_magnetisation` | **8, 10, 11** | spontaneous symmetry breaking (2nd-order transition); hard phase; metastability |

| Example | Notes chapter(s) |
|---|---|
| `example_1d_wiener.py` | **2, 3, 4** |
| `example_2d_inpainting.py` | **3** |
| `example_3d_density.py` | **1, 3** |
| `example_phi4_phase_transition.py` | **7, 8, 10** |

## Module by module

### `backend.py` — the array backend
Defines a small :class:`Backend` interface (FFTs, elementwise ops, reductions,
noise) implemented for NumPy, JAX and PyTorch, plus `set_backend`/`get_backend`,
`available_backends` and `to_numpy`. All three force float64 for cross-backend
parity, and random noise is generated in NumPy then moved to the backend so
results are reproducible regardless of device. Selected via `set_backend(...)`
or the `THERMALBAYES_BACKEND` environment variable.
- **External deps:** numpy; jax or torch only if that backend is selected.
- **Internal deps:** none.
- **Public API:** `set_backend`, `get_backend`, `available_backends`, `to_numpy`, `Backend`.

### `grids.py` — `Lattice`
The foundation everything else is written against. A `Lattice` holds the grid
`shape` (1-, 2- or 3-tuple) and physical `box_size`, and exposes the Fourier
structure: `wavenumbers`, `k_squared`, and `ring_distance` (torus distance from
the origin). Making the rest of the code depend on `Lattice` rather than on a
fixed dimension is what makes the package dimension-agnostic.
- **External deps:** numpy.
- **Internal deps:** none.
- **Public API:** `Lattice`.

### `spectra.py` — power spectra
Turns a physical description of a stationary field into the array of Fourier
eigenvalues (the power spectrum) that a covariance needs. Two routes:
`kernel_spectrum` (from a real-space `Kernel`: squared-exponential, exponential,
Matérn-3/2 — via the FFT of the kernel) and `power_law_spectrum` (a direct,
cosmology-style red spectrum `P(k)`).
- **External deps:** numpy.
- **Internal deps:** `grids.Lattice`.
- **Public API:** `Kernel`, `kernel_spectrum`, `power_law_spectrum`.

### `operators.py` — linear operators
Defines the abstract `LinearOperator` (symmetric, callable via `op @ field`) and
two concrete ones. `StationaryCovariance` represents `C` by its power spectrum
and applies `C`, `C⁻¹`, `C^{±1/2}` with FFTs (plus a dense fallback, for tests).
`PosteriorPrecision` is `Σ⁻¹ = C⁻¹ + W` with a diagonal data weight `W`, and
offers a Jacobi preconditioner.
- **External deps:** numpy.
- **Internal deps:** `grids.Lattice`.
- **Public API:** `LinearOperator`, `StationaryCovariance`, `PosteriorPrecision`.

### `solvers.py` — conjugate gradient
A dimension-agnostic, preconditioned conjugate-gradient routine that solves
`A x = b` for any symmetric positive-definite `LinearOperator`, operating
directly on fields. Returns a `CGResult` (iterations, residual, converged) and
raises `ConvergenceError` on failure.
- **External deps:** numpy.
- **Internal deps:** `operators.LinearOperator`.
- **Public API:** `conjugate_gradient`, `CGResult`, `ConvergenceError`.

### `inference.py` — `FieldInference`
The Gaussian inference problem `d = R s + n` and its posterior. Provides
`posterior_mean` (the Wiener filter, by conjugate gradient), `posterior_sample`
(exact draws from `N(m, Σ)`), `log_evidence` (closed-form spectral when fully
observed, dense otherwise), and `estimate_amplitude` (empirical-Bayes
hyper-parameter via evidence maximisation).
- **External deps:** numpy.
- **Internal deps:** `operators`, `solvers`.
- **Public API:** `FieldInference`.

### `langevin.py` — interacting field theory
The non-Gaussian story. `ScalarFieldTheory` defines the lattice `φ⁴` action and
its gradient (force); `LangevinSampler` samples `e^{−S[φ]}` by
Metropolis-adjusted Langevin dynamics (MALA); `scan_magnetisation` sweeps the
mass-squared to map the phase transition (order parameter + susceptibility).
- **External deps:** numpy.
- **Internal deps:** `grids.Lattice`.
- **Public API:** `ScalarFieldTheory`, `LangevinSampler`, `SamplerDiagnostics`, `scan_magnetisation`.

### `plotting.py` — figures
Three physics-explaining plots: 1-D reconstruction with uncertainty band, 2-D
inpainting panels, and the φ⁴ phase-transition curve. `matplotlib` is imported
lazily, so this is the **only** module with an optional dependency.
- **External deps:** numpy; matplotlib (lazy, optional — the `plot` extra).
- **Internal deps:** none (takes plain arrays / dicts).
- **Public API:** `plot_1d_reconstruction`, `plot_2d_inpainting`, `plot_phase_transition`.

### `cli.py` — command line
Implements the `thermalbayes-demo` console script (`1d`, `2d`, `phi4`
subcommands with `--plot`). Wires the core modules together for a quick run.
- **External deps:** numpy; matplotlib only if `--plot` is used.
- **Internal deps:** `grids`, `spectra`, `operators`, `inference`, `langevin`, `plotting`.

### `__init__.py` — public API
Re-exports the names above and sets `__version__`. Importing this pulls in only
the NumPy-dependent modules (not matplotlib).

## Internal dependency graph

```
grids ──┬──────────────► spectra
        ├──► operators ──► solvers ──► inference
        └──► langevin
plotting (standalone; arrays in, figure out)
cli ──► (everything)
```

No cycles; `grids` is the only module with no internal dependencies.

## Tests (`tests/`) and what they cover

| test file | validates |
|---|---|
| `test_grids.py` | lattice shapes, spacing, ring distance, `k²`, input validation |
| `test_spectra.py` | kernel correlations, non-negative spectra, red power law |
| `test_operators.py` | FFT operators vs **dense** linear algebra; SPD; sampling covariance |
| `test_solvers.py` | CG solves SPD systems; preconditioner helps; non-convergence raises |
| `test_inference.py` | posterior mean vs dense Wiener; sample mean; spectral vs dense evidence; amplitude recovery |
| `test_langevin.py` | action-gradient consistency (finite difference); free-field variance; MALA acceptance; phase-transition trend |

Run them with `pytest`; doctests in the modules run with
`pytest --doctest-modules src/thermalbayes`.

## Examples (`examples/`)

See [`examples/README.md`](../examples/README.md) — four scripts graded easy →
hard (1-D Wiener, 2-D inpainting, 3-D density, φ⁴ phase transition), each with a
`--plot` option and a rendered figure in [`docs/figures/`](figures).
