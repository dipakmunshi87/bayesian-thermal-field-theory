# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/) and the project aims to follow
semantic versioning.

## [Unreleased]

### Changed
- Relicensed from MIT to **GPL-3.0-or-later** (copyleft); added per-file SPDX
  copyright headers and an Imperial College London HPC acknowledgement.

## [0.2.0] - 2026-12-01

### Added
- **Pluggable array backend** (`thermalbayes.backend`): choose NumPy (default),
  JAX or PyTorch via `set_backend(...)` or the `THERMALBAYES_BACKEND` env var,
  for GPU execution and JIT (`jax.jit` / `torch.compile`).
- `available_backends()` and `to_numpy()` helpers in the public API.
- `--backend {numpy,jax,torch}` option on every example and the CLI.
- `tests/test_backends.py`: cross-backend parity tests against dense NumPy.
- Optional dependencies `[jax]` and `[torch]`.

### Changed
- The numerical core (operators, solver, inference, Langevin) now routes array
  operations through the backend. Random noise is drawn in NumPy and moved to
  the backend, so results are **identical across backends for a given seed**.
- Full NumPy-style docstrings (Parameters/Returns/Raises/Examples) across all
  public API, with runnable doctests.

## [0.1.0] - 2026-12-01

### Added
- `Lattice` for periodic 1-D/2-D/3-D grids with Fourier structure.
- `StationaryCovariance` — FFT-diagonal covariance with `C`, `C⁻¹`, `C^{±1/2}`,
  prior sampling, and a dense fallback for testing.
- Power spectra: `kernel_spectrum` (squared-exponential, exponential, Matérn-3/2)
  and `power_law_spectrum`.
- `conjugate_gradient` solver with optional diagonal preconditioner.
- `FieldInference`: Wiener-filter posterior mean, exact posterior sampling,
  log-evidence (spectral + dense), and empirical-Bayes amplitude estimation.
- `ScalarFieldTheory` and `LangevinSampler` (MALA) for the interacting φ⁴ field,
  plus `scan_magnetisation` for phase-transition studies.
- Physics plotting helpers, a CLI (`thermalbayes-demo`), four graded examples,
  an HPC SLURM template, full test-suite, and CI (lint + type-check + tests +
  build) on Linux/macOS for Python 3.10–3.13.
