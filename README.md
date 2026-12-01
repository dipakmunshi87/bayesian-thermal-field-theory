# thermalbayes

[![CI](https://github.com/dipakmunshi87/bayesian-thermal-field-theory/actions/workflows/ci.yml/badge.svg)](https://github.com/dipakmunshi87/bayesian-thermal-field-theory/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)

**Bayesian inference of a field — treated as a thermal field theory.** This is
the code companion to the notes *Bayesian statistics and thermal field theory*
([read the deck](https://dipakmunshi87.github.io/bayesian-thermal-field-theory-share.html)).

Inferring a field from noisy data is, formally, a (thermal) field theory: the
prior/posterior is a Boltzmann weight `e^{−S[φ]}`, the evidence is the partition
function, and the Wiener filter is the classical field. `thermalbayes`
implements this with a single **n-dimensional core** that runs unchanged in
**1-D, 2-D and 3-D**, is fully **matrix-free** (every covariance operation is an
FFT), **unit-tested**, and **CI-checked**.

| field theory | ↔ | Bayesian inference | in code |
|---|---|---|---|
| free action `½ sᵀC⁻¹s` | ↔ | negative log-prior | `StationaryCovariance` |
| propagator / 2-pt function | ↔ | prior covariance `C` | `power_spectrum` |
| classical field | ↔ | posterior mean (Wiener filter) | `FieldInference.posterior_mean` |
| partition function `Z` | ↔ | evidence `p(d)` | `FieldInference.log_evidence` |
| coupling / temperature | ↔ | hyper-parameter | `FieldInference.estimate_amplitude` |
| Boltzmann weight `e^{−S}` | ↔ | posterior; Langevin MCMC | `LangevinSampler` |

## Install

```bash
pip install -e ".[plot]"        # runtime + plotting
pip install -e ".[dev]"         # + ruff, mypy, pytest, pre-commit
```

Runtime needs only **NumPy**. `matplotlib` is an optional extra for the plots.
Optional GPU/autodiff backends: `pip install -e ".[jax]"` or `".[torch]"`.

## Backends (NumPy / JAX / PyTorch)

The numerical core runs on a pluggable backend. **NumPy** is the default
(CPU, zero-dependency); **JAX** and **PyTorch** are optional and give GPU
execution and JIT (`jax.jit` / `torch.compile`).

```python
import thermalbayes as tb
tb.set_backend("jax")     # or "torch", or "numpy"; or set THERMALBAYES_BACKEND
print(tb.available_backends())
```

Results are **identical across backends for the same seed** (verified to ~1e-15
in `tests/test_backends.py`): the random white noise is drawn in NumPy and moved
to the backend, so only the heavy FFT/solve work runs on the device. Use
`tb.to_numpy(field)` to bring any result back for plotting or saving. Every
example and the `thermalbayes-demo` CLI takes `--backend {numpy,jax,torch}`.

## 60-second tour

```python
import numpy as np
from thermalbayes import Lattice, StationaryCovariance, Kernel, FieldInference
from thermalbayes.spectra import kernel_spectrum

lat = Lattice((128, 128))                                   # works in 1-D/2-D/3-D
cov = StationaryCovariance(lat, kernel_spectrum(lat, Kernel.MATERN32, length_scale=0.06))
rng = np.random.default_rng(0)
truth = cov.sample(rng)                                     # a prior realisation
observed = rng.random(lat.shape) > 0.5                      # 50% missing
data = np.where(observed, truth + 0.15 * rng.standard_normal(lat.shape), 0.0)

problem = FieldInference(cov, noise_variance=0.0225, observed=observed, data=data)
mean, info = problem.posterior_mean()                       # Wiener filter (matrix-free CG)
amp = problem.estimate_amplitude()                          # empirical-Bayes hyper-parameter
```

## Examples (easy → hard)

| # | file | dim | what it shows |
|---|------|-----|---------------|
| 1 | [`examples/example_1d_wiener.py`](examples/example_1d_wiener.py) | 1-D | Wiener filter + posterior band + evidence |
| 2 | [`examples/example_2d_inpainting.py`](examples/example_2d_inpainting.py) | 2-D | inpainting a masked, noisy field |
| 3 | [`examples/example_3d_density.py`](examples/example_3d_density.py) | 3-D | density-field reconstruction at scale |
| 4 | [`examples/example_phi4_phase_transition.py`](examples/example_phi4_phase_transition.py) | 2-D | **φ⁴** phase transition via Langevin |

```bash
python examples/example_1d_wiener.py --plot recon_1d.png
python examples/example_2d_inpainting.py --n 128 --plot inpaint_2d.png
python examples/example_3d_density.py --n 64
python examples/example_phi4_phase_transition.py --n 24 --plot phase.png
# or the console script:
thermalbayes-demo 2d --plot inpaint_2d.png
```

## Documentation

- [`docs/code_overview.md`](docs/code_overview.md) — every module explained, with its dependencies and the internal dependency graph.
- [`docs/hpc.md`](docs/hpc.md) — running on a cluster or laptop (threads, memory, reproducibility).
- [`examples/README.md`](examples/README.md) — the graded examples, with figures.

## Testing & quality

```bash
pytest                     # unit tests (cross-validated against dense algebra)
pytest --doctest-modules src/thermalbayes
ruff check src tests && mypy
pre-commit install         # run the checks on every commit
```

CI runs the suite on Linux and macOS across Python 3.10–3.13 (see
[`.github/workflows/ci.yml`](.github/workflows/ci.yml)).

## Running on HPC

The core is pure NumPy and thread-parallel through your BLAS/FFT; no MPI is
required for a single node. See [`scripts/slurm_example.sh`](scripts/slurm_example.sh)
for a batch template and [`docs/hpc.md`](docs/hpc.md) for tuning notes.

## How to cite

If you use this software in published work, **please cite the accompanying
notes** *Bayesian statistics and thermal field theory* (D. Munshi) and this
repository — see [`CITATION.cff`](CITATION.cff).

## Acknowledgements

This software and the accompanying notes were developed while the author was
supported by a research grant at **Imperial College London** *[grant name /
reference number]*. Many of the examples and benchmarks were developed and
tested on the **Imperial College London high-performance computing (HPC)
facility**.

## License

Copyright (c) 2026 Dipak Munshi. Released under the **GNU General Public License
v3.0 or later (GPL-3.0-or-later)** — see [`LICENSE`](LICENSE). The author (Dipak
Munshi) retains the copyright; others may use, modify and redistribute the
software, but **any distributed derivative work must also be licensed under the
GPL and provide its source** (copyleft). Citation of the notes is requested for
academic use.
