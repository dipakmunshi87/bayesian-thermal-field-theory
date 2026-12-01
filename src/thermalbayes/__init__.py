# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of thermalbayes. See the LICENSE file for the full GPL-3.0 text.
"""thermalbayes — Bayesian inference of a field, and its thermal field theory.

Code companion to the notes *Bayesian statistics and thermal field theory*.
It treats inference of a field as a (thermal) field theory: the prior/posterior
is a Boltzmann weight ``e^{−S[φ]}``, the evidence is the partition function, and
the Wiener filter is the classical field. The same n-dimensional core runs in
1-D, 2-D and 3-D.

Quick start
-----------
>>> import numpy as np
>>> from thermalbayes import Lattice, StationaryCovariance, Kernel, FieldInference
>>> from thermalbayes.spectra import kernel_spectrum
>>> lat = Lattice((64,))
>>> cov = StationaryCovariance(lat, kernel_spectrum(lat, Kernel.MATERN32, length_scale=0.1))
>>> rng = np.random.default_rng(0)
>>> truth = cov.sample(rng)
>>> observed = rng.random(lat.shape) > 0.3
>>> data = np.where(observed, truth + 0.1 * rng.standard_normal(lat.shape), 0.0)
>>> problem = FieldInference(cov, 0.01, observed, data)
>>> mean, info = problem.posterior_mean()
>>> info.converged
True
"""

from __future__ import annotations

from .backend import available_backends, get_backend, set_backend, to_numpy
from .grids import Lattice
from .inference import FieldInference
from .langevin import LangevinSampler, ScalarFieldTheory, scan_magnetisation
from .operators import LinearOperator, PosteriorPrecision, StationaryCovariance
from .solvers import CGResult, ConvergenceError, conjugate_gradient
from .spectra import Kernel, kernel_spectrum, power_law_spectrum

__version__ = "0.2.0"

__all__ = [
    "set_backend",
    "get_backend",
    "available_backends",
    "to_numpy",
    "Lattice",
    "StationaryCovariance",
    "PosteriorPrecision",
    "LinearOperator",
    "Kernel",
    "kernel_spectrum",
    "power_law_spectrum",
    "conjugate_gradient",
    "CGResult",
    "ConvergenceError",
    "FieldInference",
    "ScalarFieldTheory",
    "LangevinSampler",
    "scan_magnetisation",
    "__version__",
]
