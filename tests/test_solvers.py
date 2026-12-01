# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of thermalbayes. See the LICENSE file for the full GPL-3.0 text.
from __future__ import annotations

import numpy as np
import pytest

from thermalbayes import Kernel, Lattice, PosteriorPrecision, StationaryCovariance
from thermalbayes.solvers import ConvergenceError, conjugate_gradient
from thermalbayes.spectra import kernel_spectrum


def _precision(shape: tuple[int, ...]) -> PosteriorPrecision:
    lat = Lattice(shape)
    cov = StationaryCovariance(lat, kernel_spectrum(lat, Kernel.MATERN32, length_scale=0.12))
    rng = np.random.default_rng(0)
    weight = (rng.random(shape) > 0.5).astype(float) / 0.05
    return PosteriorPrecision(cov, weight)


@pytest.mark.parametrize("shape", [(32,), (8, 8), (4, 4, 4)])
def test_cg_solves(shape: tuple[int, ...]) -> None:
    prec = _precision(shape)
    rng = np.random.default_rng(1)
    b = rng.standard_normal(shape)
    x, result = conjugate_gradient(prec, b, tol=1e-12)
    assert result.converged
    np.testing.assert_allclose(prec @ x, b, atol=1e-7)


def test_preconditioner_reduces_iterations() -> None:
    prec = _precision((16, 16))
    rng = np.random.default_rng(2)
    b = rng.standard_normal((16, 16))
    _, plain = conjugate_gradient(prec, b, tol=1e-10)
    _, pre = conjugate_gradient(prec, b, tol=1e-10, preconditioner=prec.diagonal_preconditioner)
    assert pre.converged and plain.converged
    assert pre.iterations <= plain.iterations


def test_cg_raises_without_enough_iterations() -> None:
    prec = _precision((16,))
    with pytest.raises(ConvergenceError):
        conjugate_gradient(prec, np.ones(16), tol=1e-14, max_iter=1)
