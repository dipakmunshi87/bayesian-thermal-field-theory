# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of thermalbayes. See the LICENSE file for the full GPL-3.0 text.
"""Cross-backend parity tests.

The main suite runs on NumPy (fast). This module runs a focused set of checks on
*every* installed backend (NumPy, and JAX/PyTorch when available), verifying each
agrees with dense NumPy linear algebra. Problems are kept small so the per-call
dispatch overhead of JAX/Torch stays negligible.
"""

from __future__ import annotations

import numpy as np
import pytest

import thermalbayes as tb
from thermalbayes import FieldInference, Lattice, StationaryCovariance
from thermalbayes.langevin import ScalarFieldTheory
from thermalbayes.spectra import Kernel, kernel_spectrum

BACKENDS = tb.available_backends()


@pytest.fixture(params=BACKENDS)
def backend(request: pytest.FixtureRequest) -> str:
    """Activate each available backend in turn, restoring the previous one after."""
    previous = tb.get_backend().name
    tb.set_backend(request.param)
    yield request.param
    tb.set_backend(previous)


def _cov(shape: tuple[int, ...]) -> StationaryCovariance:
    lat = Lattice(shape)
    return StationaryCovariance(lat, kernel_spectrum(lat, Kernel.MATERN32, length_scale=0.15))


def test_backend_is_active(backend: str) -> None:
    assert tb.get_backend().name == backend


def test_covariance_inverse_roundtrip(backend: str) -> None:
    cov = _cov((8, 8))
    x = np.ones(cov.lattice.shape)
    out = tb.to_numpy(cov.apply_inverse(cov @ x))
    np.testing.assert_allclose(out, x, atol=1e-8)


def test_matvec_matches_dense(backend: str) -> None:
    cov = _cov((6, 6))
    rng = np.random.default_rng(0)
    x = rng.standard_normal(cov.lattice.shape)
    np.testing.assert_allclose(tb.to_numpy(cov @ x).ravel(), cov.to_dense() @ x.ravel(), atol=1e-9)


def test_posterior_mean_matches_dense(backend: str) -> None:
    cov = _cov((6, 6))
    rng = np.random.default_rng(3)
    truth = tb.to_numpy(cov.sample(rng))
    observed = rng.random(cov.lattice.shape) > 0.3
    data = np.where(observed, truth + 0.1 * rng.standard_normal(cov.lattice.shape), 0.0)
    problem = FieldInference(cov, 0.01, observed, data)
    mean = tb.to_numpy(problem.posterior_mean(tol=1e-12)[0])

    dense = cov.to_dense()
    precision = np.linalg.inv(dense) + np.diag(problem.data_weight.ravel())
    reference = np.linalg.solve(precision, (problem.data_weight * data).ravel())
    np.testing.assert_allclose(mean.ravel(), reference, atol=1e-6)


def test_log_evidence_matches_reference(backend: str) -> None:
    lat = Lattice((10,))
    cov = StationaryCovariance(lat, kernel_spectrum(lat, Kernel.MATERN32, length_scale=0.2))
    rng = np.random.default_rng(2)
    data = tb.to_numpy(cov.sample(rng)) + 0.1 * rng.standard_normal(lat.shape)
    problem = FieldInference(cov, 0.01, np.ones(lat.shape, bool), data)

    marginal = cov.to_dense() + 0.01 * np.eye(lat.size)
    _, logdet = np.linalg.slogdet(marginal)
    reference = -0.5 * (data @ np.linalg.solve(marginal, data) + logdet + lat.size * np.log(2 * np.pi))
    assert problem.log_evidence() == pytest.approx(reference, rel=1e-8)


def test_phi4_gradient_matches_finite_difference(backend: str) -> None:
    lat = Lattice((6, 6))
    theory = ScalarFieldTheory(lat, mass_sq=0.7, coupling=0.9)
    rng = np.random.default_rng(0)
    phi = rng.standard_normal(lat.shape)
    grad = tb.to_numpy(theory.gradient(phi))
    eps = 1e-6
    idx = (2, 3)
    bump = np.zeros(lat.shape)
    bump[idx] = eps
    fd = (theory.action(phi + bump) - theory.action(phi - bump)) / (2 * eps)
    assert grad[idx] == pytest.approx(fd, rel=1e-4, abs=1e-5)


def test_unknown_backend_raises() -> None:
    with pytest.raises(ValueError):
        tb.set_backend("tensorflow")
