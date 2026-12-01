# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of thermalbayes. See the LICENSE file for the full GPL-3.0 text.
from __future__ import annotations

import numpy as np
import pytest

from thermalbayes import FieldInference, Kernel, Lattice, StationaryCovariance
from thermalbayes.spectra import kernel_spectrum


def _problem(shape: tuple[int, ...], *, seed: int = 0, missing: float = 0.3) -> FieldInference:
    lat = Lattice(shape)
    cov = StationaryCovariance(lat, kernel_spectrum(lat, Kernel.MATERN32, length_scale=0.12))
    rng = np.random.default_rng(seed)
    truth = cov.sample(rng)
    observed = rng.random(shape) > missing
    data = np.where(observed, truth + 0.1 * rng.standard_normal(shape), 0.0)
    return FieldInference(cov, 0.01, observed, data)


def _dense_wiener(problem: FieldInference) -> np.ndarray:
    c = problem.prior.to_dense()
    precision = np.linalg.inv(c) + np.diag(problem.data_weight.ravel())
    return np.linalg.solve(precision, (problem.data_weight * problem.data).ravel())


@pytest.mark.parametrize("shape", [(24,), (8, 8), (4, 4, 4)])
def test_posterior_mean_matches_dense(shape: tuple[int, ...]) -> None:
    problem = _problem(shape)
    mean, result = problem.posterior_mean(tol=1e-12)
    assert result.converged
    np.testing.assert_allclose(mean.ravel(), _dense_wiener(problem), atol=1e-6)


def test_posterior_sample_mean_matches_posterior_mean() -> None:
    problem = _problem((8, 8), seed=4)
    mean, _ = problem.posterior_mean(tol=1e-12)
    rng = np.random.default_rng(10)
    draws = np.stack([problem.posterior_sample(rng, tol=1e-12) for _ in range(4000)])
    np.testing.assert_allclose(draws.mean(axis=0), mean, atol=0.06)


def test_spectral_and_dense_evidence_agree_when_fully_observed() -> None:
    lat = Lattice((10,))
    cov = StationaryCovariance(lat, kernel_spectrum(lat, Kernel.MATERN32, length_scale=0.2))
    rng = np.random.default_rng(2)
    data = cov.sample(rng) + 0.1 * rng.standard_normal(lat.shape)
    problem = FieldInference(cov, 0.01, np.ones(lat.shape, bool), data)
    spectral = problem.log_evidence()
    dense = problem._log_evidence_dense(cov)  # noqa: SLF001 - cross-check internal paths
    assert spectral == pytest.approx(dense, rel=1e-9)


def test_amplitude_is_evidence_maximum() -> None:
    problem = _problem((64,), seed=7, missing=0.0)
    a_hat = problem.estimate_amplitude()
    best = problem.log_evidence(prior=problem.prior.scaled(a_hat))
    for factor in (0.5, 2.0):
        assert best >= problem.log_evidence(prior=problem.prior.scaled(a_hat * factor))


def test_amplitude_recovers_injected_scale_2d() -> None:
    lat = Lattice((32, 32))
    base = StationaryCovariance(lat, kernel_spectrum(lat, Kernel.MATERN32, length_scale=0.1))
    true_amp = 4.0
    estimates = []
    for seed in range(8):
        rng = np.random.default_rng(seed)
        truth = base.scaled(true_amp).sample(rng)
        data = truth + 0.1 * rng.standard_normal(lat.shape)
        problem = FieldInference(base, 0.01, np.ones(lat.shape, bool), data)
        estimates.append(problem.estimate_amplitude(bracket=(1e-2, 1e2)))
    assert np.median(estimates) == pytest.approx(true_amp, rel=0.3)


def test_invalid_inputs_rejected() -> None:
    lat = Lattice((8,))
    cov = StationaryCovariance(lat, kernel_spectrum(lat, Kernel.EXPONENTIAL, length_scale=0.2))
    with pytest.raises(ValueError):
        FieldInference(cov, -1.0, np.ones(8, bool), np.zeros(8))
    with pytest.raises(ValueError):
        FieldInference(cov, 0.1, np.zeros(8, bool), np.zeros(8))
