# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of thermalbayes. See the LICENSE file for the full GPL-3.0 text.
from __future__ import annotations

import numpy as np
import pytest

from thermalbayes import Kernel, Lattice, LinearOperator, PosteriorPrecision, StationaryCovariance
from thermalbayes.spectra import kernel_spectrum


def _cov(shape: tuple[int, ...]) -> StationaryCovariance:
    lat = Lattice(shape)
    return StationaryCovariance(lat, kernel_spectrum(lat, Kernel.MATERN32, length_scale=0.15))


@pytest.mark.parametrize("shape", [(32,), (8, 8), (4, 4, 4)])
def test_covariance_matches_dense(shape: tuple[int, ...]) -> None:
    cov = _cov(shape)
    rng = np.random.default_rng(0)
    x = rng.standard_normal(shape)
    dense = cov.to_dense()
    np.testing.assert_allclose((cov @ x).ravel(), dense @ x.ravel(), atol=1e-10)


@pytest.mark.parametrize("shape", [(32,), (8, 8)])
def test_covariance_spd(shape: tuple[int, ...]) -> None:
    dense = _cov(shape).to_dense()
    np.testing.assert_allclose(dense, dense.T, atol=1e-10)
    assert np.all(np.linalg.eigvalsh(dense) > 0.0)


@pytest.mark.parametrize("shape", [(16,), (8, 8), (4, 4, 4)])
def test_inverse_and_sqrt(shape: tuple[int, ...]) -> None:
    cov = _cov(shape)
    rng = np.random.default_rng(1)
    x = rng.standard_normal(shape)
    np.testing.assert_allclose(cov.apply_inverse(cov @ x), x, atol=1e-8)
    np.testing.assert_allclose(cov.apply_sqrt(cov.apply_sqrt(x)), cov @ x, atol=1e-8)
    np.testing.assert_allclose(cov.apply_inverse_sqrt(cov.apply_sqrt(x)), x, atol=1e-8)


def test_matmul_shape_validation() -> None:
    cov = _cov((8, 8))
    with pytest.raises(ValueError):
        cov @ np.zeros((8, 9))


def test_negative_spectrum_rejected() -> None:
    lat = Lattice((8,))
    with pytest.raises(ValueError):
        StationaryCovariance(lat, -np.ones(8))


def test_prior_sample_covariance_2d() -> None:
    lat = Lattice((8, 8))
    cov = StationaryCovariance(lat, kernel_spectrum(lat, Kernel.EXPONENTIAL, length_scale=0.2))
    rng = np.random.default_rng(3)
    draws = np.stack([cov.sample(rng).ravel() for _ in range(30_000)])
    emp = np.cov(draws, rowvar=False)
    # variance (diagonal) should match the dense covariance diagonal
    np.testing.assert_allclose(np.diag(emp), np.diag(cov.to_dense()), rtol=0.08)


def test_precision_is_abstract_subclass() -> None:
    cov = _cov((8,))
    prec = PosteriorPrecision(cov, np.ones(8))
    assert isinstance(prec, LinearOperator)
    assert prec.diagonal_preconditioner.shape == (8,)
