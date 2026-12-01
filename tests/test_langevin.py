# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of thermalbayes. See the LICENSE file for the full GPL-3.0 text.
from __future__ import annotations

import numpy as np
import pytest

from thermalbayes import LangevinSampler, Lattice, ScalarFieldTheory, scan_magnetisation


@pytest.mark.parametrize("shape", [(16,), (6, 6)])
def test_gradient_matches_finite_difference(shape: tuple[int, ...]) -> None:
    lat = Lattice(shape)
    theory = ScalarFieldTheory(lat, mass_sq=0.7, coupling=0.9)
    rng = np.random.default_rng(0)
    phi = rng.standard_normal(shape)
    grad = theory.gradient(phi)
    eps = 1e-6
    for idx in [(0,) * len(shape), tuple(s // 2 for s in shape)]:
        bump = np.zeros(shape)
        bump[idx] = eps
        fd = (theory.action(phi + bump) - theory.action(phi - bump)) / (2 * eps)
        assert grad[idx] == pytest.approx(fd, rel=1e-4, abs=1e-5)


def test_action_is_nonnegative_for_stable_theory() -> None:
    lat = Lattice((10, 10))
    theory = ScalarFieldTheory(lat, mass_sq=1.0, coupling=0.5)
    rng = np.random.default_rng(1)
    assert theory.action(rng.standard_normal(lat.shape)) >= 0.0


def test_negative_coupling_rejected() -> None:
    with pytest.raises(ValueError):
        ScalarFieldTheory(Lattice((8,)), mass_sq=1.0, coupling=-1.0)


def test_mala_acceptance_is_reasonable() -> None:
    lat = Lattice((8, 8))
    sampler = LangevinSampler(ScalarFieldTheory(lat, -0.4, 1.0), step_size=0.02)
    _, diag = sampler.run(np.random.default_rng(2), n_steps=1000, burn_in=200, thin=5)
    assert 0.4 < diag.acceptance <= 1.0
    assert diag.n_samples > 0


def test_free_field_langevin_reproduces_variance() -> None:
    # A free (g=0) massive field has a known stationary variance per mode; check
    # the real-space variance against the exact Gaussian equilibrium.
    lat = Lattice((12,))
    m2 = 2.0
    theory = ScalarFieldTheory(lat, mass_sq=m2, coupling=0.0)
    sampler = LangevinSampler(theory, step_size=0.02)
    rng = np.random.default_rng(5)
    phi = lat.zeros()
    samples = []
    for step in range(6000):
        phi, _ = sampler.step(phi, rng)
        if step > 1500 and step % 10 == 0:
            samples.append(phi.copy())
    field_var = float(np.var(np.stack(samples)))
    # exact: var = (1/N) Σ_k 1/(m² + k̂²), k̂² = 2(1-cos k) lattice dispersion
    k = 2 * np.pi * np.fft.fftfreq(lat.shape[0])
    khat2 = 2 * (1 - np.cos(k))
    exact = float(np.mean(1.0 / (m2 + khat2)))
    assert field_var == pytest.approx(exact, rel=0.15)


@pytest.mark.slow
def test_phase_transition_scan_is_monotone_trend() -> None:
    lat = Lattice((12, 12))
    scan = scan_magnetisation(lat, [1.0, 0.0, -1.0, -2.0], coupling=1.0, n_steps=1500, burn_in=400, thin=10)
    mag = scan["abs_magnetisation"]
    # ordered-phase magnetisation (m² very negative) exceeds the symmetric phase
    assert mag[-1] > mag[0]
