# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of thermalbayes. See the LICENSE file for the full GPL-3.0 text.
from __future__ import annotations

import numpy as np
import pytest

from thermalbayes import Lattice
from thermalbayes.spectra import Kernel, kernel_spectrum, power_law_spectrum


@pytest.mark.parametrize("kernel", list(Kernel))
def test_correlation_unit_and_monotone(kernel: Kernel) -> None:
    r = np.linspace(0, 4, 40)
    c = kernel.correlation(r, length_scale=1.0)
    assert c[0] == pytest.approx(1.0)
    assert np.all(np.diff(c) <= 1e-12)


@pytest.mark.parametrize("shape", [(32,), (8, 8), (4, 4, 4)])
def test_kernel_spectrum_is_nonnegative(shape: tuple[int, ...]) -> None:
    lat = Lattice(shape)
    p = kernel_spectrum(lat, Kernel.MATERN32, length_scale=0.1)
    assert p.shape == shape
    assert np.all(p >= 0.0)


def test_power_law_is_red() -> None:
    lat = Lattice((64,))
    p = power_law_spectrum(lat, amplitude=1.0, index=2.0, k_pivot=1.0)
    # most power at the largest scale (k = 0 mode)
    assert p.ravel()[0] == pytest.approx(p.max())
    assert np.all(p > 0.0)


def test_bad_parameters_rejected() -> None:
    lat = Lattice((8,))
    with pytest.raises(ValueError):
        kernel_spectrum(lat, Kernel.EXPONENTIAL, length_scale=-1.0)
    with pytest.raises(ValueError):
        power_law_spectrum(lat, amplitude=-1.0)
