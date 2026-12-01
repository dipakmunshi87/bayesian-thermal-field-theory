# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of thermalbayes. See the LICENSE file for the full GPL-3.0 text.
"""Power spectra for stationary Gaussian fields.

A stationary field is specified either by a *real-space kernel* (via the
Wiener--Khinchin theorem, the spectrum is the Fourier transform of the kernel)
or *directly in Fourier space* by a power spectrum ``P(k)``. Both routes return
an array of non-negative Fourier eigenvalues on the lattice, ready to construct
a :class:`thermalbayes.operators.StationaryCovariance`.

Notes chapter: 1 (from a parameter to a field) and 3 (the propagator).
"""

from __future__ import annotations

from enum import Enum
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

from .grids import Lattice

#: A real array of ``float64``.
Array: TypeAlias = npt.NDArray[np.float64]

__all__ = ["Kernel", "kernel_spectrum", "power_law_spectrum"]


class Kernel(Enum):
    """Isotropic stationary covariance kernels, as functions of separation ``r``.

    Members are called through :meth:`correlation`. The three kernels span a
    useful range of smoothness: ``SQUARED_EXPONENTIAL`` is infinitely smooth,
    ``MATERN32`` is once differentiable, and ``EXPONENTIAL`` is rough
    (Ornstein--Uhlenbeck).
    """

    SQUARED_EXPONENTIAL = "squared_exponential"
    EXPONENTIAL = "exponential"
    MATERN32 = "matern32"

    def correlation(self, r: Array | float, length_scale: float) -> Array:
        """Unit-variance correlation at separation ``r``.

        Parameters
        ----------
        r:
            Separation(s) at which to evaluate the correlation (scalar or array).
        length_scale:
            The correlation length; larger values give smoother, more correlated
            fields.

        Returns
        -------
        numpy.ndarray
            Correlation values in ``(0, 1]``, the same shape as ``r``.

        Raises
        ------
        ValueError
            If ``length_scale`` is not positive.

        Examples
        --------
        >>> float(Kernel.SQUARED_EXPONENTIAL.correlation(0.0, 1.0))
        1.0
        """
        if length_scale <= 0.0:
            raise ValueError(f"length_scale must be positive, got {length_scale!r}")
        u = np.abs(np.asarray(r, dtype=float)) / length_scale
        if self is Kernel.SQUARED_EXPONENTIAL:
            return np.exp(-0.5 * u * u)
        if self is Kernel.EXPONENTIAL:
            return np.exp(-u)
        if self is Kernel.MATERN32:
            s = np.sqrt(3.0) * u
            return (1.0 + s) * np.exp(-s)
        raise AssertionError(f"unhandled kernel {self!r}")  # pragma: no cover


def kernel_spectrum(
    lattice: Lattice, kernel: Kernel, *, length_scale: float, amplitude: float = 1.0
) -> Array:
    """Power spectrum of a stationary field defined by a real-space ``kernel``.

    By Wiener--Khinchin on the torus, the spectrum is the discrete Fourier
    transform of the kernel evaluated at the distance from the origin. Tiny
    negative values from floating-point error are clipped to zero.

    Parameters
    ----------
    lattice:
        The lattice on which the field is defined.
    kernel:
        The real-space covariance kernel.
    length_scale:
        The kernel's correlation length.
    amplitude:
        Overall variance scale (the real-space variance at zero separation).

    Returns
    -------
    numpy.ndarray
        A non-negative power spectrum of shape ``lattice.shape``.

    Raises
    ------
    ValueError
        If ``amplitude`` is not positive (``length_scale`` is checked by the
        kernel).
    """
    if amplitude <= 0.0:
        raise ValueError(f"amplitude must be positive, got {amplitude}")
    first_row = amplitude * kernel.correlation(lattice.ring_distance, length_scale)
    spectrum = np.fft.fftn(first_row).real
    return np.clip(spectrum, 0.0, None)


def power_law_spectrum(
    lattice: Lattice,
    *,
    amplitude: float = 1.0,
    index: float = 2.0,
    k_pivot: float = 1.0,
) -> Array:
    r"""A red power-law spectrum ``P(k) = amplitude · (1 + (|k|/k_pivot)²)^{−index/2}``.

    A cosmology-flavoured spectrum defined directly in Fourier space: finite
    power at ``k → 0`` (the ``+1`` regulates the largest scales) decaying as
    ``k^{−index}`` on small scales.

    Parameters
    ----------
    lattice:
        The lattice on which the field is defined.
    amplitude:
        Overall normalisation of the spectrum.
    index:
        The small-scale power-law slope ``index`` (steeper = smoother field).
    k_pivot:
        The pivot wavenumber separating the flat and power-law regimes.

    Returns
    -------
    numpy.ndarray
        A strictly positive power spectrum of shape ``lattice.shape``.

    Raises
    ------
    ValueError
        If ``amplitude`` or ``k_pivot`` is not positive.
    """
    if amplitude <= 0.0 or k_pivot <= 0.0:
        raise ValueError("amplitude and k_pivot must be positive")
    reduced = lattice.k_squared / (k_pivot * k_pivot)
    return amplitude * (1.0 + reduced) ** (-0.5 * index)
