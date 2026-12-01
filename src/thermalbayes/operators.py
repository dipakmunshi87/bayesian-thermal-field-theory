# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of thermalbayes. See the LICENSE file for the full GPL-3.0 text.
"""Linear operators on fields, diagonal in Fourier space where possible.

Operators act on real fields shaped like the lattice (``lattice.shape``), never
on flattened vectors, so the same code is natural in 1-D, 2-D and 3-D. Array
operations go through the active :mod:`thermalbayes.backend` (NumPy, JAX or
PyTorch), so these operators run on CPU or GPU unchanged. Every operator here is
symmetric; :class:`StationaryCovariance` and :class:`PosteriorPrecision` are
symmetric positive-definite and suitable for
:func:`thermalbayes.solvers.conjugate_gradient`.

Notes chapters: 1 (the field prior), 3 (the propagator / two-point function).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Final, TypeAlias

import numpy as np

from .backend import Backend, get_backend
from .grids import Lattice

#: A real field on a lattice (a NumPy/JAX/Torch array of ``lattice.shape``).
Array: TypeAlias = Any

__all__ = ["LinearOperator", "StationaryCovariance", "PosteriorPrecision"]


class LinearOperator(ABC):
    """Abstract base class for a symmetric linear operator on fields.

    Subclasses implement :meth:`matvec`; the operator is applied with
    ``op @ field``. Operators carry the :class:`~thermalbayes.grids.Lattice`
    they act on and the :class:`~thermalbayes.backend.Backend` they compute with.
    """

    #: The lattice this operator acts on; set by every concrete subclass.
    lattice: Lattice
    #: The array backend captured when the operator was constructed.
    xp: Backend

    @abstractmethod
    def matvec(self, x: Array) -> Array:
        """Apply the operator to a field ``x`` of shape ``lattice.shape``."""

    def __matmul__(self, x: Any) -> Array:
        """Apply the operator via ``op @ x``, validating the field shape.

        Raises
        ------
        ValueError
            If ``x`` does not have the operator's lattice shape.
        """
        vec = self.xp.asarray(x)
        if tuple(vec.shape) != self.lattice.shape:
            raise ValueError(f"expected field of shape {self.lattice.shape}, got {tuple(vec.shape)}")
        return self.matvec(vec)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(shape={self.lattice.shape}, backend={self.xp.name})"


class StationaryCovariance(LinearOperator):
    r"""A stationary (translation-invariant) covariance ``C``.

    A stationary covariance is diagonal in Fourier space, with diagonal given by
    the *power spectrum* ``P(k)`` (the propagator). Applying ``C``, ``C⁻¹`` and
    ``C^{±1/2}`` each cost one forward/inverse FFT pair, in any dimension and on
    any backend.

    Parameters
    ----------
    lattice:
        The lattice the field lives on.
    power_spectrum:
        Non-negative Fourier eigenvalues ``P(k)`` of shape ``lattice.shape``
        (e.g. from :func:`thermalbayes.spectra.kernel_spectrum`). Converted to
        the active backend on construction.

    Raises
    ------
    ValueError
        If ``power_spectrum`` has the wrong shape or any negative entry.

    Examples
    --------
    >>> import numpy as np
    >>> from thermalbayes import Lattice
    >>> from thermalbayes.spectra import Kernel, kernel_spectrum
    >>> lat = Lattice((16,))
    >>> C = StationaryCovariance(lat, kernel_spectrum(lat, Kernel.MATERN32, length_scale=0.2))
    >>> x = np.ones(lat.shape)
    >>> bool(np.allclose(C.xp.to_numpy(C.apply_inverse(C @ x)), x))
    True
    """

    #: Relative floor applied to the power spectrum to keep it strictly positive.
    _JITTER: Final = 1e-12

    def __init__(self, lattice: Lattice, power_spectrum: Any) -> None:
        spectrum = np.asarray(power_spectrum, dtype=np.float64)
        if spectrum.shape != lattice.shape:
            raise ValueError(f"power spectrum must have shape {lattice.shape}")
        if np.any(spectrum < 0.0):
            raise ValueError("power spectrum must be non-negative")
        spectrum = np.maximum(spectrum, self._JITTER * float(spectrum.max()))
        self.lattice = lattice
        self.xp = get_backend()
        self._lam: Array = self.xp.asarray(spectrum)

    @property
    def power_spectrum(self) -> Array:
        """The (floored) Fourier eigenvalues ``P(k)`` as a backend array."""
        return self._lam

    def matvec(self, x: Array) -> Array:
        """Apply ``C`` via ``ifft(P · fft(x))``."""
        xp = self.xp
        return xp.real(xp.ifftn(self._lam * xp.fftn(x)))

    def apply_inverse(self, x: Array) -> Array:
        """Apply ``C⁻¹`` — the inverse propagator / free-action Hessian."""
        xp = self.xp
        return xp.real(xp.ifftn(xp.fftn(x) / self._lam))

    def apply_sqrt(self, x: Array) -> Array:
        """Apply ``C^{1/2}`` (maps white noise to a prior sample)."""
        xp = self.xp
        return xp.real(xp.ifftn(xp.sqrt(self._lam) * xp.fftn(x)))

    def apply_inverse_sqrt(self, x: Array) -> Array:
        """Apply ``C^{-1/2}`` — the whitening transform."""
        xp = self.xp
        return xp.real(xp.ifftn(xp.fftn(x) / xp.sqrt(self._lam)))

    def sample(self, rng: np.random.Generator) -> Array:
        """Draw a realisation from the zero-mean prior ``N(0, C)``.

        Parameters
        ----------
        rng:
            A NumPy random generator; noise is drawn here and moved to the
            backend so results are reproducible across backends.
        """
        return self.apply_sqrt(self.xp.white_noise(self.lattice.shape, rng))

    def scaled(self, amplitude: float) -> StationaryCovariance:
        """Return a new covariance with the spectrum scaled by ``amplitude`` (the coupling).

        Raises
        ------
        ValueError
            If ``amplitude`` is not positive.
        """
        if amplitude <= 0.0:
            raise ValueError("amplitude must be positive")
        return StationaryCovariance(self.lattice, self.xp.to_numpy(self._lam) * amplitude)

    def to_dense(self) -> np.ndarray:
        """Materialise the dense covariance matrix (small lattices / tests only)."""
        n = self.lattice.size
        basis = np.eye(n).reshape((n, *self.lattice.shape))
        columns = [self.xp.to_numpy(self.matvec(self.xp.asarray(basis[i]))).ravel() for i in range(n)]
        return np.stack(columns, axis=1)


class PosteriorPrecision(LinearOperator):
    r"""The posterior precision ``Σ⁻¹ = C⁻¹ + W`` of a Gaussian field problem.

    ``W`` is the diagonal per-cell inverse-variance ``Rᵀ N⁻¹ R`` of the
    likelihood. Symmetric positive-definite — ideal for conjugate gradient.

    Parameters
    ----------
    covariance:
        The prior covariance ``C``.
    data_weight:
        A non-negative field ``W`` of shape ``covariance.lattice.shape``.

    Raises
    ------
    ValueError
        If ``data_weight`` has the wrong shape or any negative entry.
    """

    def __init__(self, covariance: StationaryCovariance, data_weight: Any) -> None:
        weight = np.asarray(data_weight, dtype=np.float64)
        if weight.shape != covariance.lattice.shape:
            raise ValueError("data_weight must match the lattice shape")
        if np.any(weight < 0.0):
            raise ValueError("data_weight must be non-negative")
        self.lattice = covariance.lattice
        self.xp = covariance.xp
        self.covariance = covariance
        self._weight = self.xp.asarray(weight)

    def matvec(self, x: Array) -> Array:
        """Apply ``Σ⁻¹ x = C⁻¹ x + W·x``."""
        return self.covariance.apply_inverse(x) + self._weight * x

    @property
    def diagonal_preconditioner(self) -> Array:
        r"""A Jacobi preconditioner ``M⁻¹ ≈ diag(Σ⁻¹)^{-1}`` for conjugate gradient."""
        xp = self.xp
        mean_inv = xp.to_float(xp.mean(1.0 / self.covariance.power_spectrum))
        return 1.0 / (mean_inv + self._weight)
