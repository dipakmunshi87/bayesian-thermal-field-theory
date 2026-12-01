# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of thermalbayes. See the LICENSE file for the full GPL-3.0 text.
"""Gaussian field inference: the Wiener filter, evidence and empirical Bayes.

Notes chapters: 2 (partition function = evidence), 3 (the free field and the
Wiener filter), 4 (temperature as a tempering parameter), 6 (saddle point,
Laplace, and the Occam factor).

Given data ``d = R s + n`` with a stationary Gaussian prior on ``s`` and
homogeneous Gaussian noise, the posterior is ``N(m, Σ)`` with

    Σ⁻¹ = C⁻¹ + Rᵀ N⁻¹ R,     m = Σ Rᵀ N⁻¹ d.

``R`` is a binary mask (missing-data / inpainting), so ``Rᵀ N⁻¹ R`` is a
diagonal per-cell weight and the problem is solved matrix-free by conjugate
gradient on the active backend. The log-evidence is closed-form when all cells
are observed and a dense solve otherwise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Final, TypeAlias

import numpy as np

from .operators import PosteriorPrecision, StationaryCovariance
from .solvers import CGResult, conjugate_gradient

Array: TypeAlias = Any
BoolArray: TypeAlias = Any

_LOG_TWO_PI: Final = math.log(2.0 * math.pi)
_DENSE_LIMIT: Final = 4096  # refuse dense evidence above this many cells

__all__ = ["FieldInference"]


@dataclass(frozen=True)
class FieldInference:
    """A masked, noisy Gaussian-field inference problem and its posterior.

    Parameters
    ----------
    prior:
        Prior covariance ``C`` (also fixes the array backend).
    noise_variance:
        Homogeneous observational noise variance ``σ²`` (``N = σ² I``).
    observed:
        Boolean mask (NumPy); ``True`` where a data point exists.
    data:
        Full-length data (NumPy); entries where ``observed`` is ``True`` are used.
    """

    prior: StationaryCovariance
    noise_variance: float
    observed: BoolArray
    data: Array

    def __post_init__(self) -> None:
        shape = self.prior.lattice.shape
        observed = np.asarray(self.observed, dtype=bool)
        data = np.asarray(self.data, dtype=np.float64)
        if self.noise_variance <= 0.0:
            raise ValueError("noise_variance must be positive")
        if observed.shape != shape or data.shape != shape:
            raise ValueError("observed and data must match the lattice shape")
        if not observed.any():
            raise ValueError("at least one cell must be observed")
        object.__setattr__(self, "observed", observed)
        object.__setattr__(self, "data", data)

    @property
    def fully_observed(self) -> bool:
        """True when every lattice cell carries data."""
        return bool(self.observed.all())

    @property
    def data_weight(self) -> np.ndarray:
        """Diagonal of ``Rᵀ N⁻¹ R`` (inverse variance where observed), as NumPy."""
        return self.observed.astype(np.float64) / self.noise_variance

    @cached_property
    def _data_x(self) -> Array:
        return self.prior.xp.asarray(self.data)

    @cached_property
    def _weight_x(self) -> Array:
        return self.prior.xp.asarray(self.data_weight)

    @cached_property
    def precision(self) -> PosteriorPrecision:
        """The posterior precision operator ``Σ⁻¹``."""
        return PosteriorPrecision(self.prior, self.data_weight)

    def _source(self) -> Array:
        return self._weight_x * self._data_x

    def posterior_mean(
        self, *, tol: float = 1e-10, max_iter: int | None = None, precondition: bool = True
    ) -> tuple[Array, CGResult]:
        """Wiener-filter reconstruction: the posterior mean field.

        Solves ``Σ⁻¹ m = Rᵀ N⁻¹ d`` by (optionally preconditioned) conjugate
        gradient, never forming a dense matrix.

        Parameters
        ----------
        tol:
            Relative residual tolerance for the solver.
        max_iter:
            Iteration cap (defaults to ``10 × lattice size``).
        precondition:
            Whether to use the Jacobi preconditioner (recommended for stiff spectra).

        Returns
        -------
        (mean, info) : tuple[array, CGResult]
            The posterior mean field and the solver diagnostics.

        Raises
        ------
        thermalbayes.solvers.ConvergenceError
            If the solver does not converge within ``max_iter``.
        """
        pre = self.precision.diagonal_preconditioner if precondition else None
        return conjugate_gradient(
            self.precision, self._source(), tol=tol, max_iter=max_iter, preconditioner=pre
        )

    def posterior_sample(
        self, rng: np.random.Generator, *, tol: float = 1e-10, max_iter: int | None = None
    ) -> Array:
        """Draw one exact sample from the Gaussian posterior ``N(m, Σ)``.

        Builds ``w ~ N(0, Σ⁻¹)`` from white noise, solves ``Σ⁻¹ u = w`` so that
        ``u ~ N(0, Σ)``, and adds the posterior mean.

        Parameters
        ----------
        rng:
            A NumPy random generator, passed explicitly for reproducibility.
        tol, max_iter:
            Passed through to the inner conjugate-gradient solves.

        Returns
        -------
        array
            A posterior sample field of shape ``lattice.shape``.
        """
        xp = self.prior.xp
        shape = self.prior.lattice.shape
        mean, _ = self.posterior_mean(tol=tol, max_iter=max_iter)
        xi_prior = self.prior.apply_inverse_sqrt(xp.white_noise(shape, rng))
        xi_data = xp.sqrt(self._weight_x) * xp.white_noise(shape, rng)
        pre = self.precision.diagonal_preconditioner
        fluctuation, _ = conjugate_gradient(
            self.precision, xi_prior + xi_data, tol=tol, max_iter=max_iter, preconditioner=pre
        )
        return mean + fluctuation

    def log_evidence(self, *, prior: StationaryCovariance | None = None) -> float:
        """Exact log-evidence ``log p(d)`` — the negative free energy ``−F``.

        Closed-form spectral expression when every cell is observed, dense
        Cholesky solve on the observed sub-block otherwise.

        Parameters
        ----------
        prior:
            An alternative prior covariance to score (used by
            :meth:`estimate_amplitude`); defaults to this problem's prior.

        Returns
        -------
        float
            The log marginal likelihood of the data.

        Raises
        ------
        ValueError
            If a dense evaluation is required but the lattice exceeds the dense
            cell limit.
        """
        cov = prior if prior is not None else self.prior
        if self.fully_observed:
            return self._log_evidence_spectral(cov)
        return self._log_evidence_dense(cov)

    def _log_evidence_spectral(self, cov: StationaryCovariance) -> float:
        xp = cov.xp
        marginal = cov.power_spectrum + self.noise_variance  # eigenvalues of C + N
        transform = xp.fftn(xp.asarray(self.data))
        n = self.prior.lattice.size
        quad = xp.to_float(xp.sum(xp.abs(transform) ** 2 / marginal)) / n
        log_det = xp.to_float(xp.sum(xp.log(marginal)))
        return -0.5 * (quad + log_det + n * _LOG_TWO_PI)

    def _log_evidence_dense(self, cov: StationaryCovariance) -> float:
        if self.prior.lattice.size > _DENSE_LIMIT:
            raise ValueError(
                "dense evidence for partially observed fields is limited to "
                f"{_DENSE_LIMIT} cells; this lattice has {self.prior.lattice.size}"
            )
        idx = np.flatnonzero(self.observed.ravel())
        dense = cov.to_dense()[np.ix_(idx, idx)]
        marginal = dense + self.noise_variance * np.eye(idx.size)
        d_obs = self.data.ravel()[idx]
        chol = np.linalg.cholesky(marginal)
        alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, d_obs))
        log_det = 2.0 * float(np.log(np.diag(chol)).sum())
        return -0.5 * (float(d_obs @ alpha) + log_det + idx.size * _LOG_TWO_PI)

    def estimate_amplitude(self, *, bracket: tuple[float, float] = (1e-3, 1e3), tol: float = 1e-4) -> float:
        """Empirical-Bayes (type-II ML) estimate of a global prior amplitude.

        Maximises the evidence over an overall scaling ``A`` of the prior power
        spectrum by golden-section search in ``log A`` — promoting a coupling to
        an inferred quantity.

        Parameters
        ----------
        bracket:
            ``(A_min, A_max)`` search interval (searched in log-space).
        tol:
            Convergence tolerance on ``log A``.

        Returns
        -------
        float
            The amplitude that maximises the evidence.
        """
        inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
        lo, hi = math.log(bracket[0]), math.log(bracket[1])

        def neg_evidence(log_a: float) -> float:
            return -self.log_evidence(prior=self.prior.scaled(math.exp(log_a)))

        c, d = hi - inv_phi * (hi - lo), lo + inv_phi * (hi - lo)
        fc, fd = neg_evidence(c), neg_evidence(d)
        while (hi - lo) > tol:
            if fc < fd:
                hi, d, fd = d, c, fc
                c = hi - inv_phi * (hi - lo)
                fc = neg_evidence(c)
            else:
                lo, c, fc = c, d, fd
                d = lo + inv_phi * (hi - lo)
                fd = neg_evidence(d)
        return math.exp(0.5 * (lo + hi))
