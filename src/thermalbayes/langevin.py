# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of thermalbayes. See the LICENSE file for the full GPL-3.0 text.
"""The interacting scalar (φ⁴) field theory and its Langevin sampler.

Notes chapters: 7 (interactions: non-Gaussian priors), 8 (spontaneous symmetry
breaking: a phase transition in inference), 11 (first-order transitions and
metastability), 26 (SGLD and ensembles as posterior sampling).

This is the "hard" example: a genuinely non-Gaussian thermal field theory whose
Boltzmann weight ``e^{−S[φ]}`` is sampled by (Metropolis-adjusted) Langevin
dynamics — the same algorithm that, with ``S = −log posterior``, is Langevin
MCMC. The lattice action in ``d`` dimensions is

    S[φ] = Σ_x [ ½ Σ_μ (φ_{x+μ} − φ_x)²  +  ½ m² φ_x²  +  (g/4) φ_x⁴ ].

For ``m² < 0`` the symmetry ``φ → −φ`` is spontaneously broken and the field
develops a non-zero magnetisation: a second-order phase transition, which the
scan helper below maps out. All array work goes through the active backend, so
the ``action`` and ``gradient`` are pure functions suitable for ``jax.jit`` or
``torch.compile``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TypeAlias

import numpy as np

from .backend import Backend, get_backend
from .grids import Lattice

Array: TypeAlias = Any

__all__ = ["ScalarFieldTheory", "LangevinSampler", "SamplerDiagnostics", "scan_magnetisation"]


def _laplacian(xp: Backend, phi: Array) -> Array:
    """Lattice Laplacian ``Σ_μ (φ_{x+μ} + φ_{x−μ} − 2φ_x)`` on the torus."""
    out = -2.0 * phi.ndim * phi
    for axis in range(phi.ndim):
        out = out + xp.roll(phi, 1, axis) + xp.roll(phi, -1, axis)
    return out


@dataclass(frozen=True)
class ScalarFieldTheory:
    """A lattice ``φ⁴`` scalar field theory.

    Parameters
    ----------
    lattice:
        The spatial lattice.
    mass_sq:
        The bare mass-squared ``m²`` (negative drives symmetry breaking).
    coupling:
        The quartic coupling ``g ≥ 0`` (``g = 0`` is the free/Gaussian theory).

    Raises
    ------
    ValueError
        If ``coupling`` is negative (the action would be unbounded below).
    """

    lattice: Lattice
    mass_sq: float
    coupling: float = 0.0
    xp: Backend = field(default=None, repr=False, compare=False)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.coupling < 0.0:
            raise ValueError("coupling g must be non-negative for a bounded action")
        if self.xp is None:
            object.__setattr__(self, "xp", get_backend())

    def action(self, phi: Array) -> float:
        """Total Euclidean action ``S[φ]`` of a field configuration.

        Parameters
        ----------
        phi:
            A field configuration of shape ``lattice.shape``.

        Returns
        -------
        float
            The action ``S[φ]`` (kinetic + potential energy of the lattice field).
        """
        xp = self.xp
        phi = xp.asarray(phi)
        kinetic = 0.0
        for axis in range(phi.ndim):
            diff = xp.roll(phi, -1, axis) - phi
            kinetic += 0.5 * xp.to_float(xp.sum(diff * diff))
        potential = xp.to_float(xp.sum(0.5 * self.mass_sq * phi**2 + 0.25 * self.coupling * phi**4))
        return kinetic + potential

    def gradient(self, phi: Array) -> Array:
        """Force ``∂S/∂φ`` driving the Langevin dynamics.

        This is ``−Δφ + m²φ + g φ³`` (lattice Laplacian ``Δ``), verified against
        a finite-difference of :meth:`action` in the test-suite.

        Parameters
        ----------
        phi:
            A field configuration of shape ``lattice.shape``.

        Returns
        -------
        array
            The gradient field ``∂S/∂φ``, same shape as ``phi``.
        """
        xp = self.xp
        phi = xp.asarray(phi)
        return -_laplacian(xp, phi) + self.mass_sq * phi + self.coupling * phi**3

    def magnetisation(self, phi: Array) -> float:
        """Volume-averaged field ``M = (1/V) Σ_x φ_x`` (the order parameter)."""
        return self.xp.to_float(self.xp.mean(self.xp.asarray(phi)))


@dataclass(frozen=True, slots=True)
class SamplerDiagnostics:
    """Summary statistics from a Langevin run.

    Attributes
    ----------
    acceptance:
        Fraction of proposed steps accepted (MALA).
    abs_magnetisation:
        Monte-Carlo estimate of the order parameter ``⟨|M|⟩``.
    susceptibility:
        ``V · Var(M)`` — peaks near a continuous phase transition.
    n_samples:
        Number of (post-burn-in, thinned) samples the estimates are based on.
    """

    acceptance: float
    abs_magnetisation: float
    susceptibility: float
    n_samples: int


class LangevinSampler:
    """Metropolis-adjusted Langevin (MALA) sampler for ``e^{−S[φ]}``.

    With ``metropolis=False`` it is plain unadjusted Langevin (Euler–Maruyama),
    which is biased at finite step size; the default MALA correction makes the
    stationary distribution exactly ``e^{−S}``.

    Parameters
    ----------
    theory:
        The field theory whose Boltzmann weight is sampled.
    step_size:
        The Langevin time step ``dt``.
    metropolis:
        Whether to apply the Metropolis accept/reject correction.

    Raises
    ------
    ValueError
        If ``step_size`` is not positive.
    """

    def __init__(
        self, theory: ScalarFieldTheory, *, step_size: float = 0.01, metropolis: bool = True
    ) -> None:
        if step_size <= 0.0:
            raise ValueError("step_size must be positive")
        self.theory = theory
        self.xp = theory.xp
        self.step_size = step_size
        self.metropolis = metropolis

    def _proposal_logq(self, origin: Array, target: Array, grad_origin: Array) -> float:
        dt = self.step_size
        resid = target - origin + dt * grad_origin
        return -self.xp.to_float(self.xp.sum(resid * resid)) / (4.0 * dt)

    def step(self, phi: Array, rng: np.random.Generator) -> tuple[Array, bool]:
        """Advance the field by one (Metropolis-adjusted) Langevin step.

        Parameters
        ----------
        phi:
            The current field configuration.
        rng:
            A NumPy random generator, passed explicitly for reproducibility.

        Returns
        -------
        (phi_new, accepted) : tuple[array, bool]
            The next configuration and whether the proposal was accepted (always
            ``True`` for unadjusted Langevin).
        """
        xp = self.xp
        dt = self.step_size
        grad = self.theory.gradient(phi)
        noise = xp.white_noise(tuple(phi.shape), rng)
        proposal = phi - dt * grad + np.sqrt(2.0 * dt) * noise
        if not self.metropolis:
            return proposal, True
        grad_prop = self.theory.gradient(proposal)
        log_accept = (
            -(self.theory.action(proposal) - self.theory.action(phi))
            + self._proposal_logq(proposal, phi, grad_prop)
            - self._proposal_logq(phi, proposal, grad)
        )
        if np.log(rng.random()) < log_accept:
            return proposal, True
        return phi, False

    def run(
        self,
        rng: np.random.Generator,
        *,
        n_steps: int = 4000,
        burn_in: int = 1000,
        thin: int = 10,
        phi0: Array | None = None,
    ) -> tuple[np.ndarray, SamplerDiagnostics]:
        """Run the chain and return the magnetisation series and diagnostics.

        Parameters
        ----------
        rng:
            A NumPy random generator, passed explicitly for reproducibility.
        n_steps:
            Total number of Langevin steps.
        burn_in:
            Number of initial steps to discard before recording samples.
        thin:
            Record one sample every ``thin`` steps after burn-in.
        phi0:
            Optional initial field; defaults to all zeros (the symmetric point).

        Returns
        -------
        (series, diagnostics) : tuple[numpy.ndarray, SamplerDiagnostics]
            The recorded magnetisation time series (NumPy) and summary diagnostics.
        """
        shape = self.theory.lattice.shape
        phi = self.xp.zeros(shape) if phi0 is None else self.xp.asarray(phi0)
        accepted = 0
        mags: list[float] = []
        for step in range(n_steps):
            phi, ok = self.step(phi, rng)
            accepted += int(ok)
            if step >= burn_in and (step - burn_in) % thin == 0:
                mags.append(self.theory.magnetisation(phi))
        series = np.asarray(mags)
        volume = self.theory.lattice.size
        susceptibility = volume * float(np.var(series)) if series.size else 0.0
        diagnostics = SamplerDiagnostics(
            acceptance=accepted / n_steps,
            abs_magnetisation=float(np.mean(np.abs(series))) if series.size else 0.0,
            susceptibility=susceptibility,
            n_samples=series.size,
        )
        return series, diagnostics


def scan_magnetisation(
    lattice: Lattice,
    mass_sq_values: Any,
    *,
    coupling: float = 1.0,
    step_size: float = 0.01,
    n_steps: int = 3000,
    burn_in: int = 800,
    thin: int = 10,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Scan ``m²`` and return the order parameter and susceptibility.

    Parameters
    ----------
    lattice:
        The spatial lattice.
    mass_sq_values:
        The ``m²`` values to scan.
    coupling, step_size, n_steps, burn_in, thin:
        Theory and sampler settings (see :class:`LangevinSampler`).
    seed:
        Base random seed; run ``i`` uses ``seed + i``.

    Returns
    -------
    dict[str, numpy.ndarray]
        Keys ``mass_sq``, ``abs_magnetisation``, ``susceptibility`` and
        ``acceptance`` — the raw material for a phase-transition plot.
    """
    mass_values = np.atleast_1d(np.asarray(mass_sq_values, dtype=float))
    mag = np.empty_like(mass_values)
    chi = np.empty_like(mass_values)
    acc = np.empty_like(mass_values)
    for i, m2 in enumerate(mass_values):
        theory = ScalarFieldTheory(lattice, mass_sq=float(m2), coupling=coupling)
        sampler = LangevinSampler(theory, step_size=step_size)
        rng = np.random.default_rng(seed + i)
        _, diag = sampler.run(rng, n_steps=n_steps, burn_in=burn_in, thin=thin)
        mag[i], chi[i], acc[i] = diag.abs_magnetisation, diag.susceptibility, diag.acceptance
    return {
        "mass_sq": mass_values,
        "abs_magnetisation": mag,
        "susceptibility": chi,
        "acceptance": acc,
    }
