# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of thermalbayes. See the LICENSE file for the full GPL-3.0 text.
"""Iterative linear solvers that operate directly on fields.

The conjugate-gradient routine works for any symmetric positive-definite
:class:`~thermalbayes.operators.LinearOperator`, in any dimension, on any
backend (NumPy/JAX/PyTorch), with an optional diagonal (Jacobi) preconditioner
for stiff spectra.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, TypeAlias

from .operators import LinearOperator

Array: TypeAlias = Any

__all__ = ["conjugate_gradient", "CGResult", "ConvergenceError"]


class ConvergenceError(RuntimeError):
    """Raised when an iterative solver fails to reach its tolerance in time."""


@dataclass(frozen=True, slots=True)
class CGResult:
    """Diagnostics returned alongside a conjugate-gradient solution.

    Attributes
    ----------
    iterations:
        Number of iterations performed.
    residual:
        The final absolute residual norm ``‖A x − b‖``.
    converged:
        Whether the relative tolerance was met (always ``True`` when returned;
        failure raises :class:`ConvergenceError` instead).
    """

    iterations: int
    residual: float
    converged: bool


def conjugate_gradient(
    operator: LinearOperator,
    rhs: Array,
    *,
    tol: float = 1e-10,
    max_iter: int | None = None,
    preconditioner: Array | None = None,
) -> tuple[Array, CGResult]:
    """Solve ``operator @ x = rhs`` by (preconditioned) conjugate gradient.

    Parameters
    ----------
    operator:
        A symmetric positive-definite operator acting on fields.
    rhs:
        Right-hand side field, shaped like the lattice.
    tol:
        Relative residual tolerance ``‖r‖ / ‖rhs‖``.
    max_iter:
        Iteration cap (defaults to ``10 × lattice size``).
    preconditioner:
        Optional field ``M⁻¹`` applied element-wise (a diagonal preconditioner).

    Returns
    -------
    (solution, result) : tuple[array, CGResult]
        The solution field and solver diagnostics.

    Raises
    ------
    ConvergenceError
        If the tolerance is not reached within ``max_iter`` iterations.
    """
    xp = operator.xp
    rhs = xp.asarray(rhs)
    size = 1
    for dim in rhs.shape:
        size *= int(dim)
    limit = max_iter if max_iter is not None else 10 * size
    scale = math.sqrt(xp.dot(rhs, rhs)) or 1.0

    def precondition(r: Array) -> Array:
        return r if preconditioner is None else preconditioner * r

    x = xp.zeros_like(rhs)
    residual = rhs  # rhs - operator @ x, with x = 0
    z = precondition(residual)
    direction = z
    rz_old = xp.dot(residual, z)

    for iteration in range(1, limit + 1):
        a_dir = operator @ direction
        step = rz_old / xp.dot(direction, a_dir)
        x = x + step * direction
        residual = residual - step * a_dir
        res_norm = math.sqrt(xp.dot(residual, residual))
        if res_norm <= tol * scale:
            return x, CGResult(iteration, res_norm, True)
        z = precondition(residual)
        rz_new = xp.dot(residual, z)
        direction = z + (rz_new / rz_old) * direction
        rz_old = rz_new

    raise ConvergenceError(
        f"conjugate gradient did not converge in {limit} iterations "
        f"(residual {math.sqrt(xp.dot(residual, residual)):.2e}, tol {tol:.2e})"
    )
