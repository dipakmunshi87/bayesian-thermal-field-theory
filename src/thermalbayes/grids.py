# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of thermalbayes. See the LICENSE file for the full GPL-3.0 text.
"""Periodic lattices in 1, 2 or 3 dimensions, and their Fourier structure.

Everything downstream (covariances, samplers, inference) is dimension-agnostic
because it is written against :class:`Lattice`, which hides the dimensionality
behind :func:`numpy.fft.fftn`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

Array: TypeAlias = npt.NDArray[np.float64]

__all__ = ["Lattice"]


@dataclass(frozen=True)
class Lattice:
    """A periodic cubic lattice with ``shape`` points per axis on a torus.

    Parameters
    ----------
    shape:
        Number of grid points along each axis, e.g. ``(256,)`` in 1-D,
        ``(128, 128)`` in 2-D, ``(64, 64, 64)`` in 3-D.
    box_size:
        Physical side length of the torus along each axis. A scalar (or a
        length-1 tuple) is broadcast to every axis.

    Raises
    ------
    ValueError
        If the dimensionality is not 1-3, any axis has fewer than 2 points, or
        ``box_size`` is non-positive or of the wrong length.

    Examples
    --------
    >>> lat = Lattice((4,), box_size=4.0)
    >>> lat.ndim, lat.size
    (1, 4)
    >>> lat.ring_distance.tolist()
    [0.0, 1.0, 2.0, 1.0]
    """

    shape: tuple[int, ...]
    box_size: tuple[float, ...] = field(default=(1.0,))

    def __post_init__(self) -> None:
        shape = tuple(int(n) for n in self.shape)
        if not 1 <= len(shape) <= 3:
            raise ValueError("only 1-, 2- and 3-D lattices are supported")
        if any(n < 2 for n in shape):
            raise ValueError(f"every axis needs >= 2 points, got {shape}")
        box = self.box_size
        if isinstance(box, (tuple, list)):
            values = tuple(float(b) for b in box)
            if len(values) == 1:  # a length-1 tuple broadcasts to every axis
                values = values * len(shape)
        else:
            values = (float(box),) * len(shape)
        box_tuple = values
        if len(box_tuple) != len(shape):
            raise ValueError("box_size must be a scalar or match the number of axes")
        if any(b <= 0.0 for b in box_tuple):
            raise ValueError("box_size entries must be positive")
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "box_size", box_tuple)

    @property
    def ndim(self) -> int:
        """Number of spatial dimensions (1, 2 or 3)."""
        return len(self.shape)

    @property
    def size(self) -> int:
        """Total number of grid points."""
        return int(np.prod(self.shape))

    @property
    def spacing(self) -> tuple[float, ...]:
        """Grid spacing ``Δx`` along each axis."""
        return tuple(b / n for b, n in zip(self.box_size, self.shape))

    @property
    def cell_volume(self) -> float:
        """Volume of one grid cell."""
        return float(np.prod(self.spacing))

    @cached_property
    def wavenumbers(self) -> tuple[Array, ...]:
        """Angular wavenumbers ``k`` along each axis (via :func:`numpy.fft.fftfreq`)."""
        return tuple(2.0 * np.pi * np.fft.fftfreq(n, d=dx) for n, dx in zip(self.shape, self.spacing))

    @cached_property
    def k_squared(self) -> Array:
        """``|k|²`` on the full d-dimensional frequency grid."""
        grids = np.meshgrid(*(k * k for k in self.wavenumbers), indexing="ij")
        return np.sum(grids, axis=0)

    @cached_property
    def ring_distance(self) -> Array:
        """Euclidean distance on the torus from the origin to every grid point."""
        per_axis = []
        for n, dx in zip(self.shape, self.spacing):
            index = np.arange(n)
            per_axis.append(np.minimum(index, n - index) * dx)
        grids = np.meshgrid(*(d * d for d in per_axis), indexing="ij")
        return np.sqrt(np.sum(grids, axis=0))

    def zeros(self) -> Array:
        """A field of zeros with this lattice's shape."""
        return np.zeros(self.shape)

    def __len__(self) -> int:
        return self.size

    def __repr__(self) -> str:
        return f"Lattice(shape={self.shape}, box_size={self.box_size})"
