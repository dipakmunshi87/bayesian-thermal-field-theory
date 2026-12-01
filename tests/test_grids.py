# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of thermalbayes. See the LICENSE file for the full GPL-3.0 text.
from __future__ import annotations

import numpy as np
import pytest

from thermalbayes import Lattice


@pytest.mark.parametrize("shape", [(8,), (4, 4), (3, 4, 5)])
def test_shapes_and_sizes(shape: tuple[int, ...]) -> None:
    lat = Lattice(shape)
    assert lat.ndim == len(shape)
    assert lat.size == int(np.prod(shape))
    assert lat.zeros().shape == shape
    assert len(lat) == lat.size


def test_box_size_scalar_broadcasts() -> None:
    lat = Lattice((4, 8), box_size=2.0)
    assert lat.box_size == (2.0, 2.0)
    assert lat.spacing == (0.5, 0.25)


def test_box_size_per_axis() -> None:
    lat = Lattice((4, 8), box_size=(2.0, 4.0))
    assert lat.spacing == (0.5, 0.5)
    assert lat.cell_volume == pytest.approx(0.25)


def test_ring_distance_1d() -> None:
    lat = Lattice((4,), box_size=4.0)
    np.testing.assert_allclose(lat.ring_distance, [0.0, 1.0, 2.0, 1.0])


def test_ring_distance_is_nonnegative_and_zero_at_origin() -> None:
    lat = Lattice((6, 6))
    d = lat.ring_distance
    assert d[0, 0] == 0.0
    assert np.all(d >= 0.0)


def test_k_squared_matches_manual() -> None:
    lat = Lattice((4, 4), box_size=1.0)
    k = 2 * np.pi * np.fft.fftfreq(4, d=0.25)
    expected = k[:, None] ** 2 + k[None, :] ** 2
    np.testing.assert_allclose(lat.k_squared, expected)


@pytest.mark.parametrize("shape", [(1,), (4, 1), (2, 2, 2, 2)])
def test_invalid_shapes_rejected(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        Lattice(shape)


def test_bad_box_size_rejected() -> None:
    with pytest.raises(ValueError):
        Lattice((4, 4), box_size=(1.0, 2.0, 3.0))
    with pytest.raises(ValueError):
        Lattice((4,), box_size=-1.0)
