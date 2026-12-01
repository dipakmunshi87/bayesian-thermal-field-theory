# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of thermalbayes. See the LICENSE file for the full GPL-3.0 text.
"""Physics-explaining plots. ``matplotlib`` is imported lazily so the core
package has no hard plotting dependency (install the ``plot`` extra to use these).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:  # pragma: no cover
    from matplotlib.figure import Figure

Array: TypeAlias = npt.NDArray[np.float64]

_BLUE, _RED, _GREEN, _INK = "#2b4c7e", "#b0243a", "#2e7d32", "#1a202c"

__all__ = ["plot_1d_reconstruction", "plot_2d_inpainting", "plot_phase_transition"]


def _plt() -> Any:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("plotting requires matplotlib; install the 'plot' extra") from exc
    return plt


def plot_1d_reconstruction(
    truth: Array, observed: npt.NDArray[np.bool_], data: Array, mean: Array, band: Array
) -> Figure:
    """Truth, noisy data, Wiener reconstruction and a ±1σ posterior band.

    Array arguments may come from any backend; they are converted to NumPy here.
    """
    from .backend import to_numpy

    plt = _plt()
    truth, data, mean, band = (to_numpy(a) for a in (truth, data, mean, band))
    observed = np.asarray(observed)
    x = np.arange(truth.size)
    idx = np.flatnonzero(observed)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.fill_between(x, mean - band, mean + band, color=_BLUE, alpha=0.2, label="±1σ posterior")
    ax.plot(x, truth, color=_INK, lw=1.3, label="truth")
    ax.plot(x, mean, color=_RED, lw=1.6, label="Wiener reconstruction")
    ax.plot(idx, data[idx], ".", color=_GREEN, ms=5, label="noisy data")
    ax.set_xlabel("grid index")
    ax.set_ylabel("field value")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def plot_2d_inpainting(truth: Array, masked: Array, mean: Array) -> Figure:
    """Side-by-side truth / masked data / reconstruction for a 2-D field."""
    from .backend import to_numpy

    plt = _plt()
    truth, masked, mean = (to_numpy(a) for a in (truth, masked, mean))
    vmin, vmax = float(truth.min()), float(truth.max())
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, img, title in zip(
        axes, (truth, masked, mean), ("truth", "masked + noisy data", "Wiener reconstruction")
    ):
        im = ax.imshow(img, vmin=vmin, vmax=vmax, cmap="RdBu_r", origin="lower")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    return fig


def plot_phase_transition(scan: dict[str, Array]) -> Figure:
    """Order parameter ⟨|M|⟩ and susceptibility χ versus the control parameter ``m²``."""
    plt = _plt()
    m2 = scan["mass_sq"]
    fig, ax1 = plt.subplots(figsize=(7.5, 4.2))
    ax1.plot(m2, scan["abs_magnetisation"], "o-", color=_BLUE, label="⟨|M|⟩ (order parameter)")
    ax1.set_xlabel("bare mass-squared  m²")
    ax1.set_ylabel("⟨|M|⟩", color=_BLUE)
    ax1.tick_params(axis="y", labelcolor=_BLUE)
    ax1.axvline(0.0, color="#999", ls=":", lw=1)
    ax2 = ax1.twinx()
    ax2.plot(m2, scan["susceptibility"], "s--", color=_RED, label="susceptibility χ")
    ax2.set_ylabel("χ", color=_RED)
    ax2.tick_params(axis="y", labelcolor=_RED)
    ax1.set_title("φ⁴ phase transition: symmetry breaking as m² goes negative", fontsize=10)
    fig.tight_layout()
    return fig
