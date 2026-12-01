# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of thermalbayes. See the LICENSE file for the full GPL-3.0 text.
"""Example 3 (hard) — 3-D field reconstruction at scale.

Notes chapters: 1 (from a parameter to a field — the continuum data), 3 (the
free field and the Wiener filter), here in 3-D with a cosmology-style spectrum.

Reconstruct a 3-D Gaussian field with a cosmology-style red power-law spectrum
from sparse, noisy samples — the kind of Wiener-filter problem that appears in
density-field and large-scale-structure reconstruction. Nothing in the code
changes between 1-D and 3-D; only the lattice shape does.

    python examples/example_3d_density.py --n 64
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from thermalbayes import FieldInference, Lattice, StationaryCovariance, set_backend, to_numpy
from thermalbayes.spectra import power_law_spectrum


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=64, help="grid points per axis (n^3 total)")
    p.add_argument("--missing", type=float, default=0.7)
    p.add_argument("--backend", choices=["numpy", "jax", "torch"], help="use jax/torch for GPU")
    p.add_argument("--slice-plot", help="save a 2-D slice comparison here")
    args = p.parse_args()
    if args.backend:
        set_backend(args.backend)

    lat = Lattice((args.n, args.n, args.n), box_size=1.0)
    spectrum = power_law_spectrum(lat, amplitude=1.0, index=3.0, k_pivot=6.0)
    cov = StationaryCovariance(lat, spectrum)
    rng = np.random.default_rng(2)

    truth = to_numpy(cov.sample(rng))
    observed = rng.random(lat.shape) > args.missing
    data = np.where(observed, truth + 0.1 * rng.standard_normal(lat.shape), 0.0)

    problem = FieldInference(cov, 0.01, observed, data)
    t0 = time.perf_counter()
    mean, info = problem.posterior_mean(tol=1e-8)
    mean = to_numpy(mean)
    dt = time.perf_counter() - t0

    print(f"grid {args.n}^3 = {lat.size:,} cells, observed {observed.sum():,}")
    print(f"CG converged in {info.iterations} iterations ({dt:.2f} s)")
    print(f"reconstruction RMSE : {np.sqrt(np.mean((mean - truth) ** 2)):.4f}")

    if args.slice_plot:
        from thermalbayes.plotting import plot_2d_inpainting

        z = args.n // 2
        masked = np.where(observed[:, :, z], data[:, :, z], np.nan)
        plot_2d_inpainting(truth[:, :, z], masked, mean[:, :, z]).savefig(args.slice_plot, dpi=130)
        print("wrote", args.slice_plot)


if __name__ == "__main__":
    main()
