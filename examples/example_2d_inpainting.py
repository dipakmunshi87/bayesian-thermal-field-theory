# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of thermalbayes. See the LICENSE file for the full GPL-3.0 text.
"""Example 2 (medium) — 2-D inpainting / denoising.

Notes chapter: 3 (the free field and the Wiener filter), here in 2-D.

Reconstruct a 2-D Gaussian random field (think a patch of a CMB or density map)
from a masked, noisy observation. The matrix-free conjugate-gradient Wiener
filter scales to large images because every covariance operation is an FFT.

    python examples/example_2d_inpainting.py --n 128 --plot inpaint_2d.png
"""

from __future__ import annotations

import argparse

import numpy as np

from thermalbayes import FieldInference, Kernel, Lattice, StationaryCovariance, set_backend, to_numpy
from thermalbayes.spectra import kernel_spectrum


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--missing", type=float, default=0.5)
    p.add_argument("--backend", choices=["numpy", "jax", "torch"])
    p.add_argument("--plot")
    args = p.parse_args()
    if args.backend:
        set_backend(args.backend)

    lat = Lattice((args.n, args.n))
    cov = StationaryCovariance(lat, kernel_spectrum(lat, Kernel.MATERN32, length_scale=0.06))
    rng = np.random.default_rng(1)
    truth = to_numpy(cov.sample(rng))
    observed = rng.random(lat.shape) > args.missing
    data = np.where(observed, truth + 0.15 * rng.standard_normal(lat.shape), 0.0)

    problem = FieldInference(cov, 0.0225, observed, data)
    mean, info = problem.posterior_mean()
    mean = to_numpy(mean)
    print(f"grid {args.n}x{args.n}, observed {observed.sum()}/{lat.size}")
    print(f"CG converged in {info.iterations} iterations")
    print(f"reconstruction RMSE : {np.sqrt(np.mean((mean - truth) ** 2)):.4f}")

    if args.plot:
        from thermalbayes.plotting import plot_2d_inpainting

        masked = np.where(observed, data, np.nan)
        plot_2d_inpainting(truth, masked, mean).savefig(args.plot, dpi=130)
        print("wrote", args.plot)


if __name__ == "__main__":
    main()
