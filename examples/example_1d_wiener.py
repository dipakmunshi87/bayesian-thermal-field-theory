# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of thermalbayes. See the LICENSE file for the full GPL-3.0 text.
"""Example 1 (easy) — 1-D Wiener filter.

Notes chapters: 2 (the partition function is the evidence), 3 (the free field
and the Wiener filter), 4 (temperature as a tempering parameter).

Reconstruct a 1-D Gaussian field from noisy data with 40% of points missing,
and show the posterior uncertainty band. Run:

    python examples/example_1d_wiener.py --plot recon_1d.png
"""

from __future__ import annotations

import argparse

import numpy as np

from thermalbayes import FieldInference, Kernel, Lattice, StationaryCovariance, set_backend, to_numpy
from thermalbayes.spectra import kernel_spectrum


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--backend", choices=["numpy", "jax", "torch"])
    p.add_argument("--plot")
    args = p.parse_args()
    if args.backend:
        set_backend(args.backend)

    lat = Lattice((args.n,))
    cov = StationaryCovariance(lat, kernel_spectrum(lat, Kernel.MATERN32, length_scale=0.03))
    rng = np.random.default_rng(0)
    truth = to_numpy(cov.sample(rng))
    observed = rng.random(lat.shape) > 0.4
    data = np.where(observed, truth + 0.2 * rng.standard_normal(lat.shape), 0.0)

    problem = FieldInference(cov, 0.04, observed, data)
    mean, info = problem.posterior_mean()
    mean = to_numpy(mean)
    band = np.stack(
        [to_numpy(problem.posterior_sample(np.random.default_rng(k))) for k in range(1, 151)]
    ).std(0)

    print(f"observed {observed.sum()}/{lat.size} points")
    print(f"CG converged in {info.iterations} iterations (residual {info.residual:.1e})")
    print(f"reconstruction RMSE : {np.sqrt(np.mean((mean - truth) ** 2)):.4f}")

    full_data = truth + 0.2 * rng.standard_normal(lat.shape)
    full = FieldInference(cov, 0.04, np.ones(lat.shape, bool), full_data)
    print(f"log-evidence (-F)   : {full.log_evidence():.2f}")
    print(f"empirical-Bayes amp : {problem.estimate_amplitude():.3f}")

    if args.plot:
        from thermalbayes.plotting import plot_1d_reconstruction

        plot_1d_reconstruction(truth, observed, data, mean, band).savefig(args.plot, dpi=130)
        print("wrote", args.plot)


if __name__ == "__main__":
    main()
