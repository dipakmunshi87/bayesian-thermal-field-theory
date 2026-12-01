# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of thermalbayes. See the LICENSE file for the full GPL-3.0 text.
"""Command-line entry point: run a demo and optionally save a physics plot.

thermalbayes-demo 1d  --plot recon_1d.png
thermalbayes-demo 2d  --plot inpaint_2d.png
thermalbayes-demo phi4 --plot phase.png
"""

from __future__ import annotations

import argparse
import logging

import numpy as np

from .backend import set_backend, to_numpy
from .grids import Lattice
from .inference import FieldInference
from .langevin import scan_magnetisation
from .operators import StationaryCovariance
from .spectra import Kernel, kernel_spectrum

LOGGER = logging.getLogger("thermalbayes")


def _demo_1d(args: argparse.Namespace) -> None:
    lat = Lattice((args.n,))
    cov = StationaryCovariance(lat, kernel_spectrum(lat, Kernel.MATERN32, length_scale=0.03))
    rng = np.random.default_rng(args.seed)
    truth = to_numpy(cov.sample(rng))
    observed = rng.random(lat.shape) > args.missing
    data = np.where(observed, truth + np.sqrt(args.noise) * rng.standard_normal(lat.shape), 0.0)
    problem = FieldInference(cov, args.noise, observed, data)
    mean, info = problem.posterior_mean()
    mean = to_numpy(mean)
    band = np.stack(
        [to_numpy(problem.posterior_sample(np.random.default_rng(args.seed + k))) for k in range(1, 121)]
    ).std(0)
    LOGGER.info(
        "1-D: observed %d/%d, CG %d iters, RMSE %.4f, amplitude %.3f",
        int(observed.sum()),
        lat.size,
        info.iterations,
        float(np.sqrt(np.mean((mean - truth) ** 2))),
        problem.estimate_amplitude(),
    )
    if args.plot:
        from .plotting import plot_1d_reconstruction

        plot_1d_reconstruction(truth, observed, data, mean, band).savefig(args.plot, dpi=130)
        LOGGER.info("wrote %s", args.plot)


def _demo_2d(args: argparse.Namespace) -> None:
    lat = Lattice((args.n, args.n))
    cov = StationaryCovariance(lat, kernel_spectrum(lat, Kernel.MATERN32, length_scale=0.08))
    rng = np.random.default_rng(args.seed)
    truth = to_numpy(cov.sample(rng))
    observed = rng.random(lat.shape) > args.missing
    data = np.where(observed, truth + np.sqrt(args.noise) * rng.standard_normal(lat.shape), 0.0)
    problem = FieldInference(cov, args.noise, observed, data)
    mean, info = problem.posterior_mean()
    mean = to_numpy(mean)
    LOGGER.info(
        "2-D: observed %d/%d, CG %d iters, RMSE %.4f",
        int(observed.sum()),
        lat.size,
        info.iterations,
        float(np.sqrt(np.mean((mean - truth) ** 2))),
    )
    if args.plot:
        from .plotting import plot_2d_inpainting

        masked = np.where(observed, data, np.nan)
        plot_2d_inpainting(truth, masked, mean).savefig(args.plot, dpi=130)
        LOGGER.info("wrote %s", args.plot)


def _demo_phi4(args: argparse.Namespace) -> None:
    lat = Lattice((args.n, args.n))
    masses = np.linspace(1.0, -3.0, args.points)
    scan = scan_magnetisation(lat, masses, coupling=1.0, n_steps=args.steps, burn_in=args.steps // 4, thin=10)
    for m2, mag, chi in zip(scan["mass_sq"], scan["abs_magnetisation"], scan["susceptibility"]):
        LOGGER.info("m2=%+.2f  <|M|>=%.3f  chi=%.2f", m2, mag, chi)
    if args.plot:
        from .plotting import plot_phase_transition

        plot_phase_transition(scan).savefig(args.plot, dpi=130)
        LOGGER.info("wrote %s", args.plot)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("demo", choices=["1d", "2d", "phi4"])
    parser.add_argument("--n", type=int, default=0, help="grid points per axis (0 = sensible default)")
    parser.add_argument("--missing", type=float, default=0.4)
    parser.add_argument("--noise", type=float, default=0.04)
    parser.add_argument("--points", type=int, default=9, help="phi4: number of m² values")
    parser.add_argument("--steps", type=int, default=3000, help="phi4: Langevin steps per m²")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--backend", choices=["numpy", "jax", "torch"], help="array backend")
    parser.add_argument("--plot", metavar="PATH")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.backend:
        set_backend(args.backend)
        LOGGER.info("using %s backend", args.backend)
    if args.n == 0:
        args.n = {"1d": 256, "2d": 96, "phi4": 20}[args.demo]
    {"1d": _demo_1d, "2d": _demo_2d, "phi4": _demo_phi4}[args.demo](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
