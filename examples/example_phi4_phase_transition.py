# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of thermalbayes. See the LICENSE file for the full GPL-3.0 text.
"""Example 4 (hardest) — the φ⁴ phase transition by Langevin sampling.

Notes chapters: 7 (interactions: non-Gaussian priors and the end of the Wiener
filter), 8 (spontaneous symmetry breaking: a phase transition in inference),
10 (the statistical mechanics of inference: the hard phase).

A genuinely non-Gaussian *thermal field theory*. We sample the Boltzmann weight
``e^{−S[φ]}`` with Metropolis-adjusted Langevin dynamics (the same algorithm as
Langevin MCMC in Bayesian inference) and scan the bare mass-squared ``m²``. As
``m²`` goes negative the ``φ → −φ`` symmetry breaks spontaneously: the order
parameter ``⟨|M|⟩`` rises and the susceptibility peaks — a second-order phase
transition.

    python examples/example_phi4_phase_transition.py --n 24 --plot phase.png
"""

from __future__ import annotations

import argparse

import numpy as np

from thermalbayes import Lattice, scan_magnetisation, set_backend


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=24, help="lattice points per axis (2-D)")
    p.add_argument("--points", type=int, default=13)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--backend", choices=["numpy", "jax", "torch"])
    p.add_argument("--plot")
    args = p.parse_args()
    if args.backend:
        set_backend(args.backend)

    lat = Lattice((args.n, args.n))
    masses = np.linspace(1.5, -3.5, args.points)
    scan = scan_magnetisation(
        lat, masses, coupling=1.0, step_size=0.02, n_steps=args.steps, burn_in=args.steps // 4, thin=10
    )
    print(" m^2      <|M|>     chi     accept")
    for m2, mag, chi, acc in zip(
        scan["mass_sq"], scan["abs_magnetisation"], scan["susceptibility"], scan["acceptance"]
    ):
        print(f"{m2:+6.2f}   {mag:6.3f}  {chi:7.2f}   {acc:5.2f}")

    if args.plot:
        from thermalbayes.plotting import plot_phase_transition

        plot_phase_transition(scan).savefig(args.plot, dpi=130)
        print("wrote", args.plot)


if __name__ == "__main__":
    main()
