# Examples

Graded from easy to hard. Each script is self-contained and takes `--plot PATH`
(or `--slice-plot` in 3-D) to save a figure.

| # | script | dimension | difficulty | notes ch. | concept |
|---|--------|-----------|-----------|-----------|---------|
| 1 | `example_1d_wiener.py` | 1-D | easy | 2, 3, 4 | Wiener filter, posterior band, evidence, empirical Bayes |
| 2 | `example_2d_inpainting.py` | 2-D | medium | 3 | inpainting a masked, noisy Gaussian field |
| 3 | `example_3d_density.py` | 3-D | hard | 1, 3 | large density-field reconstruction, timing |
| 4 | `example_phi4_phase_transition.py` | 2-D | hardest | 7, 8, 10 | interacting φ⁴ field, Langevin MCMC, phase transition |

"Notes ch." refers to chapters of *Bayesian statistics and thermal field theory*.

```bash
python examples/example_1d_wiener.py --plot recon_1d.png
python examples/example_2d_inpainting.py --n 128 --missing 0.5 --plot inpaint_2d.png
python examples/example_3d_density.py --n 64 --slice-plot recon_3d_slice.png
python examples/example_phi4_phase_transition.py --n 24 --plot phase_transition.png
```

## Gallery

**2-D inpainting** — truth, masked+noisy data, Wiener reconstruction:

![2-D inpainting](../docs/figures/example_2d_inpainting.png)

**φ⁴ phase transition** — order parameter ⟨|M|⟩ and susceptibility χ versus m²:

![phi4 phase transition](../docs/figures/example_phi4_phase_transition.png)

**1-D Wiener filter** — reconstruction with ±1σ posterior band:

![1-D Wiener](../docs/figures/example_1d_wiener.png)

The physics to take away:

- **1–3** are the *Gaussian* story — the posterior is exactly the Wiener filter,
  and the evidence is the partition function of a free field.
- **4** is the *interacting* story — a φ⁴ theory with no closed form, sampled by
  Langevin dynamics, showing spontaneous symmetry breaking as the mass-squared
  goes negative.
