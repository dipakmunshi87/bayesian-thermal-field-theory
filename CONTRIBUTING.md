# Contributing

Thanks for your interest in `thermalbayes`.

## Development setup

```bash
git clone https://github.com/dipakmunshi87/bayesian-thermal-field-theory
cd bayesian-thermal-field-theory
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

## Before you open a pull request

- `pytest` passes (and add tests for new behaviour).
- `pytest --doctest-modules src/thermalbayes` passes.
- `ruff check src tests` and `ruff format src tests` are clean.
- `mypy` is clean.
- Public functions have type hints and a short docstring.

`pre-commit` runs most of this automatically on commit; `tox` runs the full
matrix locally.

## Design principles

- **Dimension-agnostic**: new operators and samplers should work for any
  `Lattice` (1-D/2-D/3-D), not a fixed dimension.
- **Matrix-free**: prefer FFT / iterative methods over dense matrices; keep any
  dense code paths behind an explicit size guard, for tests only.
- **Cross-validated**: new numerics should be checked against an independent
  reference (dense algebra or a known analytic result) in the test-suite.

## Reporting issues

Please include a minimal reproducing snippet, your Python/NumPy versions, and
the lattice shape involved.
