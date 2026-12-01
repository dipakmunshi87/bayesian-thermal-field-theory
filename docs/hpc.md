# Running on HPC and on a laptop

`thermalbayes` is deliberately lightweight: the heavy work is FFTs
(`numpy.fft.fftn`) and element-wise vector operations, both of which are
thread-parallel through your BLAS/FFT backend. There is no MPI layer, so a
single node scales simply by threads.

Many of the examples and benchmarks here were developed and tested on the
**Imperial College London HPC facility**. On GPU nodes, selecting the JAX or
PyTorch backend (`set_backend("jax")` / `"torch"`) runs the FFTs and solves on
the device.

## Threads

Match the thread count to your allocation:

```bash
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
```

Over-subscribing threads (more than physical cores) usually *slows* FFTs down —
start with one thread per core and benchmark.

## Memory

A field of shape `n^d` in float64 is `8 · n^d` bytes; the Wiener solver keeps a
handful of such arrays plus their complex FFTs. As a rule of thumb budget
~10× one field:

| grid | one field | rough working set |
|------|-----------|-------------------|
| 256² | 0.5 MB | ~5 MB |
| 512² | 2 MB | ~20 MB |
| 128³ | 16 MB | ~160 MB |
| 256³ | 128 MB | ~1.3 GB |
| 512³ | 1 GB | ~10 GB |

## Reproducibility

All randomness goes through an explicit `numpy.random.default_rng(seed)`; pass a
seed and results are bit-reproducible on the same NumPy build.

## FFTW (optional)

For large 3-D grids, installing `pyfftw` and using its NumPy-compatible
interface can speed up the transforms; the package only calls `numpy.fft`, so
enabling the drop-in replacement is backend-level and needs no code change.

## Quick laptop smoke test

```bash
pip install -e ".[plot]"
pytest -q
python examples/example_2d_inpainting.py --n 128 --plot inpaint_2d.png
```
