#!/bin/bash
#SBATCH --job-name=thermalbayes-3d
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=thermalbayes_%j.out
# -----------------------------------------------------------------------------
# Example SLURM batch script for a single-node 3-D reconstruction.
#
# thermalbayes is pure NumPy: the work is FFTs and vector ops, which are
# thread-parallel through your BLAS/FFT backend. There is no MPI step, so the
# right knob is the thread count — match it to --cpus-per-task.
# -----------------------------------------------------------------------------
set -euo pipefail

module purge
# module load python/3.12            # adjust to your cluster's module names

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}

# Use a pre-created virtual environment with the package installed:
#   python -m venv ~/venvs/thermalbayes
#   source ~/venvs/thermalbayes/bin/activate
#   pip install -e ".[plot]"
source ~/venvs/thermalbayes/bin/activate

srun python examples/example_3d_density.py --n 128 --missing 0.7 --slice-plot recon_slice.png

echo "done on $(hostname) with ${OMP_NUM_THREADS} threads"
