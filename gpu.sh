#!/bin/bash
#SBATCH --job-name=echo-ray
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=29G
#SBATCH --time=00:55:00
#SBATCH --output=job-%j.log
set -eu
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD/pkg:$PWD"
export OMP_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1
exec "${PYTHON:-python}" -u "$@"
