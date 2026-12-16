#!/bin/bash
#SBATCH --job-name=nominal-case1-3
#SBATCH --array=1-3
#SBATCH --partition=main
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --licenses=electronics_desktop:1
#SBATCH --time=3-00:00:00
#SBATCH --output=results/run_optimization-%A_%a.log

set -euo pipefail
cd ~/machinedesign-45-3f-vs-5f-nominal
mkdir -p results

export ANSYSEM_ROOT241=/data/AnsysEM/v241/Linux64
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 MKL_THREADING_LAYER=SEQUENTIAL KMP_DUPLICATE_LIB_OK=TRUE

srun ./.venv/bin/python3 experiments/3f_vs_5f_nominal/run_optimization.py "$SLURM_ARRAY_TASK_ID"