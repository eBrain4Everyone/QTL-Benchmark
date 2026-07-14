#!/bin/bash
#SBATCH --job-name=cls_fmnist_full_cache
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/sr7849/QC/slurm-%x-%j.out
#SBATCH --error=/scratch/sr7849/QC/slurm-%x-%j.err

set -euo pipefail

PROJECT_DIR=/scratch/sr7849/QC
cd "$PROJECT_DIR"

CONDA_BASE="$(conda info --base)"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate torch-cu

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1

if [[ ! -f classical_baseline_common.py ]]; then
    echo "ERROR: classical_baseline_common.py is missing."
    exit 1
fi

if [[ ! -f classical_cached_common.py ]]; then
    echo "ERROR: classical_cached_common.py is missing."
    exit 1
fi

if [[ ! -f run_cached_fashion_mnist.py ]]; then
    echo "ERROR: run_cached_fashion_mnist.py is missing."
    exit 1
fi

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Started: $(date)"
echo "Running full Fashion-MNIST with cached ResNet18 features."

srun python -u run_cached_fashion_mnist.py \
    --regime full \
    --data-root "$PROJECT_DIR/data" \
    --cache-dir "$PROJECT_DIR/feature_cache" \
    --output-dir "$PROJECT_DIR/results/classical_cached/fashion_mnist" \
    --epochs 80 \
    --batch-size 32 \
    --num-workers 16 \
    --device cpu \
    --heads linear mlp \
    --seeds 42 123 600

echo "Completed: $(date)"
