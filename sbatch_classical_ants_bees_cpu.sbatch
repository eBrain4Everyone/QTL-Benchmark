#!/bin/bash
#SBATCH --job-name=cls_ants_cpu
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=48:00:00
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

if [[ -n "${ANTS_BEES_ROOT:-}" ]]; then
    DATA_ROOT="$ANTS_BEES_ROOT"
else
    DATA_ROOT=""

    for candidate in \
        "$PROJECT_DIR/data/hymenoptera_data" \
        "$PROJECT_DIR/hymenoptera_data" \
        "$PROJECT_DIR/datasets/hymenoptera_data"; do

        if [[ -d "$candidate/train/ants" && -d "$candidate/val/ants" ]]; then
            DATA_ROOT="$candidate"
            break
        fi
    done
fi

if [[ -z "$DATA_ROOT" || ! -d "$DATA_ROOT/train" || ! -d "$DATA_ROOT/val" ]]; then
    echo "ERROR: Ants & Bees dataset was not found."
    echo "Submit using:"
    echo "sbatch --export=ALL,ANTS_BEES_ROOT=/actual/path/to/hymenoptera_data sbatch_classical_ants_bees_cpu.sbatch"
    exit 1
fi

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Dataset: $DATA_ROOT"
echo "Started: $(date)"

srun python -u run_classical_ants_bees.py \
    --data-root "$DATA_ROOT" \
    --output-dir "$PROJECT_DIR/results/classical/ants_bees" \
    --epochs 80 \
    --batch-size 32 \
    --num-workers 16 \
    --device cpu \
    --heads linear mlp \
    --seeds 42 123 600

echo "Completed: $(date)"
