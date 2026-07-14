#!/bin/bash
#SBATCH --job-name=cls_noncache_gpu
#SBATCH --partition=nvidia
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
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

# If Slurm provides a catchable warning signal, request that the same job be
# requeued. If the external monitor sends SIGKILL, the dependent retry job
# submitted separately will provide the backup continuation mechanism.
request_requeue() {
    trap - USR1 TERM

    echo "Termination signal received at $(date)"
    echo "Requesting requeue of job $SLURM_JOB_ID"

    scontrol requeue "$SLURM_JOB_ID" || true
    exit 0
}

trap request_requeue USR1 TERM

if [[ ! -f classical_baseline_resumable_common.py ]]; then
    echo "ERROR: classical_baseline_resumable_common.py is missing."
    exit 1
fi

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Task: ${TASK:-not-set}"
echo "Started: $(date)"
nvidia-smi

case "${TASK:-}" in
    cifar_full)
        srun python -u run_resumable_classical_cifar10.py \
            --data-root "$PROJECT_DIR/data" \
            --output-dir "$PROJECT_DIR/results/classical_noncache/cifar10" \
            --epochs 80 \
            --batch-size 32 \
            --num-workers 12 \
            --device cuda \
            --heads linear mlp \
            --seeds 42 123 600
        ;;

    fashion10k)
        srun python -u run_resumable_classical_fashion_mnist.py \
            --regime balanced_10k \
            --data-root "$PROJECT_DIR/data" \
            --output-dir "$PROJECT_DIR/results/classical_noncache/fashion_mnist" \
            --epochs 80 \
            --batch-size 32 \
            --num-workers 12 \
            --device cuda \
            --heads linear mlp \
            --seeds 42 123 600
        ;;

    fashion_full)
        srun python -u run_resumable_classical_fashion_mnist.py \
            --regime full \
            --data-root "$PROJECT_DIR/data" \
            --output-dir "$PROJECT_DIR/results/classical_noncache/fashion_mnist" \
            --epochs 80 \
            --batch-size 32 \
            --num-workers 12 \
            --device cuda \
            --heads linear mlp \
            --seeds 42 123 600
        ;;

    *)
        echo "ERROR: Unknown TASK='${TASK:-}'."
        echo "Valid tasks: cifar_full, fashion10k, fashion_full"
        exit 1
        ;;
esac

echo "Completed task $TASK at $(date)"
