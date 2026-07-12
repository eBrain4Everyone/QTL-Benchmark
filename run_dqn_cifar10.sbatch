#!/bin/bash
#SBATCH -J dqn_cifar10
#SBATCH -p nvidia
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 48:00:00
#SBATCH -o slurm-dqn-cifar10-%A_%a.out
#SBATCH --array=1-3%1
#SBATCH --export=NONE

module purge
set -e
set -o pipefail
unset PROMPT_COMMAND || true

set +u
source /share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate
conda activate torch-cu
set -u

cd /scratch/$USER/QC

SEEDS=(42 123 600)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID-1]}

echo "Running seed: $SEED"

python train_dqn_qtl_cifar10.py \
  --output_dir /scratch/$USER/dqn_qtl_cifar10_runs \
  --n_qubits 6 \
  --n_layers 2 \
  --epochs 80 \
  --batch_size 32 \
  --lr 1e-3 \
  --seed $SEED \
  --max_train_samples 10000 \
  --repeats 1 \
  --resume