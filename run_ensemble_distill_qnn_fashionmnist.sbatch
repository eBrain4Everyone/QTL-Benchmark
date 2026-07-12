#!/bin/bash
#SBATCH -J ens_fmnist
#SBATCH -p nvidia
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 48:00:00
#SBATCH -o slurm-ens-fmnist-%A_%a.out
#SBATCH --array=1-2%1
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

python train_ensemble_distill_qnn_fashionmnist.py \
  --seed $SEED \
  --qubits 4 \
  --circuit_depth 2 \
  --epochs 80 \
  --teacher_epochs 20 \
  --batch_size 32 \
  --lr 1e-3 \
  --teacher_lr 1e-3 \
  --weight_decay 1e-3 \
  --resume