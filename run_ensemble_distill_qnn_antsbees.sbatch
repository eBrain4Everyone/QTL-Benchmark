#!/bin/bash
#SBATCH -J ens_kd_qnn
#SBATCH -p nvidia
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 48:00:00
#SBATCH -o slurm-ens-kd-qnn-%j.out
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

echo "Node: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi || true
which python

python train_ensemble_distill_qnn_antsbees.py \
  --qubits 6 \
  --circuit_depth 2 \
  --seed 600 \
  --epochs 80 \
  --teacher_epochs 20 \
  --batch_size 32 \
  --lr 1e-3 \
  --teacher_lr 1e-3 \
  --alpha_ce 0.4 \
  --temperature 2.0 \
  --resume