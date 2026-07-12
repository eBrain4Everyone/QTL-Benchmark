#!/bin/bash
#SBATCH -J qpie_qtl
#SBATCH -p nvidia
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 48:00:00
#SBATCH -o slurm-qpie-antsbees-%j.out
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

python train_simplified_qpie_ants_bees.py \
  --n_qubits 6 \
  --n_layers 2 \
  --epochs 80 \
  --batch_size 32 \
  --lr 1e-3 \
  --seed 42 \
  --repeats 1 \
  --resume