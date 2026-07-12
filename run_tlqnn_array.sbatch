#!/bin/bash
#SBATCH -J tlqnn_array
#SBATCH -p nvidia
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 48:00:00
#SBATCH -o slurm-tlqnn-Ants&Bees-%A_%a.out
#SBATCH --array=6-9%2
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

LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" experiments_tlqnn.txt)
SCRIPT=$(echo "$LINE" | awk '{print $1}')
SEED=$(echo "$LINE" | awk '{print $2}')
DEPTH=$(echo "$LINE" | awk '{print $3}')

echo "Running: python $SCRIPT --seed $SEED --depth $DEPTH --resume"

python "$SCRIPT" --seed "$SEED" --depth "$DEPTH" --resume