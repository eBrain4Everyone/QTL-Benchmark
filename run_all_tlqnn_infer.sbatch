#!/bin/bash
#SBATCH --job-name=tlqnn_fake_infer
#SBATCH --output=logs/tlqnn_fake_infer_%j.out
#SBATCH --error=logs/tlqnn_fake_infer_%j.err
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00

source ~/.bashrc
conda activate mujoco_env

mkdir -p logs

RUN_DIR="/scratch/sr7849/QC/runs_tlqnn_antsbees"
DATA_DIR="/scratch/sr7849/data/hymenoptera_data"
MODEL_CODE_DIR="/scratch/sr7849/QC"

OUTPUT_DIR="/scratch/$USER/dqn_antsbees_fakemarrakesh_inference"
mkdir -p "$OUTPUT_DIR"

cp "/scratch/sr7849/QC/train_tlqnn_ants&bees.py" /scratch/sr7849/QC/train_tlqnn_antsbees.py

for CKPT in $(find "$RUN_DIR" -mindepth 2 -maxdepth 2 -name "model.pt" | sort); do
    RUN_NAME=$(basename "$(dirname "$CKPT")")

    echo "Running $RUN_NAME"

      python infer_saved_qml_model.py \
  --checkpoint "$MODEL_PATH" \
  --technique dqn \
  --dataset AntsBees \
  --data_dir "$DATA_DIR" \
  --model_code_dir "$MODEL_CODE_DIR" \
  --backend_mode fake \
  --shots 1024 \
  --batch_size 1 \
  --max_test_samples 5 \
  --output_dir "$OUTPUT_DIR" \
  --output_name "$RUN_NAME"
done