#!/bin/bash
#SBATCH --job-name=dqn_fake_infer
#SBATCH --output=logs/dqn_fake_%j.out
#SBATCH --error=logs/dqn_fake_%j.err

#SBATCH --partition=nvidia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00

echo "Node: $(hostname)"
echo "Start: $(date)"

source ~/.bashrc
conda activate mujoco_env

mkdir -p logs

# =====================================================
# PATHS
# =====================================================

RUN_DIR="/scratch/sr7849/QC/dqn_qtl_antsbees_runs"
DATA_DIR="/scratch/sr7849/data/hymenoptera_data"
MODEL_CODE_DIR="/scratch/sr7849/QC"

OUTPUT_DIR="/scratch/$USER/dqn_antsbees_fakemarrakesh_inference"
mkdir -p "$OUTPUT_DIR"

# =====================================================
# LOOP THROUGH ALL MODELS
# =====================================================

for CKPT in $(find "$RUN_DIR" -mindepth 1 -maxdepth 1 -type d -name "run_*" | sort); do

    MODEL_PATH="$CKPT/model.pt"
    RUN_NAME=$(basename "$CKPT")

    if [ ! -f "$MODEL_PATH" ]; then
        echo "Skipping $RUN_NAME (no model.pt)"
        continue
    fi

    echo "========================================"
    echo "Running FakeMarrakesh inference for: $RUN_NAME"
    echo "========================================"

    python infer_saved_qml_model.py \
        --checkpoint "$MODEL_PATH" \
        --technique dqn \
        --dataset AntsBees \
        --data_dir "$DATA_DIR" \
        --model_code_dir "$MODEL_CODE_DIR" \
        --backend_mode fake \
        --shots 1024 \
        --batch_size 1 \
        --max_test_samples 10 \
        --output_dir "$OUTPUT_DIR" \
        --output_name "$RUN_NAME"

done

echo "Finished: $(date)"