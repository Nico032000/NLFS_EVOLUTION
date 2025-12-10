#!/bin/bash


# --- CONFIGURATION ---
SAVE_DIR="./gin_evolution"
EXP_NAME="gin_evolution"
LOG_FILE="${EXP_NAME}.log"
TB_DIR="./runs"
DEVICE="cuda"
DATASET="MUTAG"  # Fastest dataset (188 graphs)

# Evolution parameters
INIT_SIZE=1000     # Candidates in initialization
GEN_SIZE=100       # Population size
NUM_STAGES=40     # Evolution stages (40 * 100 = 4000 iterations)
ITERS=100         # Iterations per stage
BATCH_SIZE=10     # Batch size for init

export PYTHONUNBUFFERED=1

if ! command -v uv &> /dev/null; then
    echo "ERROR: uv not found. Install with: curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi

echo "Using uv: $(uv --version)"

echo "Checking for existing checkpoints in $SAVE_DIR..."

LATEST_STAGE=$(ls -v $SAVE_DIR/${EXP_NAME}_stage_* 2>/dev/null | tail -n 1)

INIT_FILE="$SAVE_DIR/${EXP_NAME}_init"

BASE_CMD="uv run python -u run_gin_evolution.py \
    --device $DEVICE \
    --dataset $DATASET \
    --save_dir $SAVE_DIR \
    --save_file $EXP_NAME \
    --tensorboard_dir $TB_DIR \
    --logs_file $LOG_FILE \
    --init_size $INIT_SIZE \
    --gen_size $GEN_SIZE \
    --num_stages $NUM_STAGES \
    --iters_per_stage $ITERS \
    --batch_size $BATCH_SIZE \
    --eval_datasets MUTAG PROTEINS"

if [ ! -z "$LATEST_STAGE" ]; then
    echo "Found Evolution Stage: $LATEST_STAGE"
    echo "Resuming Evolution..."
    $BASE_CMD --resume "$LATEST_STAGE"

elif [ -f "$INIT_FILE" ]; then
    echo "WARNING: Found Initialization Checkpoint: $INIT_FILE"
    echo "Resuming from Initialization..."
    $BASE_CMD --resume "$INIT_FILE"

else
    echo "No checkpoints found."
    echo "Starting Fresh on $DATASET..."
    echo ""
    echo "Configuration:"
    echo "   Dataset: $DATASET (188 graphs - fastest)"
    echo "   Total iterations: $((NUM_STAGES * ITERS))"
    echo "   Population size: $GEN_SIZE"
    echo "   Init candidates: $INIT_SIZE"
    echo "   Fitness mode: robust (penalizes overfitting)"
    echo ""
    $BASE_CMD
fi

echo ""
echo "Script completed!"
echo "View TensorBoard: uv run tensorboard --logdir $TB_DIR"