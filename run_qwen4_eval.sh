#!/bin/bash
set -e

# Pruned model path
MODEL_DIR="/mnt/fast-data/models/llama/reap-qwen4-work/artifacts/qwen4-35b-a3b-bf16/evol-codealpaca-v1/pruned_models/layerwise_reap-renorm_true-seed_42-0.50"

# Eval config
SEED=42
PORT=8000
LOG_FILE="qwen4-reap128-eval.log"
PYTHON=~/.venvs/reap-run/bin/python

# Run evals: lm_eval (QA), evalplus (coding), skip livecodebench/math/wildbench for now
echo "=== REAP Evaluation: Qwen4-35B-A3B pruned 256→128 experts ==="
echo "Model: $MODEL_DIR"
echo "Seed: $SEED, Port: $PORT"
echo "Python: $PYTHON"

# Run evaluation with explicit python path
$PYTHON src/reap/eval.py \
    --model-name "$MODEL_DIR" \
    --vllm_port $PORT \
    --server_log_file_name "$LOG_FILE" \
    --run-lm-eval true \
    --run-evalplus true \
    --run-livecodebench false \
    --run-wildbench false \
    --run-math false \
    --results_dir "$MODEL_DIR/eval" \
    --seed $SEED

echo "=== Evaluation complete ==="
