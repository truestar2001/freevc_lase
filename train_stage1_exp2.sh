#!/usr/bin/env bash
set -euo pipefail

# stage1_exp2: stage1_exp1 + speaker classification loss.
GPU_IDS="0"
CONFIG="configs/stage1_exp2.json"

cd "$(dirname "$0")"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${GPU_IDS}"

echo "[run] config=${CONFIG} gpu=${GPU_IDS}"
python3 scripts/train.py --config "${CONFIG}"
