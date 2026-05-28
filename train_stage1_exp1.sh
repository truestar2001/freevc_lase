#!/usr/bin/env bash
set -euo pipefail

# stage1_exp1: cold-start FreeVC with frozen ECAPA + trainable adapter.
GPU_IDS="0"
CONFIG="configs/stage1_exp1.json"

cd "$(dirname "$0")"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${GPU_IDS}"

echo "[run] config=${CONFIG} gpu=${GPU_IDS}"
python3 scripts/train.py --config "${CONFIG}"
