#!/usr/bin/env bash
set -euo pipefail

# stage1_exp2: stage1_exp1 + speaker classification loss.
GPU_IDS="2"
CONFIG="configs/stage1_exp2.json"

cd "$(dirname "$0")"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${GPU_IDS}"

# Prefer the project venv if present, else fall back to python3.
PYTHON="$(pwd)/.venv/bin/python"
[ -x "${PYTHON}" ] || PYTHON="python3"

echo "[run] config=${CONFIG} gpu=${GPU_IDS} python=${PYTHON}"
"${PYTHON}" scripts/train.py --config "${CONFIG}"
