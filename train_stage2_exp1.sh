#!/usr/bin/env bash
set -euo pipefail

# stage2_exp1: contrastive (SupCon + MoCo + in-graph VC cycle), adapter-only.
# Set stage2.init_ckpt in configs/stage2_exp1.json to a trained stage1 checkpoint.
GPU_IDS="0"
CONFIG="configs/stage2_exp1.json"

cd "$(dirname "$0")"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${GPU_IDS}"

# Prefer the project venv if present, else fall back to python3.
PYTHON="$(pwd)/.venv/bin/python"
[ -x "${PYTHON}" ] || PYTHON="python3"

echo "[run] config=${CONFIG} gpu=${GPU_IDS} python=${PYTHON}"
"${PYTHON}" scripts/train.py --config "${CONFIG}"
