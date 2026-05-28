#!/usr/bin/env bash
set -euo pipefail

# stage2_exp1: contrastive (SupCon + MoCo + in-graph VC cycle), adapter-only.
# Set stage2.init_ckpt in configs/stage2_exp1.json to a trained stage1 checkpoint.
GPU_IDS="0"
CONFIG="configs/stage2_exp1.json"

cd "$(dirname "$0")"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${GPU_IDS}"

echo "[run] config=${CONFIG} gpu=${GPU_IDS}"
python3 scripts/train.py --config "${CONFIG}"
