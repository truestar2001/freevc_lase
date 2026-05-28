#!/usr/bin/env python3
"""Unified training entrypoint. Dispatches by ``train.stage`` in the config.

Usage:
    PYTHONPATH=. python scripts/train.py --config configs/stage1_exp1.json
"""

import argparse

from freevc_lase.config import load_hparams
from freevc_lase.training.stage1_trainer import train_stage1
from freevc_lase.training.stage2_trainer import train_stage2


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FreeVC-LASE")
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    hps = load_hparams(args.config)
    stage = hps.train.get("stage", "stage1")
    print(f"[train] stage={stage} exp={hps.train.get('exp')} out_dir={hps.train.out_dir}")

    if stage == "stage1":
        train_stage1(hps)
    elif stage == "stage2":
        train_stage2(hps)
    else:
        raise ValueError(f"Unknown train.stage: {stage}")


if __name__ == "__main__":
    main()
