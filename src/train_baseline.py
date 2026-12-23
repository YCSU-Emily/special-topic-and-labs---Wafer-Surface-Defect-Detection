#!/usr/bin/env python
"""
train_baseline.py — Phase 2: train the ORIGINAL CNN architecture correctly.

Fixes vs. the original wafer/pic/train.py:
  * validation uses the existing valid/ folder (no random re-split of train/)
  * configurable --data-root / --seed / --epochs (no hardcoded paths)
  * fixed random seeds, deterministic cuDNN
  * best checkpoint saved by validation accuracy (test folder untouched)

Architecture is UNCHANGED: Conv 3->16->32->64, AdaptiveAvgPool, Linear(64, 9).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import base_arg_parser          # noqa: E402
from trainer import run_training            # noqa: E402

if __name__ == "__main__":
    p = base_arg_parser("Train the baseline CNN (16/32/64 channels).")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    args = p.parse_args()

    run_training(model_name="baseline",
                 channels=(16, 32, 64),
                 augment_rotation=False,
                 epochs=args.epochs,
                 batch_size=args.batch_size,
                 lr=args.lr,
                 seed=args.seed,
                 data_root=args.data_root)
