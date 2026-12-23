#!/usr/bin/env python
"""
train_channel_reduction.py — Experiment A: channel reduction.

Trains optimized CNNs with the SAME architecture/protocol as the baseline,
only the channel widths change:
  Optimized A: 3 -> 12 -> 24 -> 48
  Optimized B: 3 -> 8  -> 16 -> 32
  Optimized C: 3 -> 8  -> 24 -> 48

Each model is trained independently with identical data, seeds and protocol.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import base_arg_parser          # noqa: E402
from trainer import run_training            # noqa: E402

VARIANTS = {
    "opt_a": (12, 24, 48),
    "opt_b": (8, 16, 32),
    "opt_c": (8, 24, 48),
}

if __name__ == "__main__":
    p = base_arg_parser("Train channel-reduction variants (Experiment A).")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--variants", nargs="*", default=list(VARIANTS),
                   choices=list(VARIANTS), help="which variants to train")
    args = p.parse_args()

    for name in args.variants:
        run_training(model_name=name,
                     channels=VARIANTS[name],
                     augment_rotation=False,
                     epochs=args.epochs,
                     batch_size=args.batch_size,
                     lr=args.lr,
                     seed=args.seed,
                     data_root=args.data_root)
