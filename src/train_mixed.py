#!/usr/bin/env python
"""
train_mixed.py — PART 7 Experiment A: Channel Reduction + Rotation Augmentation.

Trains a channel-reduced CNN WITH rotation augmentation (train images only).
Default channels = the smallest practical variant (8/16/32); override with
--channels. Checkpoint: models/mixed_cr_rot_best.pth
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import base_arg_parser
from trainer import run_training

if __name__ == "__main__":
    p = base_arg_parser("Mixed experiment A: channel reduction + rotation.")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--channels", type=int, nargs=3, default=[8, 16, 32])
    p.add_argument("--rotation-degrees", type=int, default=180)
    p.add_argument("--name", default="mixed_cr_rot")
    args = p.parse_args()

    run_training(model_name=args.name,
                 model_type="cnn",
                 channels=tuple(args.channels),
                 augment_rotation=True,
                 rotation_degrees=args.rotation_degrees,
                 epochs=args.epochs,
                 batch_size=args.batch_size,
                 lr=args.lr,
                 seed=args.seed,
                 data_root=args.data_root)
