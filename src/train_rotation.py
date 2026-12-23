#!/usr/bin/env python
"""
train_rotation.py — Experiment B: rotation augmentation.

Baseline architecture (16/32/64) trained with random rotation applied to
TRAINING images ONLY (valid/ and test/ are never augmented). Default rotation
range: uniform in [-180, +180] degrees (full-turn coverage; wafer defect
patterns are approximately rotation-symmetric).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import base_arg_parser          # noqa: E402
from trainer import run_training            # noqa: E402

if __name__ == "__main__":
    p = base_arg_parser("Train rotation-augmented model (Experiment B).")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--rotation-degrees", type=int, default=180,
                   help="torchvision RandomRotation range: [-d, +d]")
    args = p.parse_args()

    run_training(model_name="rotation",
                 channels=(16, 32, 64),
                 augment_rotation=True,
                 rotation_degrees=args.rotation_degrees,
                 epochs=args.epochs,
                 batch_size=args.batch_size,
                 lr=args.lr,
                 seed=args.seed,
                 data_root=args.data_root)
