#!/usr/bin/env python
"""
train_hybrid.py — PART 4/5: CNN-Transformer hybrid + token pruning.

1. Trains ONE hybrid model (retention=1.0, no pruning) with the same protocol
   as the CNN baseline (Adam 1e-3, CE, batch 16, 20 epochs, seed 42).
2. Saves inference-time token-pruning checkpoints for retention 75% / 50% /
   25% (same trained weights + pruning config), per the deliverable list:
       models/token_pruning_75.pth, token_pruning_50.pth, token_pruning_25.pth
3. Optionally trains a rotation-augmented hybrid (hybrid_rot) for the
   mixed-optimization experiment (PART 7, Experiment C).

Token pruning is applied at INFERENCE time (EViT/TDN-style): importance =
L2 feature magnitude after encoder layer 1; CLS token always kept; the
remaining encoder layers physically run on the shorter sequence.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (EXPECTED_CLASSES, MODELS_DIR, RESULTS_DIR,
                    base_arg_parser, set_seed)
from trainer import run_training


def save_pruning_checkpoint(src_name, retention, out_name):
    """Copy trained hybrid weights into a pruning-config checkpoint."""
    src = os.path.join(MODELS_DIR, f"{src_name}_best.pth")
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    ckpt["retention"] = retention
    ckpt["model_name"] = out_name
    ckpt["note"] = (f"Inference-time token pruning: retain {retention:.0%} "
                    f"spatial tokens (feature-magnitude scoring after "
                    f"encoder layer 1; CLS always kept). Weights identical "
                    f"to {src_name}_best.pth.")
    os.makedirs(MODELS_DIR, exist_ok=True)
    dst = os.path.join(MODELS_DIR, f"{out_name}.pth")
    torch.save(ckpt, dst)
    print(f"saved {dst}")
    return dst


if __name__ == "__main__":
    p = base_arg_parser("Train hybrid CNN-Transformer + token pruning.")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--with-rotation", action="store_true",
                   help="also train hybrid_rot (rotation-augmented hybrid)")
    p.add_argument("--rotation-degrees", type=int, default=180)
    args = p.parse_args()

    # 1) train the hybrid (no pruning during training)
    cfg, hist = run_training(model_name="hybrid",
                              model_type="hybrid",
                              retention=1.0,
                              augment_rotation=False,
                              epochs=args.epochs,
                              batch_size=args.batch_size,
                              lr=args.lr,
                              seed=args.seed,
                              data_root=args.data_root)

    # 2) token-pruning inference checkpoints
    for r in (0.75, 0.50, 0.25):
        save_pruning_checkpoint("hybrid", r, f"token_pruning_{int(r*100)}")

    # 3) optional rotation-augmented hybrid (mixed experiment C)
    if args.with_rotation:
        run_training(model_name="hybrid_rot",
                      model_type="hybrid",
                      retention=1.0,
                      augment_rotation=True,
                      rotation_degrees=args.rotation_degrees,
                      epochs=args.epochs,
                      batch_size=args.batch_size,
                      lr=args.lr,
                      seed=args.seed,
                      data_root=args.data_root)
        for r in (0.75, 0.50, 0.25):
            save_pruning_checkpoint("hybrid_rot", r,
                                     f"hybrid_rot_tp{int(r*100)}")
