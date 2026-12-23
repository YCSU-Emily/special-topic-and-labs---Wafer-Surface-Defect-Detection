#!/usr/bin/env python
"""
train_equivariant.py — Task 3: train the rotation-equivariant variants.

Protocol: IDENTICAL to Phase 1 (trainer_p2 = verbatim trainer protocol):
Adam 1e-3, bs 16, 20 epochs, best-by-VALIDATION, seed 42.
Difference (the point of Task 3): augment_rotation=False — the
architecture, not augmentation, must provide rotation robustness.
Loss: CrossEntropy (internal consistency across the 4 variants; the
backbone-isolated comparison against Phase-1 is ms_se / ms_nose, which
also used CE without rotation augmentation).
"""
import argparse
import sys

import p2_paths  # noqa: F401
import trainer_p2

VARIANTS = ["c4_plain", "c4_hybrid", "c4_hybrid_ws", "c2_hybrid"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=VARIANTS)
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--epochs", type=int, default=20)
    args = p.parse_args()

    for seed in args.seeds:
        for name in args.models:
            tag = name if seed == 42 else f"{name}_s{seed}"
            print(f"\n===== {tag} (equivariant, seed {seed}) =====", flush=True)
            trainer_p2.run_training(model_name=tag, epochs=args.epochs,
                                    seed=seed, model_type=name,
                                    augment_rotation=False, loss="ce",
                                    model_kwargs={})


if __name__ == "__main__":
    main()