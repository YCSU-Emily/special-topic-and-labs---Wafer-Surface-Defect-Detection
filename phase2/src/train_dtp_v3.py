#!/usr/bin/env python
"""
train_dtp_v3.py — Task 4: train the repaired Dynamic Token Pruning.

Protocol: identical to Phase 1 (trainer_p2): Adam 1e-3, bs 16, 20 epochs,
best-by-VALIDATION, seed 42, augment_rotation=True (same as E5/dtp_rot for
comparability), CrossEntropy. The model-internal schedule (warmup ->
annealed soft top-k -> STE hard) is driven by the training-step progress,
with total_train_steps computed from the ACTUAL dataset size.

Two runs:
  dtp_v3          — main (deterministic soft top-k + margin + entropy +
                     dynamic budget)
  dtp_v3_gumbel    — ablation with Gumbel-noise stochastic relaxation
"""
import argparse
import math
import sys

import p2_paths  # noqa: F401
import trainer_p2
from common import DEFAULT_DATA_ROOT, build_datasets


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--variants", nargs="+",
                   default=["dtp_v3", "dtp_v3_gumbel"])
    p.add_argument("--tag-suffix", default="",
                   help="e.g. '_probe' for small-scale checks")
    args = p.parse_args()

    splits = build_datasets(DEFAULT_DATA_ROOT)
    n_train = len(splits["train"])
    steps_per_epoch = math.ceil(n_train / 16)
    total_steps = steps_per_epoch * args.epochs
    print(f"train={n_train} steps/epoch={steps_per_epoch} "
          f"total_train_steps={total_steps}", flush=True)

    for variant in args.variants:
        gumbel = variant.endswith("gumbel")
        model_type = variant.replace("_gumbel", "")
        assert model_type in ("dtp_v3", "dtp_v31"), model_type
        tag = variant + args.tag_suffix
        print(f"\n===== {tag} (seed {args.seed}, {args.epochs} ep) =====",
              flush=True)
        trainer_p2.run_training(
            model_name=tag, epochs=args.epochs, seed=args.seed,
            model_type=model_type, augment_rotation=True, loss="ce",
            model_kwargs={"total_train_steps": total_steps,
                          "use_gumbel": gumbel})


if __name__ == "__main__":
    main()