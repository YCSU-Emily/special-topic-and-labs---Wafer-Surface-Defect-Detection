#!/usr/bin/env python
"""
train_seeds.py — Task 2: multi-seed reliability runs for E1 (hybrid) and
E7 (ms_rot_se_focal).

Reuses Phase 1's trainer protocol UNCHANGED (same code path, same
hyperparameters), but redirects all outputs into phase2/models and
phase2/results so Phase 1 checkpoints/CSVs are never touched.

Seed 42 results already exist in Phase 1; this script trains seeds 43-46.
Model selection inside each run remains best-by-VALIDATION (test untouched).
"""
import argparse
import sys

import p2_paths  # noqa: F401  (sets up paths + sys.path)
import trainer

# redirect Phase 1 trainer output dirs to phase2 (module-level globals)
trainer.MODELS_DIR = p2_paths.P2_MODELS
trainer.RESULTS_DIR = p2_paths.P2_RESULTS

SPECS = {
    # identical specs to Phase 1 train_research.py REGISTRY entries
    "hybrid": dict(model_type="hybrid", retention=1.0,
                   augment_rotation=False, model_kwargs={}),
    "ms_rot_se_focal": dict(model_type="hybrid_ms", loss="focal",
                            augment_rotation=True,
                            model_kwargs={"use_se": True}),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[43, 44, 45, 46])
    p.add_argument("--models", nargs="+", default=list(SPECS))
    p.add_argument("--epochs", type=int, default=20)
    args = p.parse_args()

    for seed in args.seeds:
        for name in args.models:
            spec = dict(SPECS[name])
            tag = f"{name}_s{seed}"
            print(f"\n===== {tag} (seed {seed}) =====", flush=True)
            trainer.run_training(model_name=tag, epochs=args.epochs,
                                  seed=seed, **spec)


if __name__ == "__main__":
    main()
