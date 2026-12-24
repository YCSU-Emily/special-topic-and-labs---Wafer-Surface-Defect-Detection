#!/usr/bin/env python
"""
train_style_aug.py — Phase 3-D1: ms_nose_rot_caug_styleaug.

Recipe = ms_nose_rot_caug EXACTLY (config-verified: hybrid_ms, use_se=
False, CrossEntropyLoss, rot180 aug, contrast_jitter 0.5, 20ep, bs16,
Adam 1e-3, seed 42, best-by-VAL) PLUS StyleAmpJitter(sigma_max=0.3,
band=0.25, p=0.5) as the ONLY change (Fourier low-frequency amplitude
jitter — see style_aug.py docstring).

Test set is NOT touched here (rule 6); evaluation happens in
eval_proxy_shift_suite.py (D0/D2) after this run.
"""
import torch

from trainer_p3 import run_training_p3


def main():
    cfg, hist = run_training_p3(
        "ms_nose_rot_caug_styleaug",
        model_type="hybrid_ms",
        model_kwargs={"use_se": False},
        augment_rotation=True,
        rotation_degrees=180,
        contrast_jitter=0.5,
        style_jitter={"sigma_max": 0.3, "band": 0.25, "p": 0.5},
        loss="ce",
        epochs=20, batch_size=16, lr=1e-3, seed=42,
    )
    print("params:", cfg["num_parameters"], "best_val:",
          cfg["best_val_accuracy"], "@ep", cfg["best_epoch"], flush=True)


if __name__ == "__main__":
    main()