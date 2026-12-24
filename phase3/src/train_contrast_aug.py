"""
train_contrast_aug.py — Phase 3-A3: contrast-augmentation training runs.

Diagnosis (3-A1): E7's contrast sensitivity is module-amplified — under
contrast x0.7 the victim class is Normal (recall 0.0); SE costs -8.4pp,
rotation-aug -4.1pp, focal -14.5pp (within its family). 3-A2: per-image
variance restoration (stats_fix) recovers E7 to 0.9900 at x0.7 AND x0.5.

A3 tests the TRAINING-TIME alternative with a 3-run ablation around E7:

  e7_caug          E7 recipe + ColorJitter(contrast=0.5)   [main candidate]
  ms_rot_se_caug    E7 minus focal   (+ rot aug + caug)     [focal ablation]
  ms_nose_rot_caug   E7 minus SE      (+ rot aug + caug)   [SE ablation]

Controls (no new training): existing E7 / ms_nose / hybrid (root models/).
Protocol identical to Phase 1/2: Adam 1e-3, bs16, 20 epochs, seed 42,
best-by-validation, test never touched. Checkpoints -> phase3/models/.

Usage: python train_contrast_aug.py [--which e7_caug ...] [--epochs 20]
"""
import argparse
import sys
import time

import p3_paths  # noqa: F401
from common import get_device, set_seed
from trainer_p3 import run_training_p3

REGISTRY = {
    "e7_caug": dict(model_type="hybrid_ms", loss="focal",
                    augment_rotation=True,
                    model_kwargs={"use_se": True}, contrast_jitter=0.5),
    "ms_rot_se_caug": dict(model_type="hybrid_ms", loss="ce",
                           augment_rotation=True,
                           model_kwargs={"use_se": True},
                           contrast_jitter=0.5),
    "ms_nose_rot_caug": dict(model_type="hybrid_ms", loss="ce",
                             augment_rotation=True,
                             model_kwargs={"use_se": False},
                             contrast_jitter=0.5),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--which", nargs="*", default=list(REGISTRY))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    print(f"device={get_device()}", flush=True)
    for name in args.which:
        if name not in REGISTRY:
            raise SystemExit(f"unknown {name}; choose from {list(REGISTRY)}")
        spec = dict(REGISTRY[name])
        print(f"\n===== training {name} (caug={spec['contrast_jitter']}, "
              f"se={spec['model_kwargs'].get('use_se')}, "
              f"loss={spec['loss']}) =====", flush=True)
        t0 = time.time()
        run_training_p3(model_name=name, epochs=args.epochs, seed=args.seed,
                        **spec)
        print(f"[timing] {name} wall={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()