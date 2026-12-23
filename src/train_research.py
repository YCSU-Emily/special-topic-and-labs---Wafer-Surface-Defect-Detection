#!/usr/bin/env python
"""
train_research.py — PART 2/4: train the research-upgrade models.

Models (all with the SAME protocol: Adam 1e-3, bs=16, 20 epochs, seed 42,
best-by-validation, test set never touched):

  stn          Spatial Transformer CNN (Research A), no rotation aug —
               the STN must learn canonicalisation by itself.
  ms_se        HybridMS multi-scale fusion + SE attention (Research C).
  ms_nose      HybridMS WITHOUT SE (ablation of the attention module).
  ms_rot_se   HybridMS + SE + rotation augmentation — proposed model (E7).
  hybrid_focal HybridCNNTransformer trained with Focal Loss (Research D).
  dtp_rot      DTPHybrid learnable dynamic token pruning + rotation aug
               (Research B), k_train_ratio=0.5.
  ms_rot_se_focal  ms_rot_se + focal loss (final combination attempt).

Usage:
  python train_research.py --which stn ms_se ms_nose ms_rot_se \
      hybrid_focal dtp_rot ms_rot_se_focal --epochs 20
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DEFAULT_DATA_ROOT, get_device, set_seed
from trainer import run_training

REGISTRY = {
    "stn": dict(model_type="stn", channels=(16, 32, 64),
                augment_rotation=False, model_kwargs={}),
    "ms_se": dict(model_type="hybrid_ms",
                  augment_rotation=False,
                  model_kwargs={"use_se": True}),
    "ms_nose": dict(model_type="hybrid_ms",
                    augment_rotation=False,
                    model_kwargs={"use_se": False}),
    "ms_rot_se": dict(model_type="hybrid_ms",
                      augment_rotation=True,
                      model_kwargs={"use_se": True}),
    "hybrid_focal": dict(model_type="hybrid", loss="focal",
                         augment_rotation=False, model_kwargs={}),
    "dtp_rot": dict(model_type="dtp", augment_rotation=True,
                    model_kwargs={"k_train_ratio": 0.5, "min_keep": 25}),
    "ms_rot_se_focal": dict(model_type="hybrid_ms", loss="focal",
                             augment_rotation=True,
                             model_kwargs={"use_se": True}),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--which", nargs="+", default=list(REGISTRY))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)
    print(f"device={get_device()}")
    for name in args.which:
        if name not in REGISTRY:
            raise SystemExit(f"unknown model {name}; choose from "
                             f"{list(REGISTRY)}")
        spec = dict(REGISTRY[name])
        print(f"\n===== training {name} ({spec['model_type']}, "
              f"rot_aug={spec['augment_rotation']}, "
              f"loss={spec.get('loss', 'ce')}) =====", flush=True)
        run_training(model_name=name, epochs=args.epochs,
                    data_root=args.data_root, seed=args.seed,
                    **spec)


if __name__ == "__main__":
    main()
