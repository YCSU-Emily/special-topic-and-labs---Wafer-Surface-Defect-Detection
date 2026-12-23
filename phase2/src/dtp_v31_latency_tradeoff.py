#!/usr/bin/env python
"""
dtp_v31_latency_tradeoff.py — supplementary latency measurement for the
DTP v3.1 accuracy-vs-budget trade-off curve.

The pre-registered validation rule (calibrate_dtp_v3.py) chose fixed_196
(no pruning) because accuracy-maximization dominates; the dynamic budget
predictor collapsed to keep-all (P(k=196)=0.9998). This script measures
bs=1 wall-clock latency at each fixed budget so the report can quantify
what speedup IS achievable at accuracy-tolerant operating points.
Latency is a property of (model, policy) — no accuracy-based selection
happens here; the selected-policy test result stays in
dtp_v31_calibration.json / dtp_v31_test.json.
"""
import json
import os

import numpy as np
import torch

import p2_paths  # noqa: F401
import common
import research_eval as RE
from calibrate_dtp_v3 import build, latency_bs1, DEVICE, DATA

KS = (50, 98, 147, 196)


def main():
    common.set_seed(42)
    ckpt = torch.load(os.path.join(p2_paths.P2_MODELS,
                                   "dtp_v31_best.pth"),
                      map_location=DEVICE, weights_only=False)
    model = build(ckpt)
    X_test, _ = RE.load_split_tensors(DATA, "test", DEVICE)
    model.eval()
    model.dynamic_budget = False
    out = {}
    for k in KS:
        model.fixed_eval_k = k
        ms = latency_bs1(model, X_test[:200])
        out[f"fixed_{k}"] = {"latency_ms_per_image": round(ms, 4)}
        print(f"fixed_{k}: {ms:.4f} ms/img", flush=True)
    full = out["fixed_196"]["latency_ms_per_image"]
    for k in KS:
        out[f"fixed_{k}"]["speedup_vs_full_x"] = round(
            full / out[f"fixed_{k}"]["latency_ms_per_image"], 3)
    out["protocol"] = ("bs=1 loop, 200 test images, 5 repeats, "
                       "synchronize, warm-up 20 (Phase-1 methodology); "
                       "GPU otherwise idle")
    with open(os.path.join(p2_paths.P2_RESULTS,
                           "dtp_v31_latency_tradeoff.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("saved dtp_v31_latency_tradeoff.json", flush=True)


if __name__ == "__main__":
    main()