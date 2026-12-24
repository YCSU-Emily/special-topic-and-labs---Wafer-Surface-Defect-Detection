#!/usr/bin/env python
"""
eval_rot135_seeds.py — complete the seed table for the SELECTED model
(ms_nose_rot_caug): rot135 test accuracy for seeds 42-46. A5 measured
only {clean, x0.7}; the user's success criterion "不可用犧牲旋轉穩健性"
deserves 5-seed evidence for the selected model too. (e7_caug rot135
5-seed already exists in seed_stats_e7caug.json: mean 0.9903.)

Outputs: phase3/results/rot135_seeds_ms_nose_rot_caug.json
"""
import json
import os

import numpy as np
import torch

import p3_paths
import common
import research_eval as RE
from eval_contrast_aug import load_model_p3, build_condition

DEVICE = common.get_device()
DATA = common.DEFAULT_DATA_ROOT
SEEDS = (42, 43, 44, 45, 46)


def ckpt_path(seed):
    if seed == 42:
        return os.path.join(p3_paths.P3_MODELS,
                            "ms_nose_rot_caug_best.pth")
    return os.path.join(p3_paths.P3_MODELS,
                       f"ms_nose_rot_caug_s{seed}_best.pth")


def main():
    common.set_seed(42)
    X, y = RE.load_split_tensors(DATA, "test", DEVICE)
    y_np = np.asarray(y)
    Xr = build_condition(X, "rot135")
    rows = []
    for seed in SEEDS:
        p = ckpt_path(seed)
        ckpt = torch.load(p, map_location=DEVICE, weights_only=False)
        model = common.build_model_from_ckpt(ckpt, DEVICE)
        pred = RE.logits_of(model, Xr).argmax(1).cpu().numpy()
        mm = common.full_metrics(y_np, pred)
        rows.append({"seed": seed, "accuracy": round(mm["accuracy"], 4),
                    "f1_macro": round(mm["f1_macro"], 4),
                    "checkpoint": os.path.relpath(p,
                                                  p3_paths.PROJECT_ROOT)})
        print(f"[rot135] ms_nose_rot_caug s{seed}: "
              f"acc={rows[-1]['accuracy']}", flush=True)
        del model
        torch.cuda.empty_cache()
    a = np.array([r["accuracy"] for r in rows])
    n = len(a)
    mean, std = float(a.mean()), float(a.std(ddof=1))
    se = std / np.sqrt(n)
    t975 = {3: 3.182, 4: 2.776, 5: 2.571}.get(n, 2.0)
    summary = {"model": "ms_nose_rot_caug", "condition": "rot135_test",
               "n": n, "mean": round(mean, 4), "std": round(std, 4),
               "ci95": [round(mean - t975 * se, 4),
                        round(mean + t975 * se, 4)],
               "e7_rot135_5seed_mean": 0.9881}
    out = os.path.join(p3_paths.P3_RESULTS,
                       "rot135_seeds_ms_nose_rot_caug.json")
    with open(out, "w") as f:
        json.dump({"rows": rows, "summary": summary}, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()