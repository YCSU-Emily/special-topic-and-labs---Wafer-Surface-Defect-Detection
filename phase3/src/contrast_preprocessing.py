#!/usr/bin/env python
"""
contrast_preprocessing.py — Phase 3-A2: inference-time preprocessing as a
contrast-robustness fix (EVALUATION ONLY, no retraining).

3-A1 established: the x0.7 collapse is module-driven (SE/rot-aug/focal
amplify amplitude sensitivity) and the victim class is Normal (lowest
intrinsic contrast). This script tests whether cheap INFERENCE-TIME
preprocessing restores the training input distribution:

  stats_fix : per-image variance restoration — scale each image's deviation
              from its mean so its std matches the TRAIN mean per-image std
              (0.2598, measured in 3-A1). Cap scale at 4x, clamp [0,1].
  clahe_2.0 : CLAHE clipLimit=2.0, 8x8 tiles, per-channel (cv2, uint8 path)
  clahe_4.0 : CLAHE clipLimit=4.0
  gamma_0.6/0.8/1.25/1.5 : elementwise X**gamma on [0,1]

Critical control: the SAME preprocessing is applied to CLEAN test images —
a fix that degrades clean accuracy is not a fix (hidden cost).

Models: ms_rot_se_focal (E7), ms_nose (SE-free MS), hybrid (E1 reference).
Outputs: phase3/results/contrast_preprocessing.csv / .json (+ latency).
"""
import csv
import json
import os
import time

import cv2
import numpy as np
import torch

import p3_paths  # noqa: F401
import common
import research_eval as RE

DEVICE = common.get_device()
DATA = common.DEFAULT_DATA_ROOT
MODELS = ("ms_rot_se_focal", "ms_nose", "hybrid")
CONDS = ("clean", "contrast_x0.7", "contrast_x0.5")
TRAIN_STD_REF = 0.2598  # mean per-image train std (3-A1 measurement)
CAP = 4.0


def contrast(X, scale):
    m = X.mean(dim=(1, 2, 3), keepdim=True)
    return ((X - m) * scale + m).clamp(0, 1)


def stats_fix(X, ref=TRAIN_STD_REF):
    m = X.mean(dim=(1, 2, 3), keepdim=True)
    s = X.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-4)
    scale = (ref / s).clamp(max=CAP)
    return ((X - m) * scale + m).clamp(0, 1)


def gamma(X, g):
    return (X.clamp(0, 1) ** g)


def clahe(X, clip):
    """Per-channel CLAHE on the uint8 path. X: float [0,1] tensor -> same."""
    u8 = (X * 255.0).round().to(torch.uint8)
    out = torch.empty_like(u8)
    cl = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    for i in range(X.shape[0]):
        img = u8[i].permute(1, 2, 0).cpu().numpy()  # HWC
        out[i] = torch.from_numpy(
            np.stack([cl.apply(img[:, :, c]) for c in range(3)], axis=-1)
        ).permute(2, 0, 1)  # HWC -> CHW
    return out.to(X.dtype) / 255.0


PRE = {
    "none": lambda X: X,
    "stats_fix": lambda X: stats_fix(X),
    "clahe_2.0": lambda X: clahe(X, 2.0),
    "clahe_4.0": lambda X: clahe(X, 4.0),
    "gamma_0.6": lambda X: gamma(X, 0.6),
    "gamma_0.8": lambda X: gamma(X, 0.8),
    "gamma_1.25": lambda X: gamma(X, 1.25),
    "gamma_1.5": lambda X: gamma(X, 1.5),
}


def main():
    common.set_seed(42)
    X, y = RE.load_split_tensors(DATA, "test", DEVICE)
    y_np = np.asarray(y)
    base = {"clean": X,
            "contrast_x0.7": contrast(X, 0.7),
            "contrast_x0.5": contrast(X, 0.5)}

    # latency of each preprocessing op (100-image sample, CPU wall clock)
    lat = {}
    Xs = base["contrast_x0.7"][:100]
    for name, fn in PRE.items():
        if name == "none":
            lat[name] = 0.0
            continue
        torch.cuda.synchronize()
        t0 = time.time()
        _ = fn(Xs)
        torch.cuda.synchronize()
        lat[name] = round((time.time() - t0) * 1000.0 / 100, 3)  # ms/img
    print("preprocessing latency (ms/img):", lat, flush=True)

    rows = []
    for mname in MODELS:
        model, _, path = RE.load_model(mname, DEVICE)
        for cond in CONDS:
            for pname, fn in PRE.items():
                Xp = fn(base[cond])
                pred = RE.logits_of(model, Xp).argmax(1).cpu().numpy()
                mm = common.full_metrics(y_np, pred)
                worst = min(common.EXPECTED_CLASSES,
                            key=lambda c: mm["per_class"][c]["recall"])
                rows.append({
                    "model": mname, "condition": cond, "preproc": pname,
                    "accuracy": round(mm["accuracy"], 4),
                    "f1_macro": round(mm["f1_macro"], 4),
                    "worst_class": worst,
                    "worst_class_recall": round(
                        mm["per_class"][worst]["recall"], 4),
                    "normal_recall": round(
                        mm["per_class"]["Normal"]["recall"], 4),
                    "preproc_ms_per_img": lat[pname],
                    "checkpoint": os.path.relpath(path,
                                                  p3_paths.PROJECT_ROOT),
                })
                r = rows[-1]
                print(f"[pre] {mname:16s} {cond:13s} {pname:10s} "
                      f"acc={r['accuracy']} worst={r['worst_class']}"
                      f"({r['worst_class_recall']}) Normal={r['normal_recall']}",
                      flush=True)
        del model
        torch.cuda.empty_cache()

    out_csv = os.path.join(p3_paths.P3_RESULTS, "contrast_preprocessing.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    # summary: best preproc per (model, condition) + clean-cost control
    summary = {}
    for mname in MODELS:
        summary[mname] = {}
        for cond in CONDS:
            clean_acc = next(r["accuracy"] for r in rows
                             if r["model"] == mname and r["condition"] == "clean"
                             and r["preproc"] == "none")
            best = max((r for r in rows if r["model"] == mname
                        and r["condition"] == cond),
                       key=lambda r: r["accuracy"])
            summary[mname][cond] = {
                "clean_none_acc": clean_acc,
                "best_preproc": best["preproc"],
                "best_acc": best["accuracy"],
                "acc_delta_vs_none": round(best["accuracy"] - clean_acc, 4),
                "normal_recall": best["normal_recall"],
            }
    out_json = os.path.join(p3_paths.P3_RESULTS,
                            "contrast_preprocessing.json")
    with open(out_json, "w") as f:
        json.dump({"config": {"train_std_ref": TRAIN_STD_REF,
                             "cap": CAP, "seed": 42,
                             "latency_ms_per_img": lat},
                   "rows": rows, "summary": summary}, f, indent=2)
    print(f"\nsaved {out_csv} and {out_json}", flush=True)


if __name__ == "__main__":
    main()