#!/usr/bin/env python
"""
proxy_domain_shift.py — Task 5: PROXY domain-shift robustness.

HONEST SCOPE NOTE: the local dataset is single-source; a true cross-fab
experiment needs a second fab's data (availability assessed in
phase2/reports/cross_dataset_feasibility_zh_TW.md — WM-811K is a
different modality and cannot serve as a drop-in target). What we CAN
measure rigorously here is robustness to IMAGING-CONDITION shifts that
stand in for fab differences (illumination, optics, sensor). These
numbers are proxies and are labelled as such everywhere.

Shifts applied to the independent test set (deterministic, seed fixed):
  gaussian blur sigma {0.5, 1.0, 2.0}
  contrast scale {0.7, 0.5}
  brightness shift {-0.15, +0.15}
  additive gaussian noise sigma {0.05, 0.1, 0.2}  (Phase-1 comparable)
Models: baseline (E0), hybrid (E1), ms_rot_se_focal (E7).
Outputs: phase2/results/proxy_domain_shift.csv + .json
"""
import csv
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets

import p2_paths  # noqa: F401
import common
import research_eval as RE

DEVICE = common.get_device()
DATA = common.DEFAULT_DATA_ROOT


def gaussian_blur(X, sigma):
    """Depthwise gaussian blur via conv with a fixed kernel."""
    k = int(2 * round(3 * sigma) + 1)
    x = torch.arange(k, device=X.device, dtype=X.dtype) - (k - 1) / 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    kern = torch.outer(g, g).view(1, 1, k, k).repeat(3, 1, 1, 1)
    pad = k // 2
    return F.conv2d(F.pad(X, (pad, pad, pad, pad), mode="replicate"),
                    kern, groups=3)


def contrast(X, scale):
    m = X.mean(dim=(1, 2, 3), keepdim=True)
    return ((X - m) * scale + m).clamp(0, 1)


def brightness(X, delta):
    return (X + delta).clamp(0, 1)


SHIFTS = (
    ("blur_s0.5", lambda X: gaussian_blur(X, 0.5)),
    ("blur_s1.0", lambda X: gaussian_blur(X, 1.0)),
    ("blur_s2.0", lambda X: gaussian_blur(X, 2.0)),
    ("contrast_x0.7", lambda X: contrast(X, 0.7)),
    ("contrast_x0.5", lambda X: contrast(X, 0.5)),
    ("brightness_-0.15", lambda X: brightness(X, -0.15)),
    ("brightness_+0.15", lambda X: brightness(X, +0.15)),
    ("noise_s0.05", None),   # stochastic, seeded separately
    ("noise_s0.1", None),
    ("noise_s0.2", None),
)
NOISE_SIGMAS = {"noise_s0.05": 0.05, "noise_s0.1": 0.1, "noise_s0.2": 0.2}

MODELS = ("baseline", "hybrid", "ms_rot_se_focal")


def main():
    common.set_seed(42)
    X, y = RE.load_split_tensors(DATA, "test", DEVICE)
    y_np = np.asarray(y)
    rows = []

    def add_row(name, sname, pred):
        mm = common.full_metrics(y_np, pred)
        worst_c = min(common.EXPECTED_CLASSES,
                      key=lambda c: mm["per_class"][c]["recall"])
        rows.append({"model": name, "shift": sname,
                     "accuracy": round(mm["accuracy"], 4),
                     "f1_macro": round(mm["f1_macro"], 4),
                     "worst_class": worst_c,
                     "worst_class_recall": round(
                         mm["per_class"][worst_c]["recall"], 4)})

    # clean reference
    for name in MODELS:
        model, _, _ = RE.load_model(name, DEVICE)
        pred = RE.logits_of(model, X).argmax(1).cpu().numpy()
        add_row(name, "clean", pred)
        del model
    g = torch.Generator(device=DEVICE)
    for name in MODELS:
        model, _, _ = RE.load_model(name, DEVICE)
        for sname, fn in SHIFTS:
            if fn is None:
                g.manual_seed(123)
                Xs = (X + NOISE_SIGMAS[sname]
                       * torch.randn(X.shape, generator=g,
                                     device=DEVICE)).clamp(0, 1)
            else:
                Xs = fn(X)
            pred = RE.logits_of(model, Xs).argmax(1).cpu().numpy()
            add_row(name, sname, pred)
            r = rows[-1]
            print(f"[shift] {name} {sname}: acc={r['accuracy']} "
                  f"f1m={r['f1_macro']} worst={r['worst_class_recall']}",
                  flush=True)
        del model
    with open(os.path.join(p2_paths.P2_RESULTS,
                           "proxy_domain_shift.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for name in MODELS:
        clean = next(r for r in rows
                     if r["model"] == name and r["shift"] == "clean")
        summary[name] = {
            r["shift"]: {
                "acc": r["accuracy"],
                "acc_delta_vs_clean": round(r["accuracy"]
                                            - clean["accuracy"], 4),
                "f1m_delta_vs_clean": round(r["f1_macro"]
                                             - clean["f1_macro"], 4),
                "worst_recall_delta_vs_clean": round(
                    r["worst_class_recall"] - clean["worst_class_recall"], 4),
            }
            for r in rows if r["model"] == name and r["shift"] != "clean"}
    with open(os.path.join(p2_paths.P2_RESULTS,
                           "proxy_domain_shift.json"), "w") as f:
        json.dump({"note": "PROXY imaging-condition shifts (NOT real "
                            "cross-fab); deterministic (noise seed 123); "
                            "deltas vs clean per model",
                   "deltas_vs_clean": summary}, f, indent=2)
    print("saved proxy_domain_shift.csv/json", flush=True)


if __name__ == "__main__":
    main()