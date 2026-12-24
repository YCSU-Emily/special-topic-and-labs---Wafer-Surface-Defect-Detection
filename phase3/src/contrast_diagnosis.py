#!/usr/bin/env python
"""
contrast_diagnosis.py — Phase 3-A1: root-cause diagnosis of contrast
sensitivity (EVALUATION ONLY, no training; uses existing Phase-1
checkpoints).

Hypotheses under test (from phase3_research_plan §1.1):
  H1 distribution shift (no input normalization -> amplitude compression);
  H2 SE module amplifies amplitude shift;
  H3 rotation augmentation over-fits training contrast/blur statistics;
  H4 focal loss under-trains low-amplitude (low-confidence-like) samples.

Design: 7 module-isolating checkpoints x {clean, contrast_x0.7, contrast_x0.5}
  baseline          = E0 (plain CNN)
  hybrid            = E1 (CNN+Transformer)
  ms_se             = E3  (multi-scale + SE, no rot-aug, no focal)
  ms_nose            = E3b (multi-scale, no SE)
  ms_rot_se         = E3c (multi-scale + SE + rot-aug, no focal)
  hybrid_focal      = E6  (hybrid + focal)
  ms_rot_se_focal   = E7  (full)

Attribution pairs (delta acc clean->shift):
  SE:       ms_se - ms_nose
  rotation: ms_rot_se - ms_se   (and E7 - E6 within focal family)
  focal:    hybrid_focal - hybrid (and E7 - ms_rot_se)
  backbone: baseline vs hybrid (H1 amplitude sensitivity of CNN backbone)

Also recorded per condition: per-class recall, mean max-prob, mean entropy,
logit spread, latency; plus train-vs-test pixel mean/std distributions.

Shift definition identical to phase2 proxy_domain_shift.contrast():
per-image mean-centered scaling, deterministic.

Outputs: phase3/results/contrast_diagnosis.csv / .json
"""
import csv
import json
import os
import sys
import time

import numpy as np
import torch

import p3_paths  # noqa: F401  (sys.path + dirs)
import common
import research_eval as RE

DEVICE = common.get_device()
DATA = common.DEFAULT_DATA_ROOT
MODELS = ("baseline", "hybrid", "ms_se", "ms_nose", "ms_rot_se",
          "hybrid_focal", "ms_rot_se_focal")
CONDITIONS = ("clean", "contrast_x0.7", "contrast_x0.5")


def contrast(X, scale):
    """Identical to phase2/src/proxy_domain_shift.py:contrast()."""
    m = X.mean(dim=(1, 2, 3), keepdim=True)
    return ((X - m) * scale + m).clamp(0, 1)


def per_image_stats(X):
    m = X.mean(dim=(1, 2, 3))
    s = X.std(dim=(1, 2, 3))
    return {"mean_of_means": float(m.mean()),
            "mean_of_stds": float(s.mean()),
            "std_of_stds": float(s.std()),
            "std_p05": float(torch.quantile(s, 0.05)),
            "std_p50": float(torch.quantile(s, 0.50)),
            "std_p95": float(torch.quantile(s, 0.95))}


def confidence_stats(logits):
    p = torch.softmax(logits, dim=1)
    maxprob = p.max(dim=1).values
    entropy = -(p * torch.log(p.clamp_min(1e-12))).sum(dim=1)
    return {"mean_maxprob": float(maxprob.mean()),
            "mean_entropy": float(entropy.mean()),
            "logit_std_mean": float(logits.std(dim=1).mean())}


def load_train_pixel_sample(n_batches=8, bs=64):
    """First n_batches*bs training images for the pixel-distribution
    reference (same transforms as test: Resize+ToTensor, no normalization)."""
    from torch.utils.data import DataLoader
    from torchvision import datasets
    tf = common.get_transforms(False)
    ds = datasets.ImageFolder(os.path.join(DATA, "train"), transform=tf)
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4)
    xs = []
    with torch.no_grad():
        for x, _ in loader:
            xs.append(x)
            if len(xs) >= n_batches:
                break
    return torch.cat(xs)


def main():
    common.set_seed(42)
    cfg = {"script": "contrast_diagnosis.py", "purpose": "Phase3-A1 module "
           "attribution of contrast sensitivity (no training)",
           "seed": 42, "device": str(DEVICE),
           "torch": torch.__version__,
           "models": list(MODELS), "conditions": list(CONDITIONS),
           "shift_def": "per-image mean-centered scale (identical to phase2 "
           "proxy_domain_shift.contrast)", "split": "test (702)",
           "git_commit": "see repo (phase3 work committed locally)"}
    X, y = RE.load_split_tensors(DATA, "test", DEVICE)
    y_np = np.asarray(y)
    Xtr = load_train_pixel_sample()

    pixel = {"train_sample512": per_image_stats(Xtr.to(DEVICE)),
             "test_clean": per_image_stats(X),
             "test_x0.7": per_image_stats(contrast(X, 0.7)),
             "test_x0.5": per_image_stats(contrast(X, 0.5))}

    rows = []
    for name in MODELS:
        model, _, path = RE.load_model(name, DEVICE)
        for cond in CONDITIONS:
            if cond == "clean":
                Xc = X
            elif cond == "contrast_x0.7":
                Xc = contrast(X, 0.7)
            else:
                Xc = contrast(X, 0.5)
            torch.cuda.synchronize()
            t0 = time.time()
            logits = RE.logits_of(model, Xc)
            torch.cuda.synchronize()
            dt = (time.time() - t0) * 1000.0
            pred = logits.argmax(1).cpu().numpy()
            mm = common.full_metrics(y_np, pred)
            worst = min(common.EXPECTED_CLASSES,
                        key=lambda c: mm["per_class"][c]["recall"])
            conf = confidence_stats(logits)
            rows.append({
                "model": name, "condition": cond,
                "accuracy": round(mm["accuracy"], 4),
                "f1_macro": round(mm["f1_macro"], 4),
                "worst_class": worst,
                "worst_class_recall": round(
                    mm["per_class"][worst]["recall"], 4),
                "checkpoint": os.path.relpath(path, p3_paths.PROJECT_ROOT),
                "latency_ms_per_img": round(dt / len(y_np), 4),
                **{k: round(v, 5) for k, v in conf.items()},
                "per_class_recall": {c: round(mm["per_class"][c]["recall"], 4)
                                     for c in common.EXPECTED_CLASSES},
            })
            r = rows[-1]
            print(f"[diag] {name:18s} {cond:13s} acc={r['accuracy']} "
                  f"worst={r['worst_class']}({r['worst_class_recall']}) "
                  f"maxprob={r['mean_maxprob']} logit_std={r['logit_std_mean']}",
                  flush=True)
        del model
        torch.cuda.empty_cache()

    # ---- attribution: delta acc (clean -> shift) per model ----
    acc = {(r["model"], r["condition"]): r["accuracy"] for r in rows}
    pairs = {
        "H2_SE__ms_se_minus_ms_nose": ("ms_se", "ms_nose"),
        "H3_rotation__ms_rot_se_minus_ms_se": ("ms_rot_se", "ms_se"),
        "H4_focal__hybrid_focal_minus_hybrid": ("hybrid_focal", "hybrid"),
        "H4_focal__E7_minus_ms_rot_se": ("ms_rot_se_focal", "ms_rot_se"),
        "H1_backbone__baseline_minus_hybrid": ("baseline", "hybrid"),
    }
    attribution = {}
    for label, (a, b) in pairs.items():
        attribution[label] = {
            cond: {"delta_a_minus_b": round(acc[(a, cond)] - acc[(b, cond)], 4),
                   "a": acc[(a, cond)], "b": acc[(b, cond)]}
            for cond in CONDITIONS}
    # per-model degradation vs own clean
    degradation = {m: {c: round(acc[(m, c)] - acc[(m, "clean")], 4)
                       for c in ("contrast_x0.7", "contrast_x0.5")}
                   for m in MODELS}

    out_csv = os.path.join(p3_paths.P3_RESULTS, "contrast_diagnosis.csv")
    with open(out_csv, "w", newline="") as f:
        keys = [k for k in rows[0] if k != "per_class_recall"]
        w = csv.DictWriter(f, fieldnames=keys + ["per_class_recall"])
        w.writeheader()
        w.writerows(rows)
    out_json = os.path.join(p3_paths.P3_RESULTS, "contrast_diagnosis.json")
    with open(out_json, "w") as f:
        json.dump({"config": cfg, "pixel_distribution": pixel,
                   "rows": rows, "attribution_pairs": attribution,
                   "degradation_vs_clean": degradation}, f, indent=2)
    print(f"\nsaved {out_csv} and {out_json}", flush=True)


if __name__ == "__main__":
    main()