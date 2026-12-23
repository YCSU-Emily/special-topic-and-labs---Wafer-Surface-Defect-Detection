#!/usr/bin/env python
"""
calibrate_dtp.py — Research B: calibrate the adaptive token budget of
DTPHybrid on the VALIDATION set, then evaluate on TEST with a per-image
adaptive budget (test is never used for selection).

Protocol:
  1. Run dtp_rot on valid/ per-image (theta=None -> keep-all), record the
     scorer's per-token scores for every validation image.
  2. Sweep theta; pick the theta maximizing VALIDATION accuracy subject to
     mean spatial-token retention <= budget (default 50% of 196 = the
     fixed-pruning reference budget). Ties -> smaller mean budget.
  3. Evaluate on test/: (a) adaptive per-image budget with the calibrated
     theta, (b) fixed 50% top-k with the SAME scorer (fair control).
  4. Save results/dtp_calibration.json, results/dtp_results.csv and a plot.
"""
import argparse
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DEFAULT_DATA_ROOT, EXPECTED_CLASSES, MODELS_DIR,
                    PLOTS_DIR, RESULTS_DIR, build_model_from_ckpt,
                    full_metrics, get_device, get_transforms, save_json,
                    set_seed)
from research_models import DTPHybrid


def load_tensors(data_root, split, device):
    tf = get_transforms(False)
    ds = datasets.ImageFolder(os.path.join(data_root, split), transform=tf)
    assert ds.classes == EXPECTED_CLASSES
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4)
    xs, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            xs.append(x.to(device))
            ys.append(y.numpy())
    return torch.cat(xs), np.concatenate(ys)


def run_per_image(model, X, fixed_k=None):
    """Per-image forward; returns (preds, kept_tokens_spatial)."""
    model.eval()
    model._fixed_k = fixed_k
    preds, kept = [], []
    with torch.no_grad():
        for i in range(X.shape[0]):
            out = model(X[i:i + 1])
            preds.append(int(out.argmax(1).item()))
            kept.append(model.last_retained_tokens - 1)
    model._fixed_k = None
    model.theta = None
    return np.array(preds), np.array(kept)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    p.add_argument("--model", default="dtp_rot")
    p.add_argument("--budget", type=float, default=0.5)
    args = p.parse_args()

    device = get_device()
    set_seed(42)
    ckpt_path = os.path.join(MODELS_DIR, f"{args.model}_best.pth")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    assert ckpt.get("model_type") == "dtp", "checkpoint is not a DTPHybrid"

    # ---- fixed-k support for the fair control (same scorer, top-k) ----
    orig_prune = DTPHybrid._prune

    def prune_with_fixed(self, x):
        if getattr(self, "_fixed_k", None) is not None:
            cls, tokens = x[:, :1, :], x[:, 1:, :]
            scores = self.scorer(tokens).squeeze(-1)
            self.last_scores = scores.detach()
            k = self._fixed_k
            idx = torch.topk(scores, k, dim=-1).indices.sort(dim=-1).values
            gathered = torch.gather(tokens, 1, idx.unsqueeze(-1).expand(
                -1, -1, tokens.shape[-1]))
            self.last_retained_tokens = 1 + k
            return torch.cat([cls, gathered], dim=1)
        return orig_prune(self, x)

    DTPHybrid._prune = prune_with_fixed
    model = build_model_from_ckpt(ckpt, device)

    # ---- 1) collect scorer scores on VALID (per-image, keep-all) ----
    X_val, y_val = load_tensors(args.data_root, "valid", device)
    model.theta = None
    preds_v, _ = run_per_image(model, X_val)
    # scores: rerun to capture last_scores per image
    all_scores = []
    model.eval()
    with torch.no_grad():
        for i in range(X_val.shape[0]):
            model(X_val[i:i + 1])
            all_scores.append(model.last_scores[0].cpu().numpy())
    all_scores = np.concatenate(all_scores)

    # ---- 2) sweep theta on validation, budget-constrained ----
    probs = 1.0 / (1.0 + np.exp(-all_scores))
    thetas = np.unique(np.quantile(probs, np.linspace(0.5, 0.999, 40)))
    max_mean = args.budget * model.n_tokens
    best = None
    print(f"calibrating on valid ({X_val.shape[0]} images), "
          f"budget <= {max_mean:.0f} tokens")
    for thr in thetas:
        model.theta = float(thr)
        preds, kept = run_per_image(model, X_val)
        model.theta = None
        acc = float((preds == y_val).mean())
        mean_kept = float(kept.mean())
        if mean_kept <= max_mean:
            if best is None or acc > best["acc"] or (
                    acc == best["acc"] and mean_kept < best["mean_kept"]):
                best = {"theta": float(thr), "acc": acc,
                        "mean_kept": mean_kept}
    if best is None:
        raise SystemExit("no theta met the budget on validation")
    print("best valid config:", best)

    # ---- 3) test: adaptive (calibrated theta) vs fixed 50% (same scorer) ----
    X_test, y_test = load_tensors(args.data_root, "test", device)
    model.theta = best["theta"]
    pred_adaptive, kept = run_per_image(model, X_test)
    model.theta = None
    m_adaptive = full_metrics(y_test, pred_adaptive)

    k_fixed = int(args.budget * model.n_tokens)
    pred_fixed, _ = run_per_image(model, X_test, fixed_k=k_fixed)
    m_fixed = full_metrics(y_test, pred_fixed)

    per_class_kept = {c: float(kept[y_test == j].mean())
                      for j, c in enumerate(EXPECTED_CLASSES)}
    results = {
        "model": args.model,
        "calibration_split": "valid (test never used for selection)",
        "theta": best["theta"],
        "valid_acc_at_theta": round(best["acc"], 4),
        "valid_mean_tokens_at_theta": round(best["mean_kept"], 1),
        "budget_fraction": args.budget,
        "adaptive": {
            "test_accuracy": round(m_adaptive["accuracy"], 4),
            "test_f1_macro": round(m_adaptive["f1_macro"], 4),
            "mean_tokens_kept": round(float(kept.mean()), 1),
            "min_tokens_kept": int(kept.min()),
            "max_tokens_kept": int(kept.max()),
            "per_class_mean_tokens_kept": {c: round(v, 1)
                                            for c, v in per_class_kept.items()},
            "worst_class_recall": round(min(m_adaptive["per_class"][c]["recall"]
                                             for c in EXPECTED_CLASSES), 4),
        },
        "fixed_50pct_same_scorer": {
            "test_accuracy": round(m_fixed["accuracy"], 4),
            "test_f1_macro": round(m_fixed["f1_macro"], 4),
            "tokens_kept": k_fixed,
            "worst_class_recall": round(min(m_fixed["per_class"][c]["recall"]
                                             for c in EXPECTED_CLASSES), 4),
        },
    }
    save_json(results, os.path.join(RESULTS_DIR, "dtp_calibration.json"))

    # persist the calibrated model (theta included) for benchmarking
    calib_path = os.path.join(MODELS_DIR, f"{args.model}_calibrated.pth")
    torch.save({"state_dict": ckpt["state_dict"],
                "model_type": "dtp",
                "model_kwargs": ckpt.get("model_kwargs") or {},
                "num_classes": ckpt.get("num_classes", len(EXPECTED_CLASSES)),
                "theta": best["theta"],
                "calibration": {"split": "valid", "theta": best["theta"],
                                "valid_acc": best["acc"],
                                "valid_mean_tokens": best["mean_kept"]},
                "model_name": f"{args.model}_calibrated"}, calib_path)
    print("saved calibrated checkpoint:", calib_path)

    rows = []
    for tag, m in (("adaptive", m_adaptive), ("fixed_50pct", m_fixed)):
        for c in EXPECTED_CLASSES:
            rows.append({"mode": tag, "class": c,
                         "recall": round(m["per_class"][c]["recall"], 4),
                         "f1": round(m["per_class"][c]["f1"], 4),
                         "mean_tokens_kept":
                             round(float(kept.mean()) if tag == "adaptive"
                                   else k_fixed, 1)})
    with open(os.path.join(RESULTS_DIR, "dtp_results.csv"), "w",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- plot ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(EXPECTED_CLASSES, [per_class_kept[c] for c in EXPECTED_CLASSES],
                color="#1f77b4")
    axes[0].axhline(k_fixed, color="r", ls="--", label=f"fixed budget {k_fixed}")
    axes[0].set_ylabel("Mean tokens kept (spatial)")
    axes[0].set_title(f"DTP per-class token budget (theta={best['theta']:.3f})")
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].legend()
    x = np.arange(len(EXPECTED_CLASSES))
    axes[1].bar(x - 0.2, [m_adaptive["per_class"][c]["recall"]
                           for c in EXPECTED_CLASSES], 0.4, label="adaptive")
    axes[1].bar(x + 0.2, [m_fixed["per_class"][c]["recall"]
                           for c in EXPECTED_CLASSES], 0.4, label="fixed 50%")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(EXPECTED_CLASSES, rotation=45, ha="right",
                            fontsize=8)
    axes[1].set_ylabel("Recall")
    axes[1].set_title("Adaptive vs fixed pruning — per-class recall (test)")
    axes[1].legend()
    fig.tight_layout()
    os.makedirs(os.path.join(PLOTS_DIR, "research"), exist_ok=True)
    fig.savefig(os.path.join(PLOTS_DIR, "research",
                             "dtp_adaptive_vs_fixed.png"), dpi=150)
    plt.close(fig)

    print(json.dumps(results, indent=2))
    print("saved results/dtp_calibration.json, results/dtp_results.csv, plot")


if __name__ == "__main__":
    main()
