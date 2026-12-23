#!/usr/bin/env python
"""
rotation_evaluation.py — Experiment B (evaluation half): rotation robustness.

* Builds rotated copies of the SAME test images: 0deg (original), 90, 180,
  270 degrees, using torch.rot90 on the preprocessed GPU tensors — so BOTH
  models are evaluated on EXACTLY identical transformed images.
* Compares Baseline vs Rotation Model: accuracy, Macro F1, per-class recall.
* The training augmentation is NEVER applied to test data here; rotation is
  applied as an explicit, deterministic test-time transformation.
* Also renders an example grid (plots/rotation_examples.png) using the
  test_images/ showcase folder for the report.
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
                    PLOTS_DIR, RESULTS_DIR, CNN, full_metrics, get_device,
                    get_transforms, save_json, set_seed)

ANGLES = [0, 90, 180, 270]


def load_model(name, device):
    from common import build_model_from_ckpt
    ckpt_path = os.path.join(MODELS_DIR, f"{name}_best.pth")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    return build_model_from_ckpt(ckpt, device), ckpt_path


def main():
    p = argparse.ArgumentParser(description="Rotation robustness evaluation.")
    p.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    p.add_argument("--models", nargs="*",
                   default=["baseline", "rotation", "hybrid", "hybrid_rot"])
    args = p.parse_args()

    device = get_device()
    set_seed(42)

    tf = get_transforms(False)  # plain eval preprocessing — no augmentation
    ds = datasets.ImageFolder(os.path.join(args.data_root, "test"), transform=tf)
    assert ds.classes == EXPECTED_CLASSES
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4)

    xs, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            xs.append(x.to(device))
            ys.append(y.numpy())
    X = torch.cat(xs, dim=0)
    y = np.concatenate(ys)
    print(f"Test images: {tuple(X.shape)}")

    results = {}
    for name in args.models:
        model, _ = load_model(name, device)
        results[name] = {}
        for ang in ANGLES:
            k = {0: 0, 90: 1, 180: 2, 270: 3}[ang]
            Xr = torch.rot90(X, k, dims=(-2, -1)) if k else X
            preds = []
            with torch.no_grad():
                for i in range(0, Xr.shape[0], 256):
                    preds.append(model(Xr[i:i + 256]).argmax(1).cpu().numpy())
            yp = np.concatenate(preds)
            m = full_metrics(y, yp)
            results[name][str(ang)] = {
                "accuracy": round(m["accuracy"], 4),
                "f1_macro": round(m["f1_macro"], 4),
                "per_class_recall": {c: round(m["per_class"][c]["recall"], 4)
                                     for c in EXPECTED_CLASSES},
            }
            print(f"[rot] {name:9s} {ang:3d}deg  acc={m['accuracy']:.4f} "
                  f"macroF1={m['f1_macro']:.4f}")

    save_json({"angles": ANGLES, "models": args.models, "results": results},
              os.path.join(RESULTS_DIR, "rotation_robustness.json"))

    # CSV
    with open(os.path.join(RESULTS_DIR, "rotation_robustness.csv"), "w",
              newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "angle_deg", "accuracy", "f1_macro"] +
                   [f"recall_{c}" for c in EXPECTED_CLASSES])
        for name in args.models:
            for ang in ANGLES:
                r = results[name][str(ang)]
                w.writerow([name, ang, r["accuracy"], r["f1_macro"]] +
                           [r["per_class_recall"][c] for c in EXPECTED_CLASSES])

    # plot: accuracy & macro F1 vs angle
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for name in args.models:
        accs = [results[name][str(a)]["accuracy"] for a in ANGLES]
        f1s = [results[name][str(a)]["f1_macro"] for a in ANGLES]
        axes[0].plot(ANGLES, accs, marker="o", label=name)
        axes[1].plot(ANGLES, f1s, marker="o", label=name)
    axes[0].set_xlabel("Test-image rotation (deg)")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Rotation robustness — Accuracy")
    axes[0].set_xticks(ANGLES)
    axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("Test-image rotation (deg)")
    axes[1].set_ylabel("Macro F1")
    axes[1].set_title("Rotation robustness — Macro F1")
    axes[1].set_xticks(ANGLES)
    axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.join(PLOTS_DIR, "rotation_comparison"), exist_ok=True)
    fig.savefig(os.path.join(PLOTS_DIR, "rotation_comparison",
                             "rotation_robustness.png"), dpi=150)
    plt.close(fig)

    # example grid from test_images/ showcase folder
    showcase = os.path.join(args.data_root, "test_images")
    if os.path.isdir(showcase):
        files = sorted(f for f in os.listdir(showcase) if f.lower().endswith((".jpg", ".png")))
        n_show = min(9, len(files))
        fig, axes = plt.subplots(n_show, len(ANGLES),
                                 figsize=(2.2 * len(ANGLES), 2.2 * n_show))
        from PIL import Image
        import torchvision.transforms as T
        for r, fn in enumerate(files[:n_show]):
            img = Image.open(os.path.join(showcase, fn)).convert("RGB")
            arr = T.ToTensor()(img).unsqueeze(0).to(device)
            for c, ang in enumerate(ANGLES):
                k = {0: 0, 90: 1, 180: 2, 270: 3}[ang]
                ar = torch.rot90(arr, k, dims=(-2, -1)) if k else arr
                ax = axes[r, c] if n_show > 1 else axes[c]
                ax.imshow(ar.squeeze(0).permute(1, 2, 0).cpu().numpy())
                ax.set_axis_off()
                if r == 0:
                    ax.set_title(f"{ang}°", fontsize=10)
        fig.suptitle("Same test images rotated 0/90/180/270° (examples)", y=0.995)
        fig.tight_layout()
        os.makedirs(os.path.join(PLOTS_DIR, "rotation_comparison"), exist_ok=True)
        fig.savefig(os.path.join(PLOTS_DIR, "rotation_comparison",
                                 "rotation_examples.png"), dpi=130,
                    bbox_inches="tight")
        plt.close(fig)

    print("Saved results/rotation_robustness.json/.csv and plots.")


if __name__ == "__main__":
    main()
