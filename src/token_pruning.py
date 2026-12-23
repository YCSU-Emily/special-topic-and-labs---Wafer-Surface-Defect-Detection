#!/usr/bin/env python
"""
token_pruning.py — PART 5 evaluation: measure recognition accuracy and
REAL GPU latency impact of token pruning at retention 100/75/50/25%.

* Loads the trained hybrid checkpoint.
* For each retention level, runs the test set and records:
    - accuracy / macro F1
    - actual retained tokens per image (measured from the model, not assumed)
    - model-only GPU latency (bs=1 and bs=16, warm-up + sync + repeats)
* Saves results/token_pruning_results.csv and a retention comparison plot.
"""
import argparse
import csv
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DEFAULT_DATA_ROOT, EXPECTED_CLASSES, MODELS_DIR,
                    PLOTS_DIR, RESULTS_DIR, full_metrics, get_device,
                    get_transforms, set_seed)
from hybrid_model import HybridCNNTransformer

RETENTIONS = [1.0, 0.75, 0.50, 0.25]


def build_pruned_model(ckpt, retention, device):
    model = HybridCNNTransformer(num_classes=ckpt.get("num_classes", 9),
                                 retention=retention)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()


def measure_latency(model, X, batch_size, repeats=5):
    n = X.shape[0]
    with torch.inference_mode():
        for i in range(0, min(32 * batch_size, n), batch_size):
            model(X[i:i + batch_size])
    torch.cuda.synchronize()
    totals = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            for i in range(0, n, batch_size):
                model(X[i:i + batch_size])
        torch.cuda.synchronize()
        totals.append(time.perf_counter() - t0)
    per_img = [t / n for t in totals]
    return float(np.mean(per_img)) * 1e3, float(np.std(per_img)) * 1e3


def main():
    p = argparse.ArgumentParser(description="Token pruning evaluation.")
    p.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    p.add_argument("--model", nargs="*", default=["hybrid"],
                   help="trained hybrid checkpoint names (e.g. hybrid hybrid_rot)")
    args = p.parse_args()

    device = get_device()
    set_seed(42)

    tf = get_transforms(False)
    ds = datasets.ImageFolder(os.path.join(args.data_root, "test"), transform=tf)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4)
    xs, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            xs.append(x.to(device)); ys.append(y.numpy())
    X = torch.cat(xs); y = np.concatenate(ys)

    rows = []
    for model_name in args.model:
        ckpt = torch.load(os.path.join(MODELS_DIR, f"{model_name}_best.pth"),
                         map_location=device, weights_only=False)
        for r in RETENTIONS:
            model = build_pruned_model(ckpt, r, device)
            preds = []
            retained = set()
            with torch.inference_mode():
                for i in range(0, X.shape[0], 256):
                    out = model(X[i:i + 256])
                    preds.append(out.argmax(1).cpu().numpy())
                    retained.add(model.last_retained_tokens)
            yp = np.concatenate(preds)
            m = full_metrics(y, yp)
            lat1, s1 = measure_latency(model, X, 1)
            lat16, s16 = measure_latency(model, X, 16)
            rows.append({
                "model": model_name, "retention": r,
                "retained_tokens_per_image": sorted(retained),
                "test_accuracy": round(m["accuracy"], 4),
                "f1_macro": round(m["f1_macro"], 4),
                "latency_bs1_ms_per_image": round(lat1, 4),
                "latency_bs1_std_ms": round(s1, 4),
                "latency_bs16_ms_per_image": round(lat16, 4),
                "latency_bs16_std_ms": round(s16, 4),
                "fps_bs1": round(1000.0 / lat1, 1),
                "fps_bs16": round(X.shape[0] / (lat16 * X.shape[0] / 1000.0), 1),
            })
            print(f"[tp] {model_name} retention={r:.0%} "
                  f"tokens={sorted(retained)} acc={m['accuracy']:.4f} "
                  f"macroF1={m['f1_macro']:.4f} bs1={lat1:.3f}ms/img "
                  f"bs16={lat16:.3f}ms/img")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "token_pruning_results.csv"), "w",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # plot: accuracy & latency vs retention (one line per model)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    markers = ["o-", "s--", "^-.", "d:"]
    for k, model_name in enumerate(args.model):
        sub = [r for r in rows if r["model"] == model_name]
        ret = [r["retention"] * 100 for r in sub]
        mk = markers[k % len(markers)]
        axes[0].plot(ret, [r["test_accuracy"] for r in sub], mk,
                     label=f"{model_name} acc")
        axes[0].plot(ret, [r["f1_macro"] for r in sub], mk, alpha=0.5,
                     label=f"{model_name} F1")
        axes[1].plot(ret, [r["latency_bs1_ms_per_image"] for r in sub], mk,
                     label=f"{model_name} bs1")
        axes[1].plot(ret, [r["latency_bs16_ms_per_image"] for r in sub], mk,
                     alpha=0.5, label=f"{model_name} bs16")
    axes[0].set_xlabel("Token retention (%)"); axes[0].set_ylabel("Score")
    axes[0].set_title("Token pruning — recognition")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("Token retention (%)"); axes[1].set_ylabel("Latency (ms/image)")
    axes[1].set_title("Token pruning — GPU latency (RTX 5090)")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.join(PLOTS_DIR, "token_retention_comparison"),
                exist_ok=True)
    fig.savefig(os.path.join(PLOTS_DIR, "token_retention_comparison",
                             "token_pruning_all.png"), dpi=150)
    plt.close(fig)
    print("Saved results/token_pruning_results.csv + plot.")


if __name__ == "__main__":
    main()
