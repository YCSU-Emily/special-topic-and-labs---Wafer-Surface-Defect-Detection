#!/usr/bin/env python
"""
make_submission_files.py — Task 5: produce the exact deliverable filenames
requested in the submission spec, from already-computed results (no new
experiments, no retraining).

Creates:
  models/{baseline,channel_reduction,transformer,best_model}/  (symlinks)
  results/experiment_summary.csv      <- metrics.csv (consolidated)
  results/per_class_metrics.csv        <- per_class_detail.csv
  results/latency_comparison.csv       <- latency.csv
  results/token_pruning_comparison.csv <- token_pruning_results.csv
  plots/confusion_matrix.png           (grid: baseline / opt_a / hybrid_rot)
  plots/accuracy_comparison.png
  plots/f1_comparison.png
  plots/latency_comparison.png
  plots/parameter_comparison.png
  plots/token_pruning_comparison.png
"""
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import EXPECTED_CLASSES, MODELS_DIR, PLOTS_DIR, RESULTS_DIR

PROJECT = os.path.dirname(RESULTS_DIR)


def link(src, dst_dir, new_name=None):
    os.makedirs(dst_dir, exist_ok=True)
    target = os.path.join(dst_dir, new_name or os.path.basename(src))
    if os.path.islink(target) or os.path.exists(target):
        os.remove(target)
    os.symlink(src, target)


def main():
    # ---------------- models/ subfolders ----------------
    link(os.path.join(MODELS_DIR, "baseline_best.pth"),
         os.path.join(MODELS_DIR, "baseline"))
    link(os.path.join(MODELS_DIR, "wafer_cnn_original_reference.pth"),
         os.path.join(MODELS_DIR, "baseline"))
    for n in ("opt_a_best.pth", "opt_b_best.pth", "opt_c_best.pth"):
        link(os.path.join(MODELS_DIR, n),
             os.path.join(MODELS_DIR, "channel_reduction"))
    for n in ("hybrid_best.pth", "hybrid_rot_best.pth",
              "token_pruning_75.pth", "token_pruning_50.pth",
              "token_pruning_25.pth", "hybrid_rot_tp50.pth"):
        link(os.path.join(MODELS_DIR, n),
             os.path.join(MODELS_DIR, "transformer"))
    # best model = hybrid_rot (highest robust accuracy); lightweight = opt_a
    link(os.path.join(MODELS_DIR, "hybrid_rot_best.pth"),
         os.path.join(MODELS_DIR, "best_model"), "best_model.pth")
    link(os.path.join(MODELS_DIR, "hybrid_rot_tp50.pth"),
         os.path.join(MODELS_DIR, "best_model"), "best_model_tp50.pth")
    link(os.path.join(MODELS_DIR, "opt_a_best.pth"),
         os.path.join(MODELS_DIR, "best_model"), "lightweight_opt_a.pth")

    # ---------------- results CSVs (exact requested names) ----------------
    import shutil
    shutil.copyfile(os.path.join(RESULTS_DIR, "metrics.csv"),
                    os.path.join(RESULTS_DIR, "experiment_summary.csv"))
    shutil.copyfile(os.path.join(RESULTS_DIR, "per_class_detail.csv"),
                    os.path.join(RESULTS_DIR, "per_class_metrics.csv"))
    shutil.copyfile(os.path.join(RESULTS_DIR, "latency.csv"),
                    os.path.join(RESULTS_DIR, "latency_comparison.csv"))
    shutil.copyfile(os.path.join(RESULTS_DIR, "token_pruning_results.csv"),
                    os.path.join(RESULTS_DIR, "token_pruning_comparison.csv"))

    # ---------------- plots ----------------
    rows = list(csv.DictReader(open(os.path.join(RESULTS_DIR, "metrics.csv"))))
    rows = [r for r in rows if r["model"] != "original_reference"
            and "_tp" not in r["model"]]
    names = [r["model"] for r in rows]

    # accuracy comparison
    fig, ax = plt.subplots(figsize=(9, 4.5))
    vals = [float(r["test_accuracy"]) for r in rows]
    colors = ["#d62728" if n == "baseline" else "#1f77b4" for n in names]
    ax.bar(names, vals, color=colors)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.002, f"{v:.4f}", ha="center", fontsize=8)
    ax.set_ylim(0.88, 1.0)
    ax.set_ylabel("Test accuracy")
    ax.set_title("Accuracy comparison (test set, 702 images)")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "accuracy_comparison.png"), dpi=150)
    plt.close(fig)

    # F1 comparison (macro + weighted)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    w = 0.38
    x = np.arange(len(names))
    macro = [float(r["test_f1_macro"]) for r in rows]
    weighted = [float(r["test_f1_weighted"]) for r in rows]
    ax.bar(x - w / 2, macro, w, label="Macro F1")
    ax.bar(x + w / 2, weighted, w, label="Weighted F1")
    for i, v in enumerate(macro):
        ax.text(i - w / 2, v + 0.002, f"{v:.3f}", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylim(0.88, 1.0)
    ax.set_ylabel("F1")
    ax.set_title("F1 comparison (test set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "f1_comparison.png"), dpi=150)
    plt.close(fig)

    # parameter comparison (log scale)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    params = [int(r["params"]) for r in rows]
    ax.bar(names, params, color="#2ca02c")
    for i, v in enumerate(params):
        ax.text(i, v * 1.1, f"{v:,}", ha="center", fontsize=8)
    ax.set_yscale("log")
    ax.set_ylabel("Parameters (log scale)")
    ax.set_title("Parameter count comparison")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "parameter_comparison.png"), dpi=150)
    plt.close(fig)

    # latency comparison (bs1 + bs16 grouped)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    l1 = [float(r["latency_bs1_ms_per_image"]) for r in rows]
    l16 = [float(r["latency_bs16_ms_per_image"]) for r in rows]
    x = np.arange(len(names))
    ax.bar(x - w / 2, l1, w, label="bs=1 ms/img")
    ax.bar(x + w / 2, l16, w, label="bs=16 ms/img")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("Latency ms/image (log)")
    ax.set_title("Inference latency (RTX 5090, model-only)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "latency_comparison.png"), dpi=150)
    plt.close(fig)

    # token pruning comparison (from token_pruning_results.csv, hybrid model)
    tp = list(csv.DictReader(open(os.path.join(RESULTS_DIR,
                                                "token_pruning_results.csv"))))
    tp = [t for t in tp if t["model"] == "hybrid"]
    ret = [float(t["retention"]) * 100 for t in tp]
    acc = [float(t["test_accuracy"]) for t in tp]
    f1 = [float(t["f1_macro"]) for t in tp]
    lat = [float(t["latency_bs1_ms_per_image"]) for t in tp]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(ret, acc, "o-", label="Accuracy")
    axes[0].plot(ret, f1, "s--", label="Macro F1")
    axes[0].set_xlabel("Token retention (%)")
    axes[0].set_title("Token pruning — recognition (hybrid)")
    axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(ret, lat, "o-", color="#d62728")
    axes[1].set_xlabel("Token retention (%)")
    axes[1].set_ylabel("bs=1 latency ms/img")
    axes[1].set_title("Token pruning — latency (no speedup at this scale)")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "token_pruning_comparison.png"),
                dpi=150)
    plt.close(fig)

    # confusion matrix grid (baseline / opt_a / hybrid_rot)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, name in zip(axes, ("baseline", "opt_a", "hybrid_rot")):
        m = json.load(open(os.path.join(RESULTS_DIR,
                                        f"metrics_{name}_test.json")))
        cm = np.array(m["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(9)); ax.set_yticks(range(9))
        ax.set_xticklabels(EXPECTED_CLASSES, rotation=45, ha="right",
                           fontsize=7)
        ax.set_yticklabels(EXPECTED_CLASSES, fontsize=7)
        thr = cm.max() / 2
        for i in range(9):
            for j in range(9):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > thr else "black",
                        fontsize=6)
        ax.set_title(f"{name} (acc={m['accuracy']:.4f})", fontsize=10)
    fig.suptitle("Confusion matrices — test set (702 images)", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "confusion_matrix.png"), dpi=140,
                bbox_inches="tight")
    plt.close(fig)

    print("Deliverable files created:")
    for d in ("baseline", "channel_reduction", "transformer", "best_model"):
        print("  models/" + d, os.listdir(os.path.join(MODELS_DIR, d)))
    for f in ("experiment_summary.csv", "per_class_metrics.csv",
              "latency_comparison.csv", "token_pruning_comparison.csv"):
        print("  results/" + f)
    for f in ("accuracy_comparison.png", "f1_comparison.png",
              "parameter_comparison.png", "latency_comparison.png",
              "token_pruning_comparison.png", "confusion_matrix.png"):
        print("  plots/" + f)


if __name__ == "__main__":
    main()
