#!/usr/bin/env python
"""
evaluate_all.py — Experiment D (+ E): final evaluation of every model.

* Evaluates each trained checkpoint on the INDEPENDENT test/ folder
  (and valid/ for the record). The test set is used ONLY here — never
  during training or model selection.
* Produces: accuracy, precision, recall, macro/weighted F1, per-class
  P/R/F1, confusion matrices, classification reports, per-class
  ground-truth/correct/missed/false-positive counts, defect-wise error
  analysis, dataset class-distribution stats (Experiment E), model
  parameter/size comparison, and training-curve plots.
"""
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (EXPECTED_CLASSES, MODELS_DIR, PLOTS_DIR, RESULTS_DIR,
                    build_datasets, full_metrics, get_device, get_transforms,
                    save_json, set_seed)
from trainer import count_parameters  # re-exported via common
from common import CNN

FOCUS_CLASSES = ["Local", "Edge-Loc", "Donut", "Scratch"]


def load_model(model_name, data_root=None):
    """Load a trained best checkpoint -> (model, cfg)."""
    from common import build_model_from_ckpt
    ckpt_path = os.path.join(MODELS_DIR, f"{model_name}_best.pth")
    device = get_device()
    set_seed(42)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model_from_ckpt(ckpt, device)
    return model, ckpt.get("config", {}), ckpt_path


def load_original_reference():
    """The preserved original checkpoint (trained with the OLD, flawed
    protocol). Evaluated for reference only — it is NOT the fixed baseline."""
    path = os.path.join(MODELS_DIR, "wafer_cnn_original_reference.pth")
    if not os.path.exists(path):
        return None
    device = get_device()
    model = CNN(num_classes=len(EXPECTED_CLASSES))
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()


def plot_confusion_matrix(cm, path, title):
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(EXPECTED_CLASSES)))
    ax.set_yticks(range(len(EXPECTED_CLASSES)))
    ax.set_xticklabels(EXPECTED_CLASSES, rotation=45, ha="right")
    ax.set_yticklabels(EXPECTED_CLASSES)
    thresh = cm.max() / 2 if cm.max() else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    import argparse
    from common import DEFAULT_DATA_ROOT, dataset_stats
    p = argparse.ArgumentParser(description="Evaluate all models on the test set.")
    p.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    p.add_argument("--models", nargs="*",
                   default=["baseline", "opt_a", "opt_b", "opt_c", "rotation",
                            "hybrid", "hybrid_rot", "mixed_cr_rot"])
    args = p.parse_args()

    device = get_device()
    splits = build_datasets(args.data_root)
    tf = get_transforms(False)

    from torchvision import datasets
    from torch.utils.data import DataLoader
    test_loader = DataLoader(datasets.ImageFolder(
        os.path.join(args.data_root, "test"), transform=tf),
        batch_size=64, shuffle=False, num_workers=4)
    valid_loader = DataLoader(datasets.ImageFolder(
        os.path.join(args.data_root, "valid"), transform=tf),
        batch_size=64, shuffle=False, num_workers=4)

    # ---------------- Experiment E: class distribution ----------------
    stats = dataset_stats(args.data_root)
    save_json(stats, os.path.join(RESULTS_DIR, "dataset_stats.json"))
    print("== Dataset class distribution (Experiment E) ==")
    for split, s in stats.items():
        print(f"  {split}: total={s['total']}  per_class={s['per_class']}")
    counts = set(tuple(sorted(stats["train"]["per_class"].values())))
    balanced = len(counts) == 1
    print(f"  balanced across classes: {balanced}")

    model_names = list(args.models)
    ref = load_original_reference()
    if ref is not None:
        model_names_ref = ["original_reference"]
    else:
        model_names_ref = []

    comparison_rows = []
    per_class_recall = {}

    for name in model_names + model_names_ref:
        if name == "original_reference":
            model = ref
            ckpt_path = os.path.join(MODELS_DIR, "wafer_cnn_original_reference.pth")
            n_params = count_parameters(model)
            cfg = {"note": "Original checkpoint preserved from the flawed "
                          "protocol (random split of train/, 10 epochs). "
                          "Reference only — NOT the fixed baseline."}
        else:
            model, cfg, ckpt_path = load_model(name)
            n_params = count_parameters(model)

        y_true, y_pred = [], []
        for loader_out, loader in (("test", test_loader), ("valid", valid_loader)):
            model.eval()
            yt, yp = [], []
            with torch.no_grad():
                for x, y in loader:
                    out = model(x.to(device, non_blocking=True))
                    yt.extend(y.numpy())
                    yp.extend(out.argmax(1).cpu().numpy())
            m = full_metrics(np.array(yt), np.array(yp))
            save_json(m, os.path.join(RESULTS_DIR, f"metrics_{name}_{loader_out}.json"))
            if loader_out == "test":
                test_metrics = m
                cm = np.array(m["confusion_matrix"])
                os.makedirs(os.path.join(PLOTS_DIR, "confusion_matrices"), exist_ok=True)
                plot_confusion_matrix(
                    cm, os.path.join(PLOTS_DIR, "confusion_matrices", f"cm_{name}_test.png"),
                    f"Confusion Matrix — {name} (test set, 702 images)")
                with open(os.path.join(RESULTS_DIR,
                                         f"classification_report_{name}.txt"), "w") as f:
                    from sklearn.metrics import classification_report
                    f.write(classification_report(
                        yt, yp, target_names=EXPECTED_CLASSES, zero_division=0))

        f_size_mb = os.path.getsize(ckpt_path) / (1024 * 1024)
        per_class_recall[name] = {c: test_metrics["per_class"][c]["recall"]
                                  for c in EXPECTED_CLASSES}
        comparison_rows.append({
            "model": name,
            "params": n_params,
            "file_size_MB": round(f_size_mb, 3),
            "test_accuracy": round(test_metrics["accuracy"], 4),
            "test_f1_macro": round(test_metrics["f1_macro"], 4),
            "test_f1_weighted": round(test_metrics["f1_weighted"], 4),
            "test_precision_macro": round(test_metrics["precision_macro"], 4),
            "test_recall_macro": round(test_metrics["recall_macro"], 4),
            "valid_accuracy": round(json.load(
                open(os.path.join(RESULTS_DIR, f"metrics_{name}_valid.json")))["accuracy"], 4),
            "checkpoint": os.path.basename(ckpt_path),
        })
        print(f"[eval] {name}: test_acc={test_metrics['accuracy']:.4f} "
              f"macroF1={test_metrics['f1_macro']:.4f} "
              f"weightedF1={test_metrics['f1_weighted']:.4f} "
              f"params={n_params} size={f_size_mb:.2f}MB")

    # ---------------- comparison CSVs ----------------
    cmp_path = os.path.join(RESULTS_DIR, "model_comparison.csv")
    with open(cmp_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(comparison_rows[0].keys()))
        w.writeheader()
        w.writerows(comparison_rows)

    pcr_path = os.path.join(RESULTS_DIR, "per_class_recall_comparison.csv")
    with open(pcr_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class"] + [n for n in model_names])
        for c in EXPECTED_CLASSES:
            w.writerow([c] + [round(per_class_recall[n][c], 4) for n in model_names])

    # per-class detail table (all counts) for every model
    detail_path = os.path.join(RESULTS_DIR, "per_class_detail.csv")
    with open(detail_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "class", "support", "correct", "missed",
                   "false_positives", "recall", "precision", "f1"])
        for name in model_names:
            m = json.load(open(os.path.join(RESULTS_DIR, f"metrics_{name}_test.json")))
            for c in EXPECTED_CLASSES:
                pc = m["per_class"][c]
                w.writerow([name, c, pc["support"], pc["correct"], pc["missed"],
                            pc["false_positives"], round(pc["recall"], 4),
                            round(pc["precision"], 4), round(pc["f1"], 4)])

    # ---------------- defect-wise error analysis ----------------
    error_analysis = {}
    for name in model_names:
        m = json.load(open(os.path.join(RESULTS_DIR, f"metrics_{name}_test.json")))
        cm = np.array(m["confusion_matrix"])
        pairs = []
        for i in range(len(EXPECTED_CLASSES)):
            for j in range(len(EXPECTED_CLASSES)):
                if i != j and cm[i, j] > 0:
                    pairs.append({"true": EXPECTED_CLASSES[i],
                                  "pred": EXPECTED_CLASSES[j],
                                  "count": int(cm[i, j])})
        pairs.sort(key=lambda d: -d["count"])
        error_analysis[name] = {
            "top_misclassifications": pairs[:10],
            "focus_classes": {c: m["per_class"][c] for c in FOCUS_CLASSES},
            "total_errors": int(cm.sum() - np.trace(cm)),
        }
    save_json(error_analysis, os.path.join(RESULTS_DIR, "error_analysis.json"))

    # ---------------- per-class recall comparison plot ----------------
    x = np.arange(len(EXPECTED_CLASSES))
    width = 0.8 / max(len(model_names), 1)
    fig, ax = plt.subplots(figsize=(11, 5))
    for k, name in enumerate(model_names):
        vals = [per_class_recall[name][c] for c in EXPECTED_CLASSES]
        ax.bar(x + (k - len(model_names) / 2 + 0.5) * width, vals,
               width, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(EXPECTED_CLASSES, rotation=30, ha="right")
    ax.set_ylabel("Recall")
    ax.set_ylim(0, 1.05)
    ax.set_title("Per-class Recall on test set (702 images)")
    ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.join(PLOTS_DIR, "class_recall_comparison"), exist_ok=True)
    fig.savefig(os.path.join(PLOTS_DIR, "class_recall_comparison",
                             "per_class_recall_comparison.png"), dpi=150)
    plt.close(fig)

    # ---------------- training curves ----------------
    histories = {}
    for name in model_names:
        hp = os.path.join(RESULTS_DIR, f"{name}_history.csv")
        if os.path.exists(hp):
            with open(hp) as f:
                histories[name] = list(csv.DictReader(f))
    if histories:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for name, h in histories.items():
            ep = [int(r["epoch"]) for r in h]
            axes[0].plot(ep, [float(r["train_loss"]) for r in h], label=name)
            axes[1].plot(ep, [float(r["val_accuracy"]) for r in h], label=name)
        axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Train loss")
        axes[0].set_title("Training loss"); axes[0].legend(); axes[0].grid(alpha=0.3)
        axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Validation accuracy")
        axes[1].set_title("Validation accuracy (valid/ folder)")
        axes[1].legend(); axes[1].grid(alpha=0.3)
        fig.tight_layout()
        os.makedirs(os.path.join(PLOTS_DIR, "training_curves"), exist_ok=True)
        fig.savefig(os.path.join(PLOTS_DIR, "training_curves",
                                 "training_curves.png"), dpi=150)
        plt.close(fig)

    # ---------------- class distribution chart (PART 9) ----------------
    fig, ax = plt.subplots(figsize=(9, 4))
    width = 0.25
    xs = np.arange(len(EXPECTED_CLASSES))
    for k, split in enumerate(("train", "valid", "test")):
        vals = [stats[split]["per_class"][c] for c in EXPECTED_CLASSES]
        ax.bar(xs + (k - 1) * width, vals, width, label=split)
    ax.set_xticks(xs)
    ax.set_xticklabels(EXPECTED_CLASSES, rotation=30, ha="right")
    ax.set_ylabel("Number of images")
    ax.set_title("Class distribution across splits (Experiment E / PART 9)")
    ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.join(PLOTS_DIR, "class_recall_comparison"), exist_ok=True)
    fig.savefig(os.path.join(PLOTS_DIR, "class_recall_comparison",
                             "class_distribution.png"), dpi=150)
    plt.close(fig)

    print(f"\nSaved: {cmp_path}")
    print(f"Saved: {pcr_path}")
    print(f"Saved: {detail_path}")
    print(f"Saved: {os.path.join(RESULTS_DIR, 'error_analysis.json')}")


if __name__ == "__main__":
    main()
