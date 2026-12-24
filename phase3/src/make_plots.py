#!/usr/bin/env python
"""
make_plots.py — Phase 3 formal experiment plots (A: contrast, B: open-set).
Reads existing result CSV/JSON only (no re-evaluation). Outputs PNGs to
phase3/plots/. English labels (font-safe); interpretation lives in the
zh_TW reports.
"""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import p3_paths

RES = p3_paths.P3_RESULTS
OUT = p3_paths.P3_PLOTS
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.axisbelow": True})


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


# ---------- Plot 1: contrast conditions, all models (test acc) ----------
diag = read_csv(os.path.join(RES, "contrast_diagnosis.csv"))
aug = [r for r in read_csv(os.path.join(RES, "contrast_aug_results.csv"))
       if r["split"] == "test"]

order = ["baseline", "hybrid", "hybrid_focal", "ms_se", "ms_nose",
         "ms_rot_se", "ms_rot_se_focal",
         "ms_nose_rot_caug", "ms_rot_se_caug", "e7_caug"]
labels = {"ms_rot_se_focal": "E7\n(ms_rot_se_focal)",
          "ms_nose_rot_caug": "ms_nose\n_rot_caug\n(SELECTED)",
          "ms_rot_se_caug": "ms_rot_se\n_caug", "e7_caug": "e7_caug"}
conds = ["clean", "x0.7", "x0.5"]
colors = ["#4c72b0", "#dd8452", "#55a868"]

data = {}
for r in diag:
    data[(r["model"], r["condition"])] = float(r["accuracy"])
for r in aug:
    data[(r["model"], r["condition"])] = float(r["accuracy"])

fig, ax = plt.subplots(figsize=(11, 4.2))
w = 0.26
xs = np.arange(len(order))
for j, (c, col) in enumerate(zip(conds, colors)):
    vals = [data.get((m, c), np.nan) for m in order]
    ax.bar(xs + (j - 1) * w, vals, w, label=c, color=col)
ax.set_xticks(xs)
ax.set_xticklabels([labels.get(m, m) for m in order], fontsize=7.5)
ax.set_ylabel("Test accuracy")
ax.set_ylim(0, 1.02)
ax.set_title("Phase 3-A: contrast robustness — test accuracy by model "
             "× contrast condition (first 7: diagnosis controls; "
             "last 3: contrast-aug models)")
ax.legend(ncol=3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "p3a_contrast_condition_bars.png"), dpi=150)
plt.close(fig)

# ---------- Plot 2: seed distributions (clean & x0.7) ----------
sc = read_csv(os.path.join(RES, "seed_stats_contrast_aug.csv"))
se = read_csv(os.path.join(RES, "seed_stats_e7caug.csv"))


def seed_series(rows, model, acc_col):
    d = {int(r["seed"]): float(r[acc_col]) for r in rows
         if r["model"] == model}
    return sorted(d.items())


series = [
    ("E7 (control)", seed_series(sc, "ms_rot_se_focal", "clean_acc"),
     seed_series(sc, "ms_rot_se_focal", "x0.7_acc"), "#c44e52"),
    ("ms_nose_rot_caug", seed_series(sc, "ms_nose_rot_caug", "clean_acc"),
     seed_series(sc, "ms_nose_rot_caug", "x0.7_acc"), "#55a868"),
    ("e7_caug", seed_series(se, "e7_caug", "clean_acc"),
     seed_series(se, "e7_caug", "contrast_x0.7_acc"), "#4c72b0"),
]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
for ax, (title, idx) in zip(axes, [("clean", 1), ("contrast ×0.7", 2)]):
    for name, clean_s, x07_s, col in series:
        s = clean_s if idx == 1 else x07_s
        seeds = [k for k, _ in s]
        vals = [v for _, v in s]
        ax.plot(seeds, vals, "o-", color=col, label=name, ms=5)
        ax.axhline(np.mean(vals), color=col, ls="--", lw=0.8, alpha=0.6)
    ax.set_title(title)
    ax.set_xlabel("seed")
    ax.set_xticks([42, 43, 44, 45, 46])
axes[0].set_ylabel("Test accuracy")
axes[0].set_ylim(0.75, 1.0)
axes[0].legend(fontsize=8)
fig.suptitle("Phase 3-A: 5-seed test accuracy — E7 contrast failure is "
             "seed-dependent (×0.7 std 0.077); caug models are stable "
             "(std ≤0.0024)", y=1.03, fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "p3a_seed_distribution.png"), dpi=150,
            bbox_inches="tight")
plt.close(fig)

# ---------- LOCO v3 plots ----------
v3 = read_csv(os.path.join(RES, "openset_loco_v3.csv"))
folds = [r["held_out"] for r in v3]
fx = np.arange(len(folds))

score_cols = [("maxprob", "#8c8c8c"), ("entropy", "#9edae5"),
              ("energy", "#dd8452"), ("maha", "#c44e52"),
              ("knn", "#55a868")]

# Plot 3: per-fold AUROC
fig, ax = plt.subplots(figsize=(11, 4.2))
w = 0.16
for j, (s, col) in enumerate(score_cols):
    vals = [float(r[f"auroc_{s}"]) for r in v3]
    ax.bar(fx + (j - 2) * w, vals, w, label=s, color=col)
ax.axhline(0.5, color="k", lw=0.8, ls=":")
ax.text(len(folds) - 0.5, 0.51, "chance=0.5", fontsize=7.5, ha="right")
ax.set_xticks(fx)
ax.set_xticklabels(folds, rotation=30, ha="right", fontsize=8)
ax.set_ylabel("AUROC (unknown detection)")
ax.set_title("Phase 3-B: LOCO v3 per-fold AUROC — Mahalanobis fixes the "
             "v2 failure folds (Center 0.05→0.91, Donut 0.27→0.97, "
             "Near-Full 0.56→0.95)")
ax.legend(ncol=5, fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "p3b_openset_auroc_perfold.png"), dpi=150)
plt.close(fig)

# Plot 4: TPR@FPR5 per fold
fig, ax = plt.subplots(figsize=(10, 4.0))
tpr_scores = [("maxprob", "#8c8c8c"), ("energy", "#dd8452"),
              ("maha", "#c44e52"), ("knn", "#55a868")]
w = 0.19
for j, (s, col) in enumerate(tpr_scores):
    vals = [float(r[f"tpr_at_fpr5_{s}"]) for r in v3]
    ax.bar(fx + (j - 1.5) * w, vals, w, label=s, color=col)
ax.set_xticks(fx)
ax.set_xticklabels(folds, rotation=30, ha="right", fontsize=8)
ax.set_ylabel("TPR @ FPR=5% (valid-calibrated threshold)")
ax.set_ylim(0, 1.05)
ax.set_title("Phase 3-B: detection rate at 5% known-FPR — maha mean 0.595 "
             "vs energy 0.256; Edge-Ring/Normal remain hard (honest "
             "weaknesses)")
ax.legend(ncol=4, fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "p3b_openset_tpr_at_fpr5.png"), dpi=150)
plt.close(fig)

# Plot 5: maha distance separation known vs unknown
d = json.load(open(os.path.join(RES, "openset_loco_v3.json")))
km = [f["dist_maha_known_mean"] for f in d["folds"]]
um = [f["dist_maha_unknown_mean"] for f in d["folds"]]
fig, ax = plt.subplots(figsize=(10, 4.0))
w = 0.38
ax.bar(fx - w / 2, km, w, label="known (test)", color="#4c72b0")
ax.bar(fx + w / 2, um, w, label="unknown (held-out)", color="#c44e52")
for i in range(len(folds)):
    ratio = um[i] / km[i] if km[i] else float("inf")
    ax.text(fx[i], max(km[i], um[i]) * 1.02, f"×{ratio:.1f}",
            ha="center", fontsize=7.5)
ax.set_xticks(fx)
ax.set_xticklabels(folds, rotation=30, ha="right", fontsize=8)
ax.set_ylabel("Mean Mahalanobis distance")
ax.set_title("Phase 3-B: Mahalanobis feature-distance separation — "
             "unknown sits 3–7× further from the known bank on the v2 "
             "failure folds")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "p3b_maha_distance_separation.png"), dpi=150)
plt.close(fig)

print("saved 5 plots to", OUT)
for f in sorted(os.listdir(OUT)):
    if f.startswith("p3"):
        print(" ", f, os.path.getsize(os.path.join(OUT, f)), "bytes")