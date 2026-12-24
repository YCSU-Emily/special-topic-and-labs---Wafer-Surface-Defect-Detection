#!/usr/bin/env python
"""
make_plots_d.py — Phase 3-D formal plots (proxy domain shift suite).
Reads phase3/results/proxy_shift_suite.{csv,json} only. Outputs to
phase3/plots/. English labels; interpretation in zh_TW reports.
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
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                    "axes.axisbelow": True})

SHIFTS = ["clean", "blur_s0.5", "blur_s1.0", "blur_s2.0", "contrast_x0.7",
          "contrast_x0.5", "brightness_-0.15", "brightness_+0.15",
          "noise_s0.05", "noise_s0.1", "noise_s0.2"]

with open(os.path.join(RES, "proxy_shift_suite.csv")) as f:
    rows = list(csv.DictReader(f))
summ = json.load(open(os.path.join(RES, "proxy_shift_suite.json")))

acc = {(r["model"], r["shift"]): float(r["accuracy"]) for r in rows}
src = {r["model"]: r["source"] for r in rows}
models_p3 = [m for m in src if src[m] == "phase3_rerun"]
models_p2 = [m for m in src if src[m] == "phase2_cited"]
order = models_p3 + models_p2

# ---- Plot 1: accuracy across shifts per model ----
fig, ax = plt.subplots(figsize=(12, 4.6))
colors = {"ms_nose_rot_caug": "#55a868", "e7_caug": "#4c72b0",
          "ms_nose_rot_caug_styleaug": "#c44e52",
          "ms_rot_se_focal": "#8172b2", "hybrid": "#dd8452",
          "baseline": "#8c8c8c"}
xs = np.arange(len(SHIFTS))
for k, m in enumerate(order):
    vals = [acc.get((m, s), np.nan) for s in SHIFTS]
    if all(np.isnan(v) for v in vals):
        continue
    ls = "-" if src[m] == "phase3_rerun" else "--"
    alpha = 1.0 if src[m] == "phase3_rerun" else 0.55
    ax.plot(xs, vals, "o" + ls, color=colors.get(m, "#555"),
            label=m + (" (P2 cited)" if src[m] == "phase2_cited" else ""),
            ms=4, alpha=alpha, lw=1.4)
ax.set_xticks(xs)
ax.set_xticklabels(SHIFTS, rotation=35, ha="right", fontsize=7.5)
ax.set_ylabel("test accuracy")
ax.set_ylim(0.15, 1.0)
ax.set_title("Phase 3-D: proxy imaging-condition shift suite — accuracy "
             "(solid = Phase-3 re-run, dashed = Phase-2 cited, identical "
             "deterministic protocol). PROXY shifts, NOT real cross-fab.")
ax.legend(fontsize=7.5, ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "p3d_proxy_shift_lines.png"), dpi=150)
plt.close(fig)

# ---- Plot 2: worst-domain & mean delta summary ----
fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
allm = [m for m in order if m in summ.get("summary", {})]
ax = axes[0]
vals = [summ["summary"][m]["worst_domain_acc"] for m in allm]
cols = [colors.get(m, "#555") for m in allm]
ax.bar(range(len(allm)), vals, color=cols)
ax.set_xticks(range(len(allm)))
ax.set_xticklabels([m.replace("ms_nose_rot_caug", "ms_nose\nrot_caug")
                    .replace("ms_rot_se_focal", "E7") for m in allm],
                   fontsize=7)
ax.set_ylabel("worst-domain accuracy (over 10 shifts)")
ax.set_ylim(0, 1.02)
ax.set_title("worst-domain accuracy")
for i, v in enumerate(vals):
    ax.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=7.5)
ax = axes[1]
vals2 = [summ["summary"][m]["mean_acc_over_shifts"] for m in allm]
ax.bar(range(len(allm)), vals2, color=cols)
ax.set_xticks(range(len(allm)))
ax.set_xticklabels([m.replace("ms_nose_rot_caug", "ms_nose\nrot_caug")
                    .replace("ms_rot_se_focal", "E7") for m in allm],
                   fontsize=7)
ax.set_ylabel("mean accuracy over 10 shifts")
ax.set_ylim(0, 1.02)
ax.set_title("mean shifted accuracy")
for i, v in enumerate(vals2):
    ax.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=7.5)
fig.suptitle("Phase 3-D summary (PROXY shifts; Phase-2 cited rows "
             "protocol-identical)", y=1.02, fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "p3d_worst_domain_summary.png"), dpi=150,
            bbox_inches="tight")
plt.close(fig)

print("saved 2 D-cycle plots to", OUT)
for f in sorted(os.listdir(OUT)):
    if f.startswith("p3d"):
        print(" ", f, os.path.getsize(os.path.join(OUT, f)), "bytes")