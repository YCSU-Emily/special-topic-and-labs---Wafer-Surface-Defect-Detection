#!/usr/bin/env python
"""
make_plots_c.py — Phase 3-C formal plots. Reads existing result files
only (no re-measurement). Outputs to phase3/plots/.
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

# ---- Plot 1: latency breakdown (stacked %, instrumented run) ----
d = json.load(open(os.path.join(RES, "latency_breakdown.json")))
rows = {r["model"]: r for r in d["rows"]}
models = ["ms_rot_se_focal", "ms_nose_rot_caug", "hybrid"]
# stage keys differ per architecture; map to common buckets
buckets = ["backbone conv", "laterals+pool", "SE", "encoder (3L)", "other"]


def bucketize(r):
    if "stage_b1" in r:
        bb = r["stage_b1"] + r["stage_b2"] + r["stage_b3"] + r["stage_b4"]
        lp = r["stage_lat2"] + r["stage_lat3"] + r["stage_pool"]
        se = r["stage_se"]
    else:
        bb = r["stage_cnn"]
        lp, se = 0.0, 0.0
    enc = r["stage_encoder(3L)"]
    oth = r["stage_other(unhooked+overhead)"]
    return [bb, lp, se, enc, oth]


fig, ax = plt.subplots(figsize=(9, 4.2))
colors = ["#4c72b0", "#8ab8e0", "#dd8452", "#c44e52", "#bbbbbb"]
bottoms = np.zeros(len(models))
for j, b in enumerate(buckets):
    vals = np.array([bucketize(rows[m])[j] for m in models])
    tots = np.array([rows[m]["stage_total"] for m in models])
    pct = vals / tots * 100
    ax.bar(models, pct, bottom=bottoms, label=b, color=colors[j],
           width=0.55)
    for i, (p, bt) in enumerate(zip(pct, bottoms)):
        if p > 3:
            ax.text(i, bt + p / 2, f"{p:.0f}%", ha="center", va="center",
                    fontsize=8, color="white" if j in (0, 3) else "black")
    bottoms += pct
ax.set_ylabel("% of instrumented bs1 wall-clock")
ax.set_title("Phase 3-C1: where bs1 time goes — the transformer encoder "
             "is 43–59% (NOT the CNN backbone); explains why DTP token "
             "pruning could not speed anything up")
ax.legend(fontsize=8, ncol=2)
ax.set_xticklabels(["E7\n(ms_rot_se_focal)", "ms_nose_rot_caug\n(selected)",
                    "hybrid\n(E1)"], fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "p3c_latency_breakdown.png"), dpi=150)
plt.close(fig)

# ---- Plot 2: speedup by variant ----
with open(os.path.join(RES, "inference_opt_results.csv")) as f:
    opt = list(csv.DictReader(f))
variants = ["eager", "compile_default", "compile_overhead", "fp16_eager",
            "fp16_compile"]
fig, ax = plt.subplots(figsize=(9, 4.2))
w = 0.38
xs = np.arange(len(variants))
for k, (m, col, off) in enumerate([("ms_nose_rot_caug", "#55a868", -w / 2),
                                   ("ms_rot_se_focal", "#c44e52", w / 2)]):
    vals = []
    for v in variants:
        r = next((r for r in opt if r["model"] == m and r["variant"] == v),
                  None)
        vals.append(float(r["speedup_vs_eager"]) if r and
                    r.get("speedup_vs_eager") else 1.0)
    ax.bar(xs + off, vals, w, label=m, color=col)
    for i, v in enumerate(vals):
        ax.text(i + off, v + 0.03, f"{v:.2f}", ha="center", fontsize=8)
ax.axhline(1.0, color="k", lw=0.8, ls=":")
ax.set_xticks(xs)
ax.set_xticklabels(variants, fontsize=8)
ax.set_ylabel("bs1 speedup vs eager (median latency)")
ax.set_ylim(0, 2.4)
ax.set_title("Phase 3-C2: torch.compile(reduce-overhead) ≈ 2× real "
             "bs1 speedup with IDENTICAL accuracy; FP16 alone ≈ no effect")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "p3c_speedup_variants.png"), dpi=150)
plt.close(fig)

# ---- Plot 3: early-exit tradeoff (accuracy vs latency) ----
ee = json.load(open(os.path.join(RES, "early_exit_results.json")))
fig, ax = plt.subplots(figsize=(7, 4.6))
pts = [("full model\n(eager)", ee["bs1_full_model_ms_median"], 0.9858,
        "#4c72b0", "o", 90),
       ("early-exit linear", ee["heads"]["linear"]["bs1_latency_ms_median"],
        ee["heads"]["linear"]["test_acc"], "#dd8452", "s", 90),
       ("early-exit mlp", ee["heads"]["mlp"]["bs1_latency_ms_median"],
        ee["heads"]["mlp"]["test_acc"], "#55a868", "^", 90)]
for name, lat, acc, col, mk, ms in pts:
    ax.scatter(lat, acc, c=col, s=ms, marker=mk, zorder=3, label=name)
    ax.annotate(f"{name}\n{lat:.3f}ms, acc {acc:.4f}",
                (lat, acc), textcoords="offset points",
                xytext=(10, 6), fontsize=8)
ax.set_xlabel("bs1 latency (ms, median)")
ax.set_ylabel("test accuracy")
ax.set_xlim(0.15, 0.75)
ax.set_ylim(0.78, 1.0)
ax.set_title("Phase 3-C3: early-exit trade-off — real 2.8–3.1× speedup "
             "but −10pp accuracy (transformer carries the discriminative\n"
             "signal); viable only as a tolerant pre-filter tier")
ax.legend(fontsize=8, loc="lower left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "p3c_early_exit_tradeoff.png"), dpi=150)
plt.close(fig)

print("saved 3 C-cycle plots to", OUT)
for f in sorted(os.listdir(OUT)):
    if f.startswith("p3c"):
        print(" ", f, os.path.getsize(os.path.join(OUT, f)), "bytes")