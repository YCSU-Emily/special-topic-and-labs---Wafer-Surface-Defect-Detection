#!/usr/bin/env python
"""proposed_model_diagram.py — PART 7 deliverable #11: architecture diagram
of the proposed model (ms_rot_se_focal) with tensor shapes."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PLOTS_DIR

STEPS = [
    # (label, shape, color)
    ("Input wafer map\nResize+ToTensor\n(rotation aug: TRAIN only)",
     "3 × 224 × 224", "#e8f4fd"),
    ("Backbone conv1 + ReLU + MaxPool", "32 × 112 × 112", "#dcefdc"),
    ("Backbone conv2 + ReLU + MaxPool", "64 × 56 × 56", "#dcefdc"),
    ("Backbone conv3 + ReLU + MaxPool", "96 × 28 × 28", "#dcefdc"),
    ("Backbone conv4 + ReLU\n(deep feature f4)", "128 × 28 × 28", "#dcefdc"),
    ("MULTI-SCALE FUSION\nf4 + lat3(f3) 1×1 + lat2(f2) 1×1\n"
     "(each AvgPool→14×14, then sum)", "128 × 14 × 14", "#fff3cd"),
    ("SE channel attention\n(squeeze 128→16→128, sigmoid)",
     "128 × 14 × 14", "#fff3cd"),
    ("Tokenize: flatten 14×14 → 196 tokens\n+ Linear(128→128) projection\n+ learnable pos-embed + CLS token",
     "197 × 128", "#fde2dc"),
    ("Transformer Encoder ×3\n(4 heads, FF=256, pre-norm, GELU)",
     "197 × 128", "#fde2dc"),
    ("CLS token → LayerNorm\n→ Linear(128→9)", "9 logits", "#e2d9f3"),
]

fig, ax = plt.subplots(figsize=(9.5, 13))
ax.set_xlim(0, 10)
ax.set_ylim(0, len(STEPS) * 1.15 + 0.6)
ax.axis("off")
ax.set_title("Proposed Model (E7): ms_rot_se_focal\n"
             "CNN-Transformer with Multi-Scale Fusion + SE Attention\n"
             "+ Rotation Augmentation + Focal Loss (651,193 params)",
             fontsize=13, pad=14)

y = len(STEPS) * 1.15
for i, (label, shape, color) in enumerate(STEPS):
    y -= 1.15
    box = FancyBboxPatch((0.6, y - 0.42), 6.6, 0.92,
                         boxstyle="round,pad=0.06",
                         facecolor=color, edgecolor="#555", linewidth=1.2)
    ax.add_patch(box)
    ax.text(3.9, y + 0.04, label, ha="center", va="center", fontsize=9.5)
    ax.text(7.5, y, f"[{shape}]", ha="left", va="center", fontsize=9,
            color="#333", family="monospace")
    if i < len(STEPS) - 1:
        ax.add_patch(FancyArrowPatch((3.9, y - 0.5), (3.9, y - 0.72),
                     arrowstyle="-|>", mutation_scale=16, color="#555"))

ax.text(0.6, 0.25,
        "Rotation robustness: trained with RandomRotation ±180° (train only) → "
        "≥98.7% at 0/15/30/45/90/135/180/225/270/315°\n"
        "Focal loss (γ=2) + temperature-scaled confidence (T=0.4, ECE 0.0895→0.0114)",
        fontsize=8.5, color="#444")
fig.tight_layout()
out = os.path.join(PLOTS_DIR, "research", "proposed_model_architecture.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=150, bbox_inches="tight")
print("saved", out)
