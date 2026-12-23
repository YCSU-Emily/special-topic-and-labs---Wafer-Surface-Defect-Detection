#!/usr/bin/env python
"""
openset_loco.py — Task 5: unknown-defect detection / open-set recognition
via leave-one-class-out (LOCO) on the LOCAL dataset.

Rationale (see phase2/reports/cross_dataset_feasibility_zh_TW.md): the
local data is a single-source optical wafer-image set; WM-811K is a
DIFFERENT MODALITY (die-level binary maps), so true cross-fab transfer
cannot be run honestly here. What CAN be run rigorously with local data
is open-set recognition: hold out one defect class entirely, train the
E7 recipe on the remaining 8, and measure how well the model flags the
held-out class as UNKNOWN at test time.

Protocol per fold (9 folds):
  * train/valid exclude the held-out class (8-class problem)
  * E7 recipe: HybridMS(use_se=True), FocalLoss(gamma=2), rotation aug,
    Adam 1e-3, bs 16, 20 epochs, best-by-VALIDATION (8-class valid)
  * test: all 9 classes; held-out class images = UNKNOWN (label 1),
    the other 8 = KNOWN (label 0)
  * scores: max-prob (MSP), energy, predictive entropy
  * metrics: AUROC (Mann-Whitney), FPR@95TPR per score
Outputs: phase2/results/openset_loco.json, openset_loco.csv
"""
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

import p2_paths  # noqa: F401
import common
import research_eval as RE
from research_models import FocalLoss, HybridMS

DEVICE = common.get_device()
DATA = common.DEFAULT_DATA_ROOT
CLASSES = common.EXPECTED_CLASSES


class SubsetFolder(Dataset):
    """ImageFolder restricted to a subset of classes, labels remapped."""

    def __init__(self, root, keep_classes, transform):
        from PIL import Image
        full = datasets.ImageFolder(root, transform=transform)
        keep = set(keep_classes)
        self.classes = [c for c in full.classes if c in keep]
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.samples = [(p, self.class_to_idx[full.classes[lb]])
                        for p, lb in full.samples
                        if full.classes[lb] in keep]
        self.transform = transform
        self._pil = Image.open

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, target = self.samples[idx]
        with self._pil(path) as fd:
            img = fd.convert("RGB")
        return self.transform(img), target


def energy_score(logits, T=1.0):
    return -T * torch.logsumexp(logits / T, dim=1)


def entropy_score(probs):
    eps = 1e-12
    return -(probs * torch.log(probs + eps)).sum(1)


def train_fold(held_out, epochs=20, seed=42):
    """Train the E7 recipe on 8 classes; returns the best-val checkpoint
    state (in memory) — never touches Phase-1 files."""
    common.set_seed(seed)
    keep = [c for c in CLASSES if c != held_out]
    train_ds = SubsetFolder(os.path.join(DATA, "train"), keep,
                           common.get_transforms(True))
    valid_ds = SubsetFolder(os.path.join(DATA, "valid"), keep,
                           common.get_transforms(False))
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True,
                              num_workers=4)
    valid_loader = DataLoader(valid_ds, batch_size=16, shuffle=False,
                              num_workers=4)
    model = HybridMS(num_classes=len(keep), use_se=True).to(DEVICE)
    criterion = FocalLoss(gamma=2.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best = {"val_accuracy": -1.0, "epoch": -1, "state": None}
    for epoch in range(epochs):
        model.train()
        for x, yb in train_loader:
            x, yb = x.to(DEVICE), yb.to(DEVICE)
            loss = criterion(model(x), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, yb in valid_loader:
                pred = model(x.to(DEVICE)).argmax(1).cpu()
                correct += (pred == yb).sum().item()
                total += yb.numel()
        vacc = correct / total
        if vacc > best["val_accuracy"]:
            best = {"val_accuracy": vacc, "epoch": epoch + 1,
                    "state": {k: v.cpu().clone()
                              for k, v in model.state_dict().items()}}
        print(f"  [{held_out}] epoch {epoch+1:2d}/20 val_acc={vacc:.4f}",
              flush=True)
    return model, best, keep


@torch.no_grad()
def score_test(model, keep):
    """Score ALL 9 test classes; held-out class = unknown."""
    ds = datasets.ImageFolder(os.path.join(DATA, "test"),
                              transform=common.get_transforms(False))
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4)
    xs, ys = [], []
    for x, yb in loader:
        xs.append(x.to(DEVICE))
        ys.append(yb.numpy())
    X = torch.cat(xs)
    y = np.concatenate(ys)
    model.eval()
    outs = []
    for i in range(0, X.shape[0], 64):
        outs.append(model(X[i:i + 64]))
    logits = torch.cat(outs)
    probs = F.softmax(logits, 1)
    msp = probs.max(1).values
    ent = entropy_score(probs)
    en = energy_score(logits)
    held_idx = CLASSES.index(HOLDER)
    pred8 = logits.argmax(1).cpu().numpy()
    known_mask = (y != held_idx)
    keep = [c for c in CLASSES if c != HOLDER]
    true8 = np.array([keep.index(CLASSES[i]) if i != held_idx else -1
                      for i in y])
    known_acc = float((pred8[known_mask] == true8[known_mask]).mean())
    return (y, msp.cpu().numpy(), ent.cpu().numpy(), en.cpu().numpy(),
            held_idx, known_acc)


HOLDER = None  # set per fold (module-level for score_test simplicity)


def main():
    global HOLDER
    folds = []
    for held in CLASSES:
        print(f"\n===== LOCO fold: hold out {held} =====", flush=True)
        HOLDER = held
        t0 = time.time()
        model, best, keep = train_fold(held)
        # load best state back
        model.load_state_dict(best["state"])
        y, msp, ent, en, held_idx, known_acc = score_test(model, keep)
        # persist raw scores per fold for auditability (recompute any metric
        # without retraining)
        np.savez(os.path.join(p2_paths.P2_RESULTS, f"openset_scores_{held}.npz"),
                 y=y, msp=msp, ent=ent, en=en, held_idx=held_idx)
        unknown = (y == held_idx).astype(int)
        from sklearn.metrics import average_precision_score
        # AUPR with UNKNOWN as the positive class (high score => unknown)
        aupr_msp = float(average_precision_score(unknown, -msp))
        aupr_ent = float(average_precision_score(unknown, ent))
        aupr_en = float(average_precision_score(unknown, en))
        a_msp = RE._auroc(-msp, unknown)   # low msp => unknown => invert
        a_ent = RE._auroc(ent, unknown)    # high entropy => unknown
        a_en = RE._auroc(en, unknown)      # high energy (-logsumexp) => unknown (Liu et al. 2020 convention; consistent with aupr_en above)
        # Standard FPR@95TPR: fraction of KNOWN (label 0) flagged when 95%
        # of UNKNOWN (label 1) is captured. Anomaly scores oriented so that
        # HIGH = more unknown-like. Lower is better; 0 = perfect separation.
        def fpr95(anom, labels):
            order = np.argsort(-anom)                 # descending anomaly
            labs = labels[order]
            tps = np.cumsum(labs == 1)                # cumulative unknowns captured
            target = int(np.ceil(0.95 * (labs == 1).sum()))
            idx = min(int(np.searchsorted(tps, target)), len(labs) - 1)
            flagged_known = int(np.cumsum(labs == 0)[idx])
            return float(flagged_known / max(1, int((labs == 0).sum())))
        fold = {"held_out": held, "n_known_test": int((unknown == 0).sum()),
                "n_unknown_test": int(unknown.sum()),
                "best_val_acc_8class": round(best["val_accuracy"], 4),
                "best_epoch": best["epoch"],
                "auroc_maxprob": round(float(a_msp), 4),
                "auroc_entropy": round(float(a_ent), 4),
                "auroc_energy": round(float(a_en), 4),
                "aupr_maxprob": round(aupr_msp, 4),
                "aupr_entropy": round(aupr_ent, 4),
                "aupr_energy": round(aupr_en, 4),
                "known_class_accuracy": round(known_acc, 4),
                "fpr95_maxprob": round(fpr95(-msp, unknown), 4),
                "fpr95_entropy": round(fpr95(ent, unknown), 4),
                "fpr95_energy": round(fpr95(en, unknown), 4),
                "minutes": round((time.time() - t0) / 60, 1)}
        folds.append(fold)
        print(f"[fold] {held}: AUROC msp={a_msp:.3f} ent={a_ent:.3f} "
              f"en={a_en:.3f} ({fold['minutes']} min)", flush=True)
        del model

    out = {"protocol": "LOCO, E7 recipe on 8 classes; held-out class = "
                        "unknown at test; scores MSP/entropy/energy",
           "n_folds": len(folds), "folds": folds,
           "mean_auroc": {k: round(float(np.mean([f[k] for f in folds])), 4)
                          for k in ("auroc_maxprob", "auroc_entropy",
                                     "auroc_energy")},
           "mean_aupr": {k: round(float(np.mean([f[k] for f in folds])), 4)
                         for k in ("aupr_maxprob", "aupr_entropy",
                                    "aupr_energy")},
           "mean_known_class_accuracy": round(
               float(np.mean([f["known_class_accuracy"] for f in folds])), 4),
           "mean_fpr95": {k: round(float(np.mean([f[k] for f in folds])), 4)
                          for k in ("fpr95_maxprob", "fpr95_entropy",
                                    "fpr95_energy")}}
    with open(os.path.join(p2_paths.P2_RESULTS, "openset_loco.json"),
              "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(p2_paths.P2_RESULTS, "openset_loco.csv"),
              "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(folds[0].keys()))
        w.writeheader()
        w.writerows(folds)
    print("\nLOCO done:", json.dumps(out["mean_auroc"]),
          json.dumps(out["mean_fpr95"]), flush=True)


if __name__ == "__main__":
    main()