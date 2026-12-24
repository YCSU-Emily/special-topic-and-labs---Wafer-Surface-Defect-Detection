#!/usr/bin/env python
"""
openset_loco_v3.py — Phase 3-B1: open-set / OOD detection, 9-fold LOCO
EXTENSION of the Phase-2 protocol (which stays untouched and comparable).

What is NEW in v3 (user Priority 2 goals):
  1. Feature-space scores: MAHALANOBIS (Lee et al. 2018, class-conditional
     Gaussian, shared covariance) and kNN distance (k=10) on the
     penultimate cls-token feature (128-d, hook on HybridMS.head),
     plus logit-norm and feature-norm baselines.
  2. Fold models + raw scores SAVED (phase3/models, phase3/results npz)
     — Phase 2 v2 discarded fold models, blocking feature-space analysis.
  3. Calibration analysis: temperature scaling fitted on VALID (known
     only); ECE at T=1 and T*; honest note that T-scaling changes score
     rankings across samples (so AUROC CAN move), unlike within-sample
     monotone transforms.
  4. Threshold analysis: global (95th pct of known VALID anomaly scores)
     and class-wise (per predicted-class valid threshold) -> TPR on
     unknown test at controlled known-FPR. Validation for calibration,
     test evaluated once (rule 6).
  5. Per-score distribution stats (known vs unknown mean/median) per fold
     — answers "分析不同未知類別的 logit/confidence/energy 分布".

PROTOCOL IDENTITY (guaranteed by importing Phase 2's train_fold):
  E7 recipe on 8 classes, FocalLoss(2), rotation aug, Adam 1e-3, bs16,
  20 epochs, best-by-VALIDATION, seed 42, all 9 folds, held-out class =
  unknown at test. msp/ent/energy metrics MUST reproduce Phase-2 v2
  exactly (script self-checks against phase2/results/openset_loco.json).

Score orientations (anomaly = HIGH means unknown-like):
  msp: -maxprob | entropy: +ent | energy: +en (Liu 2020)
  maha: +min-class mahalanobis | knn: +kNN-dist | logit_norm/feat_norm: +norm
  (if a score's AUROC < 0.5 the orientation is inverted for this data —
   reported as diagnostic 'best_orientation_auroc', primary stays declared)

Outputs: phase3/results/openset_loco_v3.{csv,json}
         phase3/results/openset_v3_scores_{class}.npz
         phase3/results/openset_v3_valid_scores_{class}.npz
         phase3/models/loco_v3_{class}_best.pth
"""
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets

import p3_paths
import common
import research_eval as RE
from openset_loco import SubsetFolder, train_fold, energy_score, \
    entropy_score  # Phase-2 code, READ-ONLY reuse (protocol identity)

DEVICE = common.get_device()
DATA = common.DEFAULT_DATA_ROOT
CLASSES = common.EXPECTED_CLASSES
SCORES = ("maxprob", "entropy", "energy", "maha", "knn",
          "logit_norm", "feat_norm")
KNN_K = 10
MAHA_EPS = 1e-4


# ---------------- feature extraction ----------------
class FeatureHook:
    """Capture the input of HybridMS.head (= cls_out, 128-d)."""

    def __init__(self, model):
        self.feat = None
        self.handle = model.head.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self.feat = inp[0].detach()

    def remove(self):
        self.handle.remove()


@torch.no_grad()
def extract(model, root, transform=None, bs=64):
    tf = transform or common.get_transforms(False)
    ds = datasets.ImageFolder(os.path.join(DATA, root), transform=tf)
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4)
    xs, ys = [], []
    hook = FeatureHook(model)
    for x, yb in loader:
        x = x.to(DEVICE)
        logits = model(x)
        ys.append(yb.numpy())
        xs.append((logits, hook.feat))
    hook.remove()
    logits = torch.cat([a for a, _ in xs])
    feats = torch.cat([b for _, b in xs])
    return logits, feats, np.concatenate(ys)


# ---------------- OOD scores ----------------
def fit_maha(train_feats, train_labels, n_classes):
    means = torch.stack([train_feats[train_labels == c].mean(0)
                         for c in range(n_classes)])
    Xc = train_feats - means[train_labels]
    cov = (Xc.T @ Xc) / max(1, len(train_feats) - n_classes)
    cov = cov + MAHA_EPS * torch.eye(cov.shape[0], device=cov.device)
    P = torch.linalg.inv(cov)
    return means, P


def maha_scores(feats, means, P):
    d = feats.unsqueeze(1) - means.unsqueeze(0)          # (N,C,D)
    m = torch.einsum("ncd,de,nce->nc", d, P, d)
    return m.min(dim=1).values                            # nearest class


def knn_scores(test_feats, bank_feats, k=KNN_K):
    d = torch.cdist(test_feats, bank_feats)
    return d.topk(k, largest=False).values[:, -1]


# ---------------- calibration ----------------
def fit_temperature(logits, y, device=DEVICE):
    """Temperature scaling on VALID (known-only): minimize NLL."""
    T = nn.Parameter(torch.ones(1, device=device))
    opt = torch.optim.LBFGS([T], lr=0.05, max_iter=50)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / T.clamp(0.1, 10.0), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(T.clamp(0.1, 10.0).item())


def ece(probs, y, n_bins=15):
    conf = probs.max(1).values
    pred = probs.argmax(1)
    acc = (pred == y).float()
    idx = torch.bucketize(conf.cpu(),
                          torch.linspace(0, 1, n_bins + 1)[1:-1])
    e, n = 0.0, len(y)
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        e += m.float().mean().item() * abs(
            acc[m].mean().item() - conf[m].mean().item())
    return e


def fpr95(anom, labels):
    """Phase-2 v2 convention: capture 95% of UNKNOWN, fraction of KNOWN
    flagged. High anomaly = unknown-like. Lower = better."""
    order = np.argsort(-anom)
    labs = labels[order]
    tps = np.cumsum(labs == 1)
    target = int(np.ceil(0.95 * (labs == 1).sum()))
    idx = min(int(np.searchsorted(tps, target)), len(labs) - 1)
    flagged_known = int(np.cumsum(labs == 0)[idx])
    return float(flagged_known / max(1, int((labs == 0).sum())))


def classwise_tpr(known_thr, unknown_scores, unknown_preds):
    """Per-predicted-class thresholds from known VALID; flag unknown if
    score > threshold of its predicted class."""
    flagged = 0
    for s, pc in zip(unknown_scores, unknown_preds):
        thr = known_thr.get(int(pc), None)
        if thr is not None and s > thr:
            flagged += 1
    return flagged / max(1, len(unknown_scores))


def main():
    common.set_seed(42)
    folds = []
    for held in CLASSES:
        print(f"\n===== LOCO v3 fold: hold out {held} =====", flush=True)
        t0 = time.time()
        model, best, keep = train_fold(held)
        model.load_state_dict(best["state"])
        model.eval()

        # ---- features: train bank / valid calibration / test scoring ----
        # NOTE: train/valid/test FOLDERS all contain 9 classes while the
        # model is 8-class. Filter to known classes and remap labels to
        # 0..7 (Phase-2 train_fold used SubsetFolder for exactly this).
        held_idx = CLASSES.index(held)
        train_logits, train_feats, train_y9 = extract(model, "train")
        valid_logits, valid_feats, valid_y9 = extract(model, "valid")
        test_logits, test_feats, test_y = extract(model, "test")

        tr_mask = train_y9 != held_idx
        va_mask = valid_y9 != held_idx
        train_feats = train_feats[tr_mask]
        train_y = np.array([keep.index(CLASSES[i])
                            for i in train_y9[tr_mask]])
        valid_logits = valid_logits[va_mask]
        valid_feats = valid_feats[va_mask]
        valid_y = np.array([keep.index(CLASSES[i])
                            for i in valid_y9[va_mask]])

        maha_means, maha_P = fit_maha(train_feats, train_y, len(keep))

        def all_scores(logits, feats):
            probs = F.softmax(logits, 1)
            s = {
                "maxprob": -probs.max(1).values,       # anomaly = -msp
                "entropy": entropy_score(probs),
                "energy": energy_score(logits),
                "maha": maha_scores(feats, maha_means, maha_P),
                "knn": knn_scores(feats, train_feats),
                "logit_norm": logits.norm(dim=1),
                "feat_norm": feats.norm(dim=1),
            }
            return {k: v.cpu().numpy() for k, v in s.items()}

        tr_s = all_scores(train_logits, train_feats)
        va_s = all_scores(valid_logits, valid_feats)
        te_s = all_scores(test_logits, test_feats)

        # ---- temperature scaling fitted on VALID (known only) ----
        T_star = fit_temperature(valid_logits,
                                torch.from_numpy(valid_y).to(DEVICE))
        probs_T = F.softmax(test_logits / T_star, 1)
        te_s_T = {
            "maxprob": -probs_T.max(1).values.cpu().numpy(),
            "entropy": entropy_score(F.softmax(test_logits / T_star, 1)
                                     ).cpu().numpy(),
            "energy": energy_score(test_logits / T_star).cpu().numpy(),
        }

        unknown = (test_y == held_idx).astype(int)
        pred8 = test_logits.argmax(1).cpu().numpy()
        known_mask = unknown == 0
        keep_idx_map = {c: i for i, c in enumerate(CLASSES)}
        true8 = np.array([keep.index(CLASSES[i]) if i != held_idx else -1
                          for i in test_y])
        known_acc = float((pred8[known_mask] == true8[known_mask]).mean())

        # ECE on KNOWN test samples — labels MUST be remapped to the
        # 8-class space first (test_y holds 9-class indices; comparing
        # them against 8-class predictions inflates ECE — caught in v3
        # first run, corrected values in openset_v3_ece_corrected.json).
        true8_known = np.array([keep.index(CLASSES[i])
                                for i in test_y[known_mask]])
        ece_t1 = ece(F.softmax(test_logits, 1)[known_mask].cpu(),
                    torch.from_numpy(true8_known))
        ece_tS = ece(probs_T[known_mask].cpu(),
                     torch.from_numpy(true8_known))

        # ---- per-score metrics ----
        from sklearn.metrics import average_precision_score
        fold = {"held_out": held,
                "n_known_test": int(known_mask.sum()),
                "n_unknown_test": int(unknown.sum()),
                "best_val_acc_8class": round(best["val_accuracy"], 4),
                "best_epoch": best["epoch"],
                "T_star_valid": round(T_star, 4),
                "ece_known_t1": round(ece_t1, 4),
                "ece_known_tstar": round(ece_tS, 4),
                "known_class_accuracy": round(known_acc, 4),
                "minutes": round((time.time() - t0) / 60, 1)}
        for sc in SCORES:
            a = te_s[sc]
            au = float(RE._auroc(a, unknown))
            fold[f"auroc_{sc}"] = round(au, 4)
            fold[f"best_orientation_auroc_{sc}"] = round(max(au, 1 - au), 4)
            fold[f"aupr_{sc}"] = round(float(average_precision_score(
                unknown, a)), 4)
            fold[f"fpr95_{sc}"] = round(fpr95(a, unknown), 4)
            # distribution stats: known vs unknown
            fold[f"dist_{sc}_known_mean"] = round(
                float(a[known_mask].mean()), 4)
            fold[f"dist_{sc}_unknown_mean"] = round(
                float(a[~known_mask].mean()), 4)
            fold[f"dist_{sc}_known_med"] = round(
                float(np.median(a[known_mask])), 4)
            fold[f"dist_{sc}_unknown_med"] = round(
                float(np.median(a[~known_mask])), 4)
            # temperature-scaled variants for the three logit scores
            if sc in ("maxprob", "entropy", "energy"):
                fold[f"auroc_{sc}_tstar"] = round(
                    float(RE._auroc(te_s_T[sc], unknown)), 4)
            # threshold analysis (valid-calibrated, test evaluated once)
            thr = float(np.quantile(va_s[sc], 0.95))
            fold[f"tpr_at_fpr5_{sc}"] = round(
                float((te_s[sc][~known_mask] > thr).mean()), 4)
            # class-wise thresholds from known valid, per predicted class
            known_thr = {}
            for c in range(len(keep)):
                m = valid_y == c
                if m.sum() >= 5:
                    known_thr[c] = float(np.quantile(va_s[sc][m], 0.95))
            fold[f"tpr_classwise_{sc}"] = round(
                classwise_tpr(known_thr,
                              te_s[sc][~known_mask],
                              pred8[~known_mask]), 4)
            print(f"  [{held}] {sc:10s} AUROC={fold[f'auroc_{sc}']:.3f} "
                  f"FPR95={fold[f'fpr95_{sc}']:.3f} "
                  f"TPR@FPR5={fold[f'tpr_at_fpr5_{sc}']:.3f}", flush=True)

        folds.append(fold)

        # ---- persist fold model + raw scores (auditability) ----
        torch.save({"state_dict": {k: v.cpu() for k, v in
                                    model.state_dict().items()},
                    "model_type": "hybrid_ms",
                    "model_kwargs": {"use_se": True},
                    "num_classes": len(keep), "keep_classes": keep,
                    "held_out": held, "val_accuracy": best["val_accuracy"],
                    "T_star": T_star, "seed": 42},
                   os.path.join(p3_paths.P3_MODELS,
                               f"loco_v3_{held}_best.pth"))
        np.savez(os.path.join(p3_paths.P3_RESULTS,
                             f"openset_v3_scores_{held}.npz"),
                 y=test_y, held_idx=held_idx, **te_s,
                 **{f"{k}_tstar": v for k, v in te_s_T.items()})
        np.savez(os.path.join(p3_paths.P3_RESULTS,
                             f"openset_v3_valid_scores_{held}.npz"),
                 y=valid_y, **va_s)
        del model
        torch.cuda.empty_cache()

    # ---- aggregate ----
    def mean_of(key):
        return round(float(np.mean([f[key] for f in folds])), 4)

    out = {
        "protocol": "LOCO v3 = Phase-2 protocol (E7 recipe, 8-class, "
                    "seed 42, best-by-val) + feature-space scores "
                    "(maha/knn/norm), calibration (T*, ECE), thresholds "
                    "(global/classwise, valid-calibrated). All 9 folds.",
        "n_folds": len(folds),
        "score_orientations": {
            "maxprob": "-maxprob (low msp = unknown)",
            "entropy": "+entropy", "energy": "+energy (Liu 2020)",
            "maha": "+min-class Mahalanobis", "knn": f"+{KNN_K}NN dist",
            "logit_norm": "+logit L2 norm", "feat_norm": "+feature L2 norm"},
        "folds": folds,
        "mean_auroc": {sc: mean_of(f"auroc_{sc}") for sc in SCORES},
        "mean_auroc_tstar": {sc: mean_of(f"auroc_{sc}_tstar")
                              for sc in ("maxprob", "entropy", "energy")},
        "mean_aupr": {sc: mean_of(f"aupr_{sc}") for sc in SCORES},
        "mean_fpr95": {sc: mean_of(f"fpr95_{sc}") for sc in SCORES},
        "mean_tpr_at_fpr5": {sc: mean_of(f"tpr_at_fpr5_{sc}")
                              for sc in SCORES},
        "mean_tpr_classwise": {sc: mean_of(f"tpr_classwise_{sc}")
                                for sc in SCORES},
        "mean_known_class_accuracy": mean_of("known_class_accuracy"),
        "mean_ece_known": {"t1": mean_of("ece_known_t1"),
                           "tstar": mean_of("ece_known_tstar")},
    }

    # ---- sanity check vs Phase-2 v2 (msp/ent/energy must reproduce) ----
    v2_path = os.path.join(p2_paths_ref(), "openset_loco.json")
    sanity = {"checked": False}
    if os.path.exists(v2_path):
        v2 = json.load(open(v2_path))
        v2f = {f["held_out"]: f for f in v2["folds"]}
        mism = []
        for f in folds:
            h = f["held_out"]
            for k3, k2 in (("auroc_maxprob", "auroc_maxprob"),
                           ("auroc_entropy", "auroc_entropy"),
                           ("auroc_energy", "auroc_energy"),
                           ("fpr95_energy", "fpr95_energy")):
                if h in v2f and abs(f[k3] - v2f[h][k2]) > 1e-3:
                    mism.append((h, k3, f[k3], v2f[h][k2]))
        sanity = {"checked": True, "n_mismatch": len(mism),
                  "mismatches": mism[:20]}
    out["sanity_vs_phase2_v2"] = sanity

    out_csv = os.path.join(p3_paths.P3_RESULTS, "openset_loco_v3.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(folds[0].keys()))
        w.writeheader()
        w.writerows(folds)
    out_json = os.path.join(p3_paths.P3_RESULTS, "openset_loco_v3.json")
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)
    print("\n=== LOCO v3 means ===", flush=True)
    print(json.dumps({k: out[k] for k in ("mean_auroc", "mean_fpr95",
                                          "mean_tpr_at_fpr5",
                                          "mean_known_class_accuracy",
                                          "mean_ece_known",
                                          "sanity_vs_phase2_v2")},
                     indent=2), flush=True)
    print(f"saved {out_csv} and {out_json}", flush=True)


def p2_paths_ref():
    return os.path.join(p3_paths.PROJECT_ROOT, "phase2", "results")


if __name__ == "__main__":
    main()