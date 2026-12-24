#!/usr/bin/env python
"""
p2_phase1.py — Phase 4 P2 Phase 1: feature representation x distance
metric grid on the FULL 9-fold LOCO protocol.

Grid (user-specified):
  representations:
    cls    = head input = norm(x[:,0,:])            (128-d) — EXACTLY the
             Phase-3 anchor feature (fair-comparison guarantee)
    gap    = spatial mean of the fused multi-scale map (post-SE,
             pre-proj)                               (128-d) — classic GAP
    penult = norm input = raw cls BEFORE final LayerNorm (128-d)
    concat = [cls ; gap]                             (256-d)
  metrics (anomaly = higher is more unknown-like):
    maha   = min-class Mahalanobis, SHARED within-class covariance +
             ridge 1e-4 — Phase-3 formula EXACTLY (fit_maha/maha_scores
             reproduced line-for-line from openset_loco_v3.py)
    knn    = distance to k=10-th nearest neighbor in the pooled known
             train bank — Phase-3 formula exactly
    cosine = 1 - max_c cosine_sim(x, mu_c) over the 8 known class means
             (documented definition; Phase 3 had no cosine baseline)

Protocol (user-mandated):
  - full 9-fold LOCO, every fold's result kept (rule: no fold cherry-pick)
  - fold models REUSED from phase3/models/loco_v3_{held}_best.pth —
    NO retraining (rule: don't retrain existing models)
  - thresholds calibrated on VALID known-class data ONLY (quantile 0.95,
    same as Phase 3); test never used for threshold/selection
  - metrics per fold: AUROC, AUPR, FPR95 (capture-95%-unknown
    convention), TPR@FPR5 (valid-calibrated), known-class accuracy,
    valid AUROC (for Phase-2 selection WITHOUT touching test)
  - SELF-CHECK: cls+maha test AUROC must reproduce Phase-3 per-fold
    values (Center 0.9124 ... Scratch 0.9854, mean 0.8798) — guards
    fair comparison; mismatch aborts with evidence saved.

Outputs (phase4/results/):
  p2_phase1_results.json / .csv / .log
  p2_phase1_scores_{held}.npz   (raw test+valid scores, Phase-2 reuse)
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader
from torchvision import datasets

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "phase3", "src"))
import p3_paths          # noqa: E402
import common            # noqa: E402
import research_eval as RE  # noqa: E402

DEVICE = common.get_device()
DATA = common.DEFAULT_DATA_ROOT
CLASSES = list(common.EXPECTED_CLASSES)
KNN_K = 10
MAHA_EPS = 1e-4          # Phase-3 ridge, identical
REPS = ("cls", "gap", "penult", "concat")
METRICS = ("maha", "knn", "cosine")
P3_AUROC_MAHA = {"Center": 0.9124, "Donut": 0.9666, "Edge-Loc": 0.8079,
                 "Edge-Ring": 0.7336, "Local": 0.9863, "Near-Full": 0.9472,
                 "Normal": 0.6365, "Random": 0.9421, "Scratch": 0.9854}
SELF_CHECK_TOL = 2e-3


def log(msg):
    print(f"[p2s1] {msg}", flush=True)


# ---------------- multi-representation feature extraction ----------------
class MultiRepHook:
    """One forward pass captures all three base representations.

    cls    : head forward-pre-hook  -> inp[0] = norm(x[:,0,:])  (B,128)
    penult : norm forward-pre-hook  -> inp[0] = x[:,0,:] pre-norm (B,128)
    gap    : se forward hook         -> out = fused map (B,D,14,14),
             spatial mean -> (B,D). Equivalent to mean of pre-proj tokens.
    concat is derived post-hoc as [cls; gap].
    """

    def __init__(self, model):
        self.cls = self.penult = self.gap = None
        self.h1 = model.head.register_forward_pre_hook(
            lambda m, i: setattr(self, "cls", i[0].detach()))
        self.h2 = model.norm.register_forward_pre_hook(
            lambda m, i: setattr(self, "penult", i[0].detach()))
        self.h3 = model.se.register_forward_hook(
            lambda m, i, o: setattr(self, "gap", o.mean(dim=(2, 3)).detach()))

    def remove(self):
        for h in (self.h1, self.h2, self.h3):
            h.remove()


@torch.no_grad()
def extract_multirep(model, root, bs=64):
    tf = common.get_transforms(False)
    ds = datasets.ImageFolder(os.path.join(DATA, root), transform=tf)
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4)
    logits_l, cls_l, pen_l, gap_l, ys = [], [], [], [], []
    hook = MultiRepHook(model)
    for x, yb in loader:
        x = x.to(DEVICE)
        logits = model(x)
        logits_l.append(logits.detach().cpu())
        cls_l.append(hook.cls.cpu())
        pen_l.append(hook.penult.cpu())
        gap_l.append(hook.gap.cpu())
        ys.append(yb.numpy())
    hook.remove()
    cat = lambda ls: torch.cat(ls)          # noqa: E731
    feats = {"cls": cat(cls_l), "penult": cat(pen_l), "gap": cat(gap_l),
             "concat": torch.cat([cat(cls_l), cat(gap_l)], dim=1)}
    return cat(logits_l), feats, np.concatenate(ys)


# ---------------- Phase-3-identical score functions ----------------
def fit_maha(train_feats, train_labels, n_classes):
    means = torch.stack([train_feats[train_labels == c].mean(0)
                         for c in range(n_classes)])
    Xc = train_feats - means[train_labels]
    cov = (Xc.T @ Xc) / max(1, len(train_feats) - n_classes)
    cov = cov + MAHA_EPS * torch.eye(cov.shape[0], device=cov.device)
    P = torch.linalg.inv(cov)
    return means, P


def maha_scores(feats, means, P):
    d = feats.unsqueeze(1) - means.unsqueeze(0)
    m = torch.einsum("ncd,de,nce->nc", d, P, d)
    return m.min(dim=1).values


def knn_scores(test_feats, bank_feats, k=KNN_K):
    d = torch.cdist(test_feats, bank_feats)
    return d.topk(k, largest=False).values[:, -1]


def cosine_scores(feats, means):
    """1 - max_c cosine similarity to known class means."""
    fn = F.normalize(feats, dim=1)
    mn = F.normalize(means, dim=1)
    sim = fn @ mn.T                          # (N, C)
    return 1.0 - sim.max(dim=1).values


def fpr95(anom, labels):
    """Phase-3 convention: capture 95% of UNKNOWN, fraction of KNOWN
    flagged. High anomaly = unknown-like. Lower = better."""
    order = np.argsort(-anom)
    labs = labels[order]
    tps = np.cumsum(labs == 1)
    target = int(np.ceil(0.95 * (labs == 1).sum()))
    idx = min(int(np.searchsorted(tps, target)), len(labs) - 1)
    flagged_known = int(np.cumsum(labs == 0)[idx])
    return float(flagged_known / max(1, int((labs == 0).sum())))


def main():
    common.set_seed(42)
    result = {"grid": {"representations": list(REPS), "metrics": list(METRICS)},
              "rep_definitions": {
                  "cls": "head input = norm(x[:,0,:]) (Phase-3 anchor)",
                  "gap": "spatial mean of fused map (post-SE, pre-proj)",
                  "penult": "norm input = raw cls pre-LayerNorm",
                  "concat": "[cls; gap] 256-d"},
              "metric_definitions": {
                  "maha": "min-class Mahalanobis, shared within-class cov "
                          "+ ridge 1e-4 (Phase-3 formula exact)",
                  "knn": f"k={KNN_K} nearest-neighbor distance, pooled "
                         "known train bank (Phase-3 formula exact)",
                  "cosine": "1 - max_c cos_sim(x, class_mean_c)"},
              "protocol": "full 9-fold LOCO; thresholds from VALID known "
                          "only (q=0.95); test never used for tuning; "
                          "fold models reused, no retraining",
              "folds": [], "self_check": {}}

    all_scores_npz = {}
    for held in CLASSES:
        t0 = time.time()
        held_idx = CLASSES.index(held)
        ck = torch.load(os.path.join(p3_paths.P3_MODELS,
                                     f"loco_v3_{held}_best.pth"),
                        map_location=DEVICE, weights_only=False)
        keep = list(ck["keep_classes"])
        model = common.build_model_from_ckpt(ck, DEVICE)
        model.load_state_dict(ck["state_dict"])
        model.eval()

        # ---- extract all reps (train/valid/test, one pass each) ----
        tr_logits, tr_feats9, tr_y9 = extract_multirep(model, "train")
        va_logits, va_feats9, va_y9 = extract_multirep(model, "valid")
        te_logits, te_feats9, te_y9 = extract_multirep(model, "test")

        # ---- filter to known classes, remap to 0..7 (Phase-3 exact) ----
        tr_mask = tr_y9 != held_idx
        va_mask = va_y9 != held_idx
        tr_y = np.array([keep.index(CLASSES[i]) for i in tr_y9[tr_mask]])
        va_y = np.array([keep.index(CLASSES[i]) for i in va_y9[va_mask]])
        train_feats = {r: tr_feats9[r][tr_mask] for r in REPS}
        valid_feats = {r: va_feats9[r][va_mask] for r in REPS}
        test_feats = {r: te_feats9[r] for r in REPS}   # all 9 classes

        unknown = (te_y9 == held_idx).astype(int)
        known_mask = unknown == 0
        pred8 = te_logits.argmax(1).numpy()
        true8 = np.array([keep.index(CLASSES[i]) if i != held_idx else -1
                          for i in te_y9])
        known_acc = float((pred8[known_mask] == true8[known_mask]).mean())

        fold = {"held_out": held, "n_known_test": int(known_mask.sum()),
                "n_unknown_test": int(unknown.sum()),
                "known_class_accuracy": round(known_acc, 4),
                "minutes": round((time.time() - t0) / 60, 2)}
        score_dump = {"y_test": te_y9, "y_valid": va_y,
                      "held_idx": held_idx, "known_acc": known_acc}

        # ---- per-representation fit + score + metrics ----
        for r in REPS:
            means, P = fit_maha(train_feats[r], tr_y, len(keep))
            bank = train_feats[r]
            for split, feats in (("test", test_feats[r]),
                                  ("valid", valid_feats[r])):
                s = {"maha": maha_scores(feats, means, P),
                     "knn": knn_scores(feats, bank),
                     "cosine": cosine_scores(feats, means)}
                for m, v in s.items():
                    score_dump[f"{r}_{m}_{split}"] = v.cpu().numpy()

            # valid-calibrated threshold (known valid only, q=0.95)
            te_s = {m: score_dump[f"{r}_{m}_test"] for m in METRICS}
            va_s = {m: score_dump[f"{r}_{m}_valid"] for m in METRICS}
            for m in METRICS:
                # RE._auroc = Phase-3's exact Mann-Whitney implementation
                # (parity guarantee for the 0.8798 fair comparison)
                au = float(RE._auroc(te_s[m], unknown))
                # NOTE: the valid split is known-only after LOCO filtering,
                # so a known-vs-unknown valid AUROC is undefined; threshold
                # calibration quality is reported via valid score stats
                # (mean/p95) below + TPR@FPR5 on test.
                thr = float(np.quantile(va_s[m], 0.95))
                tpr_fpr5 = float((te_s[m][~known_mask] > thr).mean())
                fold[f"auroc_{r}_{m}"] = round(au, 4)
                fold[f"aupr_{r}_{m}"] = round(float(
                    average_precision_score(unknown, te_s[m])), 4)
                fold[f"fpr95_{r}_{m}"] = round(fpr95(te_s[m], unknown), 4)
                fold[f"tpr_at_fpr5_{r}_{m}"] = round(tpr_fpr5, 4)
                fold[f"thr_valid_{r}_{m}"] = round(thr, 4)
                fold[f"dist_{r}_{m}_known_mean"] = round(
                    float(te_s[m][known_mask].mean()), 4)
                fold[f"dist_{r}_{m}_unknown_mean"] = round(
                    float(te_s[m][~known_mask].mean()), 4)
                # valid-side known score stats (calibration quality);
                # per-fold TPR@FPR5 above IS the per-unknown-class
                # detection rate at the valid threshold (each fold holds
                # out exactly one class)
                fold[f"valid_{r}_{m}_mean"] = round(
                    float(va_s[m].mean()), 4)
                fold[f"valid_{r}_{m}_p95"] = round(
                    float(np.quantile(va_s[m], 0.95)), 4)

        # ---- self-check: cls+maha vs Phase-3 per-fold AUROC ----
        p3_au = P3_AUROC_MAHA[held]
        mine_au = fold["auroc_cls_maha"]
        ok = abs(mine_au - p3_au) <= SELF_CHECK_TOL
        fold["self_check_cls_maha"] = {"phase3": p3_au, "p2_phase1": mine_au,
                                       "abs_diff": round(abs(mine_au - p3_au), 6),
                                       "pass": bool(ok)}
        result["self_check"][held] = fold["self_check_cls_maha"]
        if not ok:
            log(f"!! SELF-CHECK FAILED for {held}: phase3={p3_au} "
                f"p2={mine_au} — aborting, evidence kept")
            with open(os.path.join(HERE, "..", "results",
                                   "p2_phase1_selfcheck_failed.json"), "w") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            sys.exit(1)

        result["folds"].append(fold)
        np.savez(os.path.join(HERE, "..", "results",
                              f"p2_phase1_scores_{held}.npz"), **score_dump)
        log(f"[{held}] known_acc={known_acc:.4f} | " + " | ".join(
            f"{r}/{m}: AUROC={fold[f'auroc_{r}_{m}']:.3f} "
            f"FPR95={fold[f'fpr95_{r}_{m}']:.3f} "
            f"TPR@FPR5={fold[f'tpr_at_fpr5_{r}_{m}']:.3f}"
            for r in REPS for m in METRICS))
        del model
        torch.cuda.empty_cache()

    # ---- aggregate ----
    agg = {}
    for r in REPS:
        for m in METRICS:
            key = f"{r}_{m}"
            aus = [f[f"auroc_{key}"] for f in result["folds"]]
            aggp = [f[f"aupr_{key}"] for f in result["folds"]]
            fp = [f[f"fpr95_{key}"] for f in result["folds"]]
            tf = [f[f"tpr_at_fpr5_{key}"] for f in result["folds"]]
            agg[key] = {
                "auroc_mean": round(float(np.mean(aus)), 4),
                "auroc_std": round(float(np.std(aus)), 4),
                "auroc_per_fold": aus,
                "aupr_mean": round(float(np.mean(aggp)), 4),
                "aupr_per_fold": aggp,
                "fpr95_mean": round(float(np.mean(fp)), 4),
                "fpr95_per_fold": fp,
                "tpr_at_fpr5_mean": round(float(np.mean(tf)), 4),
                "tpr_at_fpr5_per_fold": tf,
            }
    result["aggregate"] = agg
    result["phase3_reference"] = {
        "maha_cls_auroc_mean": 0.8798,
        "per_fold": P3_AUROC_MAHA,
        "note": "fair-comparison anchor: identical protocol, features, "
                "formula, thresholds (valid q=0.95), metrics"}

    out = os.path.join(HERE, "..", "results", "p2_phase1_results.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    # flat csv: fold x rep x metric
    import csv as csvmod
    csv_path = os.path.join(HERE, "..", "results", "p2_phase1_results.csv")
    with open(csv_path, "w", newline="") as f:
        w = csvmod.writer(f)
        w.writerow(["held_out", "rep", "metric", "auroc", "aupr", "fpr95",
                    "tpr_at_fpr5", "thr_valid", "known_acc",
                    "self_check_pass"])
        for fd in result["folds"]:
            for r in REPS:
                for m in METRICS:
                    k = f"{r}_{m}"
                    w.writerow([fd["held_out"], r, m,
                                fd[f"auroc_{k}"], fd[f"aupr_{k}"],
                                fd[f"fpr95_{k}"], fd[f"tpr_at_fpr5_{k}"],
                                fd[f"thr_valid_{k}"],
                                fd["known_class_accuracy"],
                                fd["self_check_cls_maha"]["pass"]])
    log(f"saved {os.path.abspath(out)} and {csv_path}")
    log("AGGREGATE (mean AUROC over 9 folds):")
    for key, a in agg.items():
        log(f"  {key:16s} AUROC={a['auroc_mean']:.4f}±{a['auroc_std']:.4f} "
            f"AUPR={a['aupr_mean']:.4f} FPR95={a['fpr95_mean']:.4f} "
            f"TPR@FPR5={a['tpr_at_fpr5_mean']:.4f}")


if __name__ == "__main__":
    main()