#!/usr/bin/env python
"""
p2_select.py — Phase 4 P2: valid-only selection protocol for Phase-2
(covariance/shrinkage) candidates + feature caching for Phase-2 reuse.

WHY: Phase-1 evaluation uses TEST (fair comparison vs 0.8798), but
selecting which combos advance to Phase 2 must NOT touch test (rule 4
+ user requirement 7). The valid split is known-only after LOCO
filtering, so a naive valid AUROC is undefined.

PROTOCOL — pseudo-OOD on valid (mini-LOCO, zero test usage); DEFINED
BEFORE computing (this docstring is the pre-definition):

  For each of the 9 folds and each known class c (8 per fold, in the
  fold's remapped 0..7 label space):
    - bank = fold's TRAIN known-class features EXCLUDING class c
    - fit the Phase-1 metric formula on the bank (maha: shared
      within-class cov + ridge 1e-4 on the remaining 7 classes;
      knn: k=10 bank distance; cosine: 7 class means)
    - score ALL known-class VALID features: class-c samples =
      unknown (label 1), other 7 classes = known (label 0)
    - AUROC_pseudo(c)   (RE._auroc, Phase-3-identical)
  Selection score = mean AUROC_pseudo over 8 c's x 9 folds (72 values).

DECISION RULES (pre-defined):
  - Phase-2 covariance variants apply ONLY to the Mahalanobis family
    (kNN/cosine have no covariance parameterization) -> rank the 4
    reps by their maha selection score.
  - Top-2 reps advance; a 3rd is included if within 0.005 of the 2nd
    (robustness band).
  - Phase-2 grid: selected rep(s) x covariance {shared, class_wise,
    global} x shrinkage lambda {0.0, 0.1, 0.3, 0.5, 0.7}, with
    Sigma_l = (1-l)*Sigma + l*(tr(Sigma)/D)*I. Final variant/lambda
    chosen by THIS valid protocol; test evaluated once for reporting
    and NEVER used for the choice.
  - Secondary robustness stat: worst per-fold selection score.

ALSO:
  - extracts and SAVES all features (train/valid/test, 4 reps) per
    fold to phase4/results/p2_feats_{held}.npz so Phase 2 needs no
    re-extraction;
  - determinism check: re-computes cls+maha TEST scores from freshly
    extracted features and compares against the Phase-1 saved npz
    (max|delta| and AUROC delta must be < 1e-3, else flagged loudly).

Read-only w.r.t. phase1-3 (loads fold ckpts; NO training). Writes
phase4/results only.
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "phase3", "src"))
import p3_paths          # noqa: E402
import common            # noqa: E402
import research_eval as RE  # noqa: E402
from p2_phase1 import (REPS, METRICS, extract_multirep, fit_maha,  # noqa: E402
                       maha_scores, knn_scores, cosine_scores)

DEVICE = common.get_device()
CLASSES = list(common.EXPECTED_CLASSES)
BAND = 0.005
DET_TOL = 1e-3


def log(msg):
    print(f"[p2sel] {msg}", flush=True)


def remap_excluding(labels, c):
    """Remap 0..7 labels excluding class c -> contiguous 0..6."""
    keep_vals = [v for v in range(8) if v != c]
    mapping = {v: i for i, v in enumerate(keep_vals)}
    return np.array([mapping[v] for v in labels])


def main():
    common.set_seed(42)
    log(f"env: torch={torch.__version__} cuda={torch.version.cuda} "
        f"gpu={torch.cuda.get_device_name(0)} seed=42")
    out = {"protocol": "pseudo-OOD valid selection (see script docstring "
                        "for the pre-defined protocol and decision rules)",
           "decision_rules": {
               "scope": "maha family only (covariance variants are "
                        "maha-specific)",
               "rank_by": "mean pseudo-OOD valid AUROC (72 = 8c x 9folds)",
               "advance": "top-2 reps; +1 if within 0.005 of #2",
               "phase2_grid": {
                   "covariance": ["shared", "class_wise", "global"],
                   "lambda": [0.0, 0.1, 0.3, 0.5, 0.7],
                   "shrinkage_formula":
                       "Sigma_l = (1-l)*Sigma + l*(tr(Sigma)/D)*I",
                   "final_choice_by": "same valid protocol; test never "
                                      "used for the choice"}},
           "folds": [], "selection": {}, "determinism": {}}

    t_all = time.time()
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

        tr_logits, tr_feats9, tr_y9 = extract_multirep(model, "train")
        va_logits, va_feats9, va_y9 = extract_multirep(model, "valid")
        te_logits, te_feats9, te_y9 = extract_multirep(model, "test")

        # ---- cache features for Phase-2 reuse ----
        np.savez(os.path.join(HERE, "..", "results",
                              f"p2_feats_{held}.npz"),
                 **{f"train_{r}": tr_feats9[r].numpy() for r in REPS},
                 **{f"valid_{r}": va_feats9[r].numpy() for r in REPS},
                 **{f"test_{r}": te_feats9[r].numpy() for r in REPS},
                 train_y9=tr_y9, valid_y9=va_y9, test_y9=te_y9,
                 keep_classes=np.array(keep), held_idx=held_idx)

        # ---- filter to known + remap (Phase-3 exact) ----
        tr_mask = tr_y9 != held_idx
        va_mask = va_y9 != held_idx
        tr_y = np.array([keep.index(CLASSES[i]) for i in tr_y9[tr_mask]])
        va_y = np.array([keep.index(CLASSES[i]) for i in va_y9[va_mask]])
        train_feats = {r: tr_feats9[r][tr_mask] for r in REPS}
        valid_feats = {r: va_feats9[r][va_mask] for r in REPS}

        # ---- determinism check vs Phase-1 npz (cls+maha test scores) ----
        p1 = np.load(os.path.join(HERE, "..", "results",
                                 f"p2_phase1_scores_{held}.npz"))
        means8, P8 = fit_maha(train_feats["cls"], tr_y, 8)
        cls_maha_te = maha_scores(te_feats9["cls"], means8,
                                  P8).cpu().numpy()
        unk9 = (te_y9 == held_idx).astype(int)
        d_max = float(np.abs(cls_maha_te - p1["cls_maha_test"]).max())
        d_au = abs(float(RE._auroc(cls_maha_te, unk9))
                   - float(RE._auroc(p1["cls_maha_test"], unk9)))
        det_ok = d_max < DET_TOL and d_au < DET_TOL
        out["determinism"][held] = {"max_score_delta": d_max,
                                    "auroc_delta": d_au, "pass": det_ok}
        if not det_ok:
            log(f"!! DETERMINISM CHECK FAILED for {held}: "
                f"max|d|={d_max:.2e} dAUROC={d_au:.2e}")

        # ---- pseudo-OOD selection ----
        fold_res = {"held_out": held, "pseudo_ood": {}}
        for r in REPS:
            for m in METRICS:
                per_c = []
                for c in range(8):
                    bank_mask = tr_y != c
                    bank = train_feats[r][bank_mask]
                    bank_y = remap_excluding(tr_y[bank_mask], c)
                    unk_va = (va_y == c).astype(int)
                    if m == "maha":
                        mu, Pc = fit_maha(bank, bank_y, 7)
                        s = maha_scores(valid_feats[r], mu,
                                        Pc).cpu().numpy()
                    elif m == "knn":
                        s = knn_scores(valid_feats[r],
                                        bank).cpu().numpy()
                    else:  # cosine
                        mu7 = torch.stack(
                            [bank[bank_y == cc].mean(0) for cc in range(7)])
                        s = cosine_scores(valid_feats[r],
                                          mu7).cpu().numpy()
                    per_c.append(float(RE._auroc(s, unk_va)))
                fold_res["pseudo_ood"][f"{r}_{m}"] = {
                    "per_c": [round(x, 4) for x in per_c],
                    "fold_mean": round(float(np.mean(per_c)), 4),
                    "worst_c": round(float(np.min(per_c)), 4)}
        out["folds"].append(fold_res)
        log(f"[{held}] done in {(time.time()-t0)/60:.1f} min | "
            f"det={det_ok} (d={d_max:.1e}) | maha sel: " + " ".join(
                f"{r}={fold_res['pseudo_ood'][f'{r}_maha']['fold_mean']:.3f}"
                for r in REPS))
        del model
        torch.cuda.empty_cache()

    # ---- aggregate selection ----
    for r in REPS:
        for m in METRICS:
            k = f"{r}_{m}"
            fold_means = [f["pseudo_ood"][k]["fold_mean"]
                          for f in out["folds"]]
            all_c = [x for f in out["folds"]
                     for x in f["pseudo_ood"][k]["per_c"]]
            out["selection"][k] = {
                "mean_auroc_72": round(float(np.mean(all_c)), 4),
                "std_auroc_72": round(float(np.std(all_c)), 4),
                "fold_mean_avg": round(float(np.mean(fold_means)), 4),
                "worst_fold": round(float(np.min(fold_means)), 4),
                "per_fold": [round(x, 4) for x in fold_means]}

    # ---- decision (pre-defined rules) ----
    maha_rank = sorted(REPS,
                      key=lambda r: -out["selection"][f"{r}_maha"]
                      ["fold_mean_avg"])
    top2 = maha_rank[:2]
    third = None
    if (len(maha_rank) > 2 and
            out["selection"][f"{maha_rank[2]}_maha"]["fold_mean_avg"]
            >= out["selection"][f"{top2[1]}_maha"]["fold_mean_avg"] - BAND):
        third = maha_rank[2]
    candidates = top2 + ([third] if third else [])
    non_maha = {f"{r}_{m}": out["selection"][f"{r}_{m}"]["fold_mean_avg"]
                for r in REPS for m in ("knn", "cosine")}
    best_nm = max(non_maha.items(), key=lambda kv: kv[1])[0]
    out["decision"] = {
        "maha_rank_by_selection": maha_rank,
        "maha_selection_scores": {r: out["selection"][f"{r}_maha"]
                                  ["fold_mean_avg"] for r in REPS},
        "candidates": candidates,
        "third_included_by_band": third,
        "best_non_maha_for_record": {
            "combo": best_nm, "selection_score": non_maha[best_nm],
            "note": "knn/cosine have no covariance parameterization -> "
                    "not eligible for the Phase-2 covariance grid"},
    }

    path = os.path.join(HERE, "..", "results", "p2_selection.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    log(f"total {(time.time()-t_all)/60:.1f} min | saved "
        f"{os.path.abspath(path)}")
    log("SELECTION (pseudo-OOD valid AUROC, mean of 72):")
    for k, s in out["selection"].items():
        log(f"  {k:16s} {s['mean_auroc_72']:.4f}±{s['std_auroc_72']:.4f} "
            f"worst_fold={s['worst_fold']:.4f}")
    log(f"maha rank: {maha_rank} -> candidates {candidates}")


if __name__ == "__main__":
    main()