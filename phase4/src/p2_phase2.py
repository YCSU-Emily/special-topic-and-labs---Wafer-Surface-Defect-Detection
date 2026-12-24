#!/usr/bin/env python
"""
p2_phase2.py — Phase 4 P2 Phase 2: covariance x shrinkage grid on the
FULL 9-fold LOCO protocol, using the Phase-1 feature cache.

Grid (user-confirmed, 45 configurations = 3 x 3 x 5):
  representations : cls (128-d), penult (128-d), concat [cls;gap] (256-d)
  covariance     : shared      = Phase-3 pooled within-class cov,
                   Bessel denominator (N-C), + ridge 1e-4  (lambda=0
                   reproduces the Phase-3 formula EXACTLY)
                   class_wise = per-class within-class cov, Bessel
                   (N_c-1), + ridge 1e-4 each
                   global     = total cov around the global mean,
                   Bessel (N-1), + ridge 1e-4 (class means still per-class)
  shrinkage      : lambda in {0.0, 0.1, 0.3, 0.5, 0.7}, unified formula
                   Sigma_l = (1-l)*Sigma_base + l*(tr(Sigma_base)/D)*I
                   (applied per matrix; trace-preserving)
  Scoring        : min-class Mahalanobis with Sigma_l^{-1} (single-matrix
                   variants use the Phase-1 einsum path verbatim).

PROTOCOL & ORDERING GUARANTEE (structural test-blindness):
  PASS 1 (selection, VALID ONLY): pseudo-OOD mini-LOCO identical to
    p2_select.py — per fold, per known class c (8/fold): bank = train
    known minus c; fit this config's covariance on the 7-class bank;
    score known-class valid samples (c = unknown, rest = known);
    RE._auroc. 72 values per config (8c x 9folds). The selection
    decision (winner + tie rules below) is WRITTEN TO DISK AND LOCKED
    before any test metric is computed.
  PASS 2 (evaluation): only after the selection json exists — full
    train-bank fit per config, test scores, thresholds from valid
    known q=0.95, metrics (AUROC/AUPR/FPR95/TPR@FPR5) for ALL 45
    configs (the 45-config test table is the results-analysis
    requested by the user; it never feeds the selection decision).
  ANCHORS (abort on mismatch, evidence kept):
    A1: cls/shared/lambda=0 test scores vs Phase-1 cls_maha npz
        (max|delta| < 1e-6, per-fold AUROC delta < 1e-3) — same CPU
        float32 path as Phase 1 -> expected ~bit-identical.
    A2: cls/shared/lambda=0 selection per-fold scores vs
        p2_selection.json cls_maha (|delta| < 1e-4 per fold).
  PRE-DEFINED SELECTION RULES (fixed before computing):
    1. primary: highest mean pseudo-OOD valid AUROC (72 values)
    2. among configs within 0.001 of the best mean ("tied set"),
       highest worst-fold selection score
    3. then smallest lambda
    4. then covariance priority shared > class_wise > global
    5. then representation priority cls > penult > concat
    (CANONICAL implementation: tied set = configs with mean72 >=
    best_mean72 - 0.001; winner = argmax worst_fold within the tied
    set, then smallest lambda, then cov_rank, then rep_rank. NOTE:
    the first Phase-2 run (v1) used a single-stage sort key that did
    not faithfully implement rule 2; corrected by
    p2_phase2_decision_fix.py — selection data unchanged, test-blind.)

QUALITY CHECKS (per user requirement 3), recorded per fit:
  symmetry error max|S-S^T|, eigenvalues min/max, condition number
  (max over matrices), log-det, trace invariance tr(Sigma_l)=tr(base),
  shrinkage formula residual (two-lambda identity), singular/NaN/Inf
  flags. All 9 folds required complete.

Outputs (phase4/results/):
  p2_phase2_selection.json / .log   (pass 1 + locked decision)
  p2_phase2_results.json / .csv / .log
  p2_phase2_scores_{held}.npz       (raw test+valid scores, thresholds,
                                     labels — per fold, all 45 configs)
CPU float32 throughout (matches Phase-1 computation path exactly).
"""
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "phase3", "src"))
import p3_paths          # noqa: E402
import common            # noqa: E402
import research_eval as RE  # noqa: E402
from p2_phase1 import fpr95            # noqa: E402  Phase-3 convention
from p2_select import remap_excluding  # noqa: E402

DEVICE = common.get_device()
CLASSES = list(common.EXPECTED_CLASSES)
REPS2 = ("cls", "penult", "concat")
VARIANTS = ("shared", "class_wise", "global")
LAMS = (0.0, 0.1, 0.3, 0.5, 0.7)
MAHA_EPS = 1e-4
CONFIGS = [(r, v, l) for r in REPS2 for v in VARIANTS for l in LAMS]
COV_RANK = {"shared": 0, "class_wise": 1, "global": 2}
REP_RANK = {"cls": 0, "penult": 1, "concat": 2}
TIED_WINDOW = 0.001
A1_SCORE_TOL = 1e-6
A1_AUROC_TOL = 1e-3
A2_TOL = 1e-4
DIM = {"cls": 128, "penult": 128, "concat": 256}


def log(msg):
    print(f"[p2s2] {msg}", flush=True)


# ---------------- covariance machinery ----------------
def fit_cov_base(X, y, n_classes, variant):
    """Class means + base covariance matrices (pre-shrinkage).

    shared      : pooled within-class, Bessel (N-C)          [Phase-3]
    class_wise  : per-class within-class, Bessel (N_c-1)
    global      : total cov around global mean, Bessel (N-1)
    All get + MAHA_EPS*I ridge. Returns (means (C,D), Sigs list).
    """
    N, D = X.shape
    means = torch.stack([X[y == c].mean(0) for c in range(n_classes)])
    I = MAHA_EPS * torch.eye(D)
    if variant == "shared":
        Xc = X - means[y]
        Sig = (Xc.T @ Xc) / max(1, N - n_classes) + I
        return means, [Sig]
    if variant == "class_wise":
        Sigs = []
        for c in range(n_classes):
            Xc = X[y == c] - means[c]
            Sigs.append((Xc.T @ Xc) / max(1, Xc.shape[0] - 1) + I)
        return means, Sigs
    mu = X.mean(0)
    Xg = X - mu
    Sig = (Xg.T @ Xg) / max(1, N - 1) + I
    return means, [Sig]


def shrink_inv_stats(Sigs, lam, D):
    """Batched shrinkage + inverse + numeric stats for one config fit.

    Sigma_l = (1-lam)*S + lam*(tr(S)/D)*I   (trace preserving)
    Returns (Pinv (M,D,D), stats dict, S_l stack).
    """
    S = torch.stack(Sigs)                          # (M,D,D)
    M = S.shape[0]
    tr = S.diagonal(dim1=1, dim2=2).sum(-1)        # (M,)
    I = torch.eye(D)
    S_l = (1.0 - lam) * S + lam * (tr / D).view(M, 1, 1) * I
    sym = float((S - S.transpose(1, 2)).abs().max())
    tr_l = S_l.diagonal(dim1=1, dim2=2).sum(-1)
    ev = torch.linalg.eigvalsh(S_l)                 # (M,D)
    emin = ev.min(dim=-1).values
    emax = ev.max(dim=-1).values
    cond = emax / emin.clamp(min=1e-30)
    logdet = torch.log(ev.clamp(min=1e-30)).sum(-1)
    Pinv = torch.linalg.inv(S_l)                    # batched
    stats = {
        "n_matrices": M,
        "max_symmetry_error": sym,
        "min_eigenvalue": float(emin.min()),
        "max_eigenvalue": float(emax.max()),
        "max_condition_number": float(cond.max()),
        "mean_logdet": float(logdet.mean()),
        "trace_base": float(tr.sum()),
        "trace_shrunk": float(tr_l.sum()),
        "trace_invariance_error": float((tr_l - tr).abs().max()),
        "singular_matrices": int((emin <= 0).sum()),
        "nan_or_inf": bool(not torch.isfinite(S_l).all()),
    }
    return Pinv, stats, S_l


def maha_scores_v(feats, means, Pinv):
    """min-class Mahalanobis; single-matrix variants use the Phase-1
    einsum path verbatim (anchor bit-identity)."""
    d = feats.unsqueeze(1) - means.unsqueeze(0)      # (N,C,D)
    if Pinv.shape[0] == 1:
        m = torch.einsum("ncd,de,nce->nc", d, Pinv[0], d)
    else:
        m = torch.einsum("ncd,cde,nce->nc", d, Pinv, d)
    return m.min(dim=1).values


def formula_check(Sigs, D):
    """Shrinkage formula consistency: two-lambda identity residual
    (relative) + trace invariance, over the given base matrices."""
    I = torch.eye(D)
    worst_res, worst_tr = 0.0, 0.0
    l1, l2 = 0.1, 0.5
    for S in Sigs:
        tr = float(S.diagonal().sum())
        S1 = (1 - l1) * S + l1 * (tr / D) * I
        S2 = (1 - l2) * S + l2 * (tr / D) * I
        expected = S1 + (l2 - l1) * ((tr / D) * I - S)
        scale = max(1.0, float(S2.abs().max()))
        worst_res = max(worst_res, float((S2 - expected).abs().max()) / scale)
        worst_tr = max(worst_tr, abs(float(S2.diagonal().sum()) - tr))
    return worst_res, worst_tr


# ---------------- fold loading (feature cache) ----------------
def load_fold(held):
    z = np.load(os.path.join(HERE, "..", "results", f"p2_feats_{held}.npz"))
    keep = [str(s) for s in z["keep_classes"]]
    held_idx = int(z["held_idx"])
    tr_y9, va_y9, te_y9 = z["train_y9"], z["valid_y9"], z["test_y9"]
    tr_mask = tr_y9 != held_idx
    va_mask = va_y9 != held_idx
    tr_y = np.array([keep.index(CLASSES[i]) for i in tr_y9[tr_mask]])
    va_y = np.array([keep.index(CLASSES[i]) for i in va_y9[va_mask]])
    out = {"keep": keep, "held_idx": held_idx,
           "tr_y": tr_y, "va_y": va_y, "te_y9": te_y9,
           "va_y9": va_y9}
    for split in ("train", "valid", "test"):
        y9 = {"train": tr_y9, "valid": va_y9, "test": te_y9}[split]
        mask = np.ones(len(y9), dtype=bool)
        if split == "train":
            mask = tr_mask
        elif split == "valid":
            mask = va_mask
        for r in REPS2:
            arr = torch.as_tensor(z[f"{split}_{r}"], dtype=torch.float32)
            out[f"{split}_{r}"] = arr[mask] if split != "test" else arr
    return out


def main():
    common.set_seed(42)
    log(f"env: torch={torch.__version__} cuda={torch.version.cuda} "
        f"gpu={torch.cuda.get_device_name(0)} seed=42 "
        f"scoring=CPU float32 (Phase-1 path)")
    assert len(CONFIGS) == 45, f"grid size {len(CONFIGS)} != 45"
    results_dir = os.path.join(HERE, "..", "results")

    # ================= PASS 1: selection (VALID ONLY) =================
    log("PASS 1: pseudo-OOD valid selection, 45 configs x 9 folds x 8c")
    sel_detail = {}          # held -> cfgkey -> {per_c, fold_mean, worst_c}
    for held in CLASSES:
        t0 = time.time()
        fd = load_fold(held)
        fold_sel = {}
        for r in REPS2:
            Xtr, ytr = fd[f"train_{r}"], fd["tr_y"]
            Xva = fd[f"valid_{r}"]
            for v in VARIANTS:
                # base fits per pseudo-held class c (7-class banks)
                bases = []
                for c in range(8):
                    bmask = ytr != c
                    bases.append(fit_cov_base(Xtr[bmask],
                                              remap_excluding(ytr[bmask], c),
                                              7, v))
                for lam in LAMS:
                    per_c = []
                    for c in range(8):
                        means, Sigs = bases[c]
                        Pinv, _st, _Sl = shrink_inv_stats(Sigs, lam,
                                                          DIM[r])
                        s = maha_scores_v(Xva, means,
                                          Pinv).numpy()
                        unk = (fd["va_y"] == c).astype(int)
                        per_c.append(float(RE._auroc(s, unk)))
                    fold_sel.setdefault(f"{r}|{v}|{lam}",
                                         {"per_c": [], "fold_mean": 0.0,
                                          "worst_c": 0.0})
                    fold_sel[f"{r}|{v}|{lam}"]["per_c"] = [
                        round(x, 6) for x in per_c]
                    fold_sel[f"{r}|{v}|{lam}"]["fold_mean"] = round(
                        float(np.mean(per_c)), 6)
                    fold_sel[f"{r}|{v}|{lam}"]["worst_c"] = round(
                        float(np.min(per_c)), 6)
        sel_detail[held] = fold_sel
        log(f"[{held}] selection done ({(time.time()-t0)/60:.1f} min) | "
            f"cls|shared|0.0={fold_sel['cls|shared|0.0']['fold_mean']:.4f} "
            f"concat|shared|0.0={fold_sel['concat|shared|0.0']['fold_mean']:.4f}")

    # ---- A2 anchor: vs p2_selection.json cls_maha ----
    p2sel = json.load(open(os.path.join(results_dir, "p2_selection.json")))
    p2sel_cls = {f["held_out"]: f["pseudo_ood"]["cls_maha"]["fold_mean"]
                 for f in p2sel["folds"]}
    a2 = {}
    a2_ok = True
    for held in CLASSES:
        d = abs(sel_detail[held]["cls|shared|0.0"]["fold_mean"]
                - p2sel_cls[held])
        a2[held] = d
        if d >= A2_TOL:
            a2_ok = False
    log(f"A2 anchor (cls|shared|0.0 selection vs p2_selection cls_maha): "
        f"max|d|={max(a2.values()):.2e} pass={a2_ok}")
    if not a2_ok:
        with open(os.path.join(results_dir,
                               "p2_phase2_A2_failed.json"), "w") as f:
            json.dump({"a2": a2, "detail": sel_detail}, f, indent=2)
        sys.exit(1)

    # ---- aggregate selection + locked decision (PRE-DEFINED rules) ----
    # CANONICAL two-stage rules (docstring rules 1-5). NOTE: the first
    # Phase-2 run (v1) used a single-stage sort key (-mean72,
    # -worst_fold, ...) that did not faithfully implement rule 2; the
    # decision was re-derived canonically by
    # p2_phase2_decision_fix.py (selection data unchanged, test-blind).
    sel_table = {}
    for cfg in CONFIGS:
        k = f"{cfg[0]}|{cfg[1]}|{cfg[2]}"
        fold_means = [sel_detail[h][k]["fold_mean"] for h in CLASSES]
        all_c = [x for h in CLASSES for x in sel_detail[h][k]["per_c"]]
        sel_table[k] = {
            "mean72": round(float(np.mean(all_c)), 6),
            "std72": round(float(np.std(all_c)), 6),
            "fold_mean_avg": round(float(np.mean(fold_means)), 6),
            "worst_fold": round(float(np.min(fold_means)), 6),
            "per_fold": [round(x, 6) for x in fold_means]}
    best_mean = max(sel_table[f"{c[0]}|{c[1]}|{c[2]}"]["mean72"]
                    for c in CONFIGS)
    tied = [c for c in CONFIGS
            if sel_table[f"{c[0]}|{c[1]}|{c[2]}"]["mean72"]
            >= best_mean - TIED_WINDOW]
    order_tied = sorted(tied, key=lambda c: (-sel_table[f"{c[0]}|{c[1]}|{c[2]}"]["worst_fold"],
                                             c[2], COV_RANK[c[1]],
                                             REP_RANK[c[0]]))
    winner = order_tied[0]
    wk = f"{winner[0]}|{winner[1]}|{winner[2]}"
    rank_top10 = [f"{c[0]}|{c[1]}|{c[2]}" for c in sorted(
        CONFIGS, key=lambda c: -sel_table[f"{c[0]}|{c[1]}|{c[2]}"]["mean72"])][:10]
    decision = {
        "version": 2,
        "rule_basis": "docstring numbered rules 1-5 (two-stage tied-set), "
                      "applied mechanically to the valid-only selection "
                      "table",
        "winner": {"rep": winner[0], "covariance": winner[1],
                   "lambda": winner[2]},
        "winner_selection": sel_table[wk],
        "tied_set_within_0.001": [f"{c[0]}|{c[1]}|{c[2]}" for c in tied],
        "tied_set_size": len(tied),
        "best_mean72": best_mean,
        "rank_top10_by_mean72_analysis_only": rank_top10,
        "rules": "rule1 best mean72 -> rule2 highest worst_fold within "
                 "tied set -> rule3 smallest lambda -> rule4 shared > "
                 "class_wise > global -> rule5 cls > penult > concat",
        "test_used_for_selection": False,
    }
    sel_path = os.path.join(results_dir, "p2_phase2_selection.json")
    with open(sel_path, "w") as f:
        json.dump({"grid": {"reps": list(REPS2), "variants": list(VARIANTS),
                            "lambdas": list(LAMS), "n_configs": 45},
                   "protocol": "pseudo-OOD valid mini-LOCO (p2_select-identical)"
                               ", zero test usage",
                   "formulas": {
                       "shared": "pooled within-class, Bessel (N-C), +1e-4 I",
                       "class_wise": "per-class within-class, Bessel (N_c-1), "
                                     "+1e-4 I each",
                       "global": "total cov around global mean, Bessel (N-1), "
                                 "+1e-4 I (class means per-class)",
                       "shrinkage": "Sigma_l=(1-l)Sigma_base+l*(tr(Sigma_base)/D)*I"
                                    " (trace preserving, per matrix)"},
                   "anchors": {"A2_max_abs_delta": max(a2.values()),
                               "A2_pass": a2_ok},
                   "selection_table": sel_table, "detail_per_fold": sel_detail,
                   "decision": decision}, f, indent=2, ensure_ascii=False)
    log(f"SELECTION LOCKED -> {os.path.abspath(sel_path)}")
    log(f"  winner: {wk}  mean72={sel_table[wk]['mean72']:.4f} "
        f"worst_fold={sel_table[wk]['worst_fold']:.4f} tied={len(tied)}")
    log("  top10: " + ", ".join(decision["rank_top10"]))

    # ================= PASS 2: evaluation (after lock) =================
    log("PASS 2: test evaluation of all 45 configs (selection already locked)")
    results = {"grid": {"reps": list(REPS2), "variants": list(VARIANTS),
                        "lambdas": list(LAMS)},
               "n_configs": 45,
               "formulas": json.load(open(sel_path))["formulas"],
               "protocol": "full 9-fold LOCO; fold models reused (no "
                           "retraining); thresholds valid-known q=0.95; "
                           "selection locked from valid pseudo-OOD before "
                           "test computation; feature cache reused",
               "winner_locked": decision["winner"],
               "anchors": {}, "folds": [], "aggregate": {}}
    a1_all = {}
    for held in CLASSES:
        t0 = time.time()
        fd = load_fold(held)
        unknown = (fd["te_y9"] == fd["held_idx"]).astype(int)
        known_mask = unknown == 0
        p1z = np.load(os.path.join(results_dir,
                                   f"p2_phase1_scores_{held}.npz"))
        known_acc = float(p1z["known_acc"])
        fold = {"held_out": held, "n_known_test": int(known_mask.sum()),
                "n_unknown_test": int(unknown.sum()),
                "known_class_accuracy": round(known_acc, 4),
                "minutes": round((time.time() - t0) / 60, 2),
                "configs": {}, "covstats": {}, "formula_checks": {}}
        score_dump = {"y_test": fd["te_y9"], "y_valid": fd["va_y9"],
                      "held_idx": fd["held_idx"], "known_acc": known_acc}
        a1_dmax, a1_dau = 0.0, 0.0
        for (r, v, lam) in CONFIGS:
            Xtr, ytr = fd[f"train_{r}"], fd["tr_y"]
            means, Sigs = fit_cov_base(Xtr, ytr, len(fd["keep"]), v)
            D = DIM[r]
            # formula consistency on base matrices (per rep/variant/fold)
            fkey = f"{r}|{v}"
            if fkey not in fold["formula_checks"]:
                res, tr_err = formula_check(Sigs, D)
                fold["formula_checks"][fkey] = {
                    "two_lambda_identity_rel_residual": res,
                    "trace_invariance_max_abs_err": tr_err}
            Pinv, stats, _Sl = shrink_inv_stats(Sigs, lam, D)
            ck = f"{r}|{v}|{lam}"
            fold["covstats"][ck] = stats
            te_s = maha_scores_v(fd[f"test_{r}"], means, Pinv).numpy()
            va_s = maha_scores_v(fd[f"valid_{r}"], means, Pinv).numpy()
            thr = float(np.quantile(va_s, 0.95))
            au = float(RE._auroc(te_s, unknown))
            aupr = float(average_precision_score(unknown, te_s))
            fp95 = fpr95(te_s, unknown)
            tpr = float((te_s[~known_mask] > thr).mean())
            fold["configs"][ck] = {
                "auroc": round(au, 6), "aupr": round(aupr, 6),
                "fpr95": round(fp95, 6), "tpr_at_fpr5": round(tpr, 6),
                "thr_valid": round(thr, 6),
                "dist_known_mean": round(float(te_s[known_mask].mean()), 4),
                "dist_unknown_mean": round(float(te_s[~known_mask].mean()), 4)}
            score_dump[f"test_{ck}"] = te_s.astype(np.float32)
            score_dump[f"valid_{ck}"] = va_s.astype(np.float32)
            score_dump[f"thr_{ck}"] = np.array([thr], dtype=np.float32)
            # A1 anchor: cls|shared|0.0 vs Phase-1 cls_maha npz
            if (r, v, lam) == ("cls", "shared", 0.0):
                d = float(np.abs(te_s - p1z["cls_maha_test"]).max())
                dau = abs(au - float(RE._auroc(p1z["cls_maha_test"],
                                               unknown)))
                a1_dmax, a1_dau = d, dau
        a1_all[held] = {"max_score_delta": a1_dmax, "auroc_delta": a1_dau,
                        "pass": bool(a1_dmax < A1_SCORE_TOL
                                      and a1_dau < A1_AUROC_TOL)}
        if not a1_all[held]["pass"]:
            log(f"!! A1 ANCHOR FAILED for {held}: max|d|={a1_dmax:.2e} "
                f"dAUROC={a1_dau:.2e} — aborting, evidence kept")
            results["anchors"] = a1_all
            with open(os.path.join(results_dir,
                                   "p2_phase2_A1_failed.json"), "w") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            sys.exit(1)
        fold["self_check_A1"] = a1_all[held]
        results["folds"].append(fold)
        np.savez(os.path.join(results_dir,
                              f"p2_phase2_scores_{held}.npz"), **score_dump)
        results["anchors"]["A1_" + held] = a1_all[held]
        wk_metrics = fold["configs"][wk]
        log(f"[{held}] done ({(time.time()-t0)/60:.1f} min) | A1 d={a1_dmax:.1e}"
            f" | winner {wk}: AUROC={wk_metrics['auroc']:.4f} "
            f"FPR95={wk_metrics['fpr95']:.4f} TPR@FPR5={wk_metrics['tpr_at_fpr5']:.4f}")

    # ---- aggregate ----
    agg = {}
    for cfg in CONFIGS:
        k = f"{cfg[0]}|{cfg[1]}|{cfg[2]}"
        per = {m: [f["configs"][k][m] for f in results["folds"]]
               for m in ("auroc", "aupr", "fpr95", "tpr_at_fpr5")}
        agg[k] = {
            "auroc_mean": round(float(np.mean(per["auroc"])), 4),
            "auroc_std": round(float(np.std(per["auroc"])), 4),
            "auroc_worst_fold": round(float(np.min(per["auroc"])), 4),
            "auroc_per_fold": per["auroc"],
            "aupr_mean": round(float(np.mean(per["aupr"])), 4),
            "fpr95_mean": round(float(np.mean(per["fpr95"])), 4),
            "tpr_at_fpr5_mean": round(float(np.mean(per["tpr_at_fpr5"])), 4),
            "tpr_per_fold": per["tpr_at_fpr5"],
            "tpr_per_class": {f["held_out"]: f["configs"][k]["tpr_at_fpr5"]
                               for f in results["folds"]},
            "selection_mean72": sel_table[k]["mean72"],
            "is_winner": bool(k == wk),
        }
    results["aggregate"] = agg

    # marginal effects (covariance / lambda / rep) on selection + test
    groups = {"covariance": {v: [] for v in VARIANTS},
              "lambda": {str(l): [] for l in LAMS},
              "rep": {r: [] for r in REPS2}}
    for cfg in CONFIGS:
        groups["covariance"][cfg[1]].append(cfg)
        groups["lambda"][str(cfg[2])].append(cfg)
        groups["rep"][cfg[0]].append(cfg)
    marg = {}
    for gname, g in groups.items():
        marg[gname] = {}
        for name, cfgs in g.items():
            marg[gname][name] = {
                "sel_mean72_avg": round(float(np.mean(
                    [sel_table[f"{c[0]}|{c[1]}|{c[2]}"]["mean72"]
                     for c in cfgs])), 4),
                "test_auroc_avg": round(float(np.mean(
                    [agg[f"{c[0]}|{c[1]}|{c[2]}"]["auroc_mean"]
                     for c in cfgs])), 4),
                "n_configs": len(cfgs)}
    marg["_note"] = ("group means over the grid; not adjusted for other "
                     "factors; test column is analysis-only (selection "
                     "was valid-only)")
    results["marginal_effects"] = marg

    # difficult-class analysis (Edge-Ring / Edge-Loc / Normal)
    hard = ["Edge-Ring", "Edge-Loc", "Normal"]
    diff = {}
    for r in REPS2:
        per_cfg = {}
        for cfg in CONFIGS:
            if cfg[0] != r:
                continue
            k = f"{cfg[0]}|{cfg[1]}|{cfg[2]}"
            tprc = agg[k]["tpr_per_class"]
            per_cfg[k] = {"hard_mean": round(float(np.mean([tprc[h] for h in hard])), 4),
                          "other6_mean": round(float(np.mean([tprc[c] for c in CLASSES if c not in hard])), 4),
                          "sel_mean72": sel_table[k]["mean72"]}
        diff[r] = per_cfg
    results["difficult_class_analysis"] = {
        "hard_classes": hard,
        "by_rep": diff,
        "winner_detail": {h: agg[wk]["tpr_per_class"][h] for h in hard}}
    results["comparison_anchors"] = {
        "phase3_cls_maha_shared_lam0": 0.8798,
        "phase1_concat_maha": 0.9063,
        "winner_test_auroc_mean": agg[wk]["auroc_mean"],
        "note": "anchors are Phase-1/3 headline test AUROCs; the winner was "
                "selected on valid pseudo-OOD ONLY and locked before these "
                "numbers were computed"}

    out = os.path.join(results_dir, "p2_phase2_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    import csv as csvmod
    csv_path = os.path.join(results_dir, "p2_phase2_results.csv")
    with open(csv_path, "w", newline="") as f:
        w = csvmod.writer(f)
        w.writerow(["held_out", "rep", "cov", "lam", "auroc", "aupr", "fpr95",
                    "tpr_at_fpr5", "thr_valid", "known_acc", "sel_mean72",
                    "is_winner", "A1_pass"])
        for fd in results["folds"]:
            for cfg in CONFIGS:
                k = f"{cfg[0]}|{cfg[1]}|{cfg[2]}"
                cm = fd["configs"][k]
                w.writerow([fd["held_out"], cfg[0], cfg[1], cfg[2],
                            cm["auroc"], cm["aupr"], cm["fpr95"],
                            cm["tpr_at_fpr5"], cm["thr_valid"],
                            fd["known_class_accuracy"],
                            sel_table[k]["mean72"], k == wk,
                            fd["self_check_A1"]["pass"]])
    log(f"saved {os.path.abspath(out)} and {csv_path}")
    log("WINNER (locked pre-test): " + wk)
    log("TOP 10 by test AUROC mean (ANALYSIS ONLY — selection was valid-only):")
    top_test = sorted(CONFIGS,
                      key=lambda c: -agg[f"{c[0]}|{c[1]}|{c[2]}"]["auroc_mean"])
    for cfg in top_test[:10]:
        k = f"{cfg[0]}|{cfg[1]}|{cfg[2]}"
        log(f"  {k:24s} test AUROC={agg[k]['auroc_mean']:.4f}"
            f"±{agg[k]['auroc_std']:.4f} sel={sel_table[k]['mean72']:.4f}"
            + (" <== WINNER" if k == wk else ""))


if __name__ == "__main__":
    main()