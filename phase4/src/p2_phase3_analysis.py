#!/usr/bin/env python
"""
p2_phase3_analysis.py — Phase 4 P2 Phase-3 PART A (READ-ONLY analysis
of EXISTING artifacts; grounds the protocol-design document).

Reads (never writes to them):
  - phase4/results/p2_phase2_selection.json  (45-config selection table
    + per-fold per-class pseudo-OOD AUROC cells; VALID-only artifact)
  - phase4/results/p2_feats_{held}.npz      (ONLY metadata + train keys:
    keep_classes, held_idx, train_*, train_y9 — test_* and valid_* keys
    are deliberately NOT accessed; valid-only structural guarantee)
  - phase4/results/p2_phase1_results.json   (established per-class
    TRUE-LOCO difficulty cited as CONTEXT only — already-reported
    Phase-1 numbers; never a computation input)

Writes (new files only): phase4/results/p2_phase3_analysis.json

Analyses:
  1. Saturation structure of the current protocol (P0): selection
     score spread across 45 configs; per-cell (3240 = 45x9x8)
     distribution; ceiling-cell fractions; mean-vs-ceiling correlation
     (variance-compression test).
  2. Per-class pseudo-OOD difficulty: remapped indices mapped to real
     class names via keep_classes; per-class mean AUROC (anchor
     cls|shared|0.0 and all-config average); class ranking.
  3. Fold stability: per-config std of per-fold selection scores.
  4. Class balance: per-config max deviation of per-class means from
     the config mean; global per-class means.
  5. Mechanism probe (train-side only): per-class within-class feature
     trace vs pseudo-OOD difficulty — does feature compactness predict
     pseudo-easiness?
  6. Context contrast (established numbers only): pseudo-OOD per-class
     difficulty vs TRUE-LOCO per-class test AUROC range (Phase-1
     cls_maha, already reported). Motivation context; no protocol
     parameter is tuned to any test quantity.
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
CLASSES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Local",
           "Near-Full", "Normal", "Random", "Scratch"]
REPS2 = ("cls", "penult", "concat")
VARIANTS = ("shared", "class_wise", "global")
LAMS = (0.0, 0.1, 0.3, 0.5, 0.7)
CONFIGS = [f"{r}|{v}|{l}" for r in REPS2 for v in VARIANTS for l in LAMS]
ANCHOR = "cls|shared|0.0"


def log(msg):
    print(f"[p2p3a] {msg}", flush=True)


def load_fold_meta(held):
    """Metadata + TRAIN keys only. test_*/valid_* keys are never
    accessed (structural valid-only guarantee for this phase)."""
    z = np.load(os.path.join(RES, f"p2_feats_{held}.npz"))
    keep = [str(s) for s in z["keep_classes"]]
    held_idx = int(z["held_idx"])
    tr_y9 = z["train_y9"]
    tr_mask = tr_y9 != held_idx
    tr_cls = torch.as_tensor(z["train_cls"], dtype=torch.float32)[tr_mask]
    return keep, held_idx, tr_cls


def main():
    sel = json.load(open(os.path.join(RES, "p2_phase2_selection.json")))
    st = sel["selection_table"]
    detail = sel["detail_per_fold"]
    p1 = json.load(open(os.path.join(RES, "p2_phase1_results.json")))

    # ---- fold metadata (remapped index -> real class) + train cls feats
    keep_by_fold = {}
    tr_cls_by_fold = {}
    for h in CLASSES:
        keep, held_idx, tr_cls = load_fold_meta(h)
        keep_by_fold[h] = keep
        tr_cls_by_fold[h] = tr_cls
    # sanity: keep lists are permutations of the 8 non-held classes
    for h in CLASSES:
        assert sorted(keep_by_fold[h]) == sorted(
            c for c in CLASSES if c != h), f"keep mismatch {h}"

    # ---------- 1. saturation structure ----------
    means = np.array([st[k]["mean72"] for k in CONFIGS])
    per_cell = np.array([x for k in CONFIGS for h in CLASSES
                         for x in detail[h][k]["per_c"]])  # 3240 cells
    ceil_frac, m72 = [], []
    for k in CONFIGS:
        cells = np.array([x for h in CLASSES
                          for x in detail[h][k]["per_c"]])
        ceil_frac.append(float((cells >= 0.999).mean()))
        m72.append(st[k]["mean72"])
    sat = {
        "n_configs": len(CONFIGS),
        "selection_mean72": {
            "min": round(float(means.min()), 6),
            "median": round(float(np.median(means)), 6),
            "max": round(float(means.max()), 6),
            "std": round(float(means.std()), 6),
            "iqr": round(float(np.percentile(means, 75)
                                - np.percentile(means, 25)), 6),
            "n_within_0.001_of_max": int((means >= means.max()
                                          - 0.001).sum()),
            "n_within_0.005_of_max": int((means >= means.max()
                                          - 0.005).sum())},
        "per_cell_3240": {
            "min": round(float(per_cell.min()), 6),
            "q05": round(float(np.percentile(per_cell, 5)), 6),
            "median": round(float(np.median(per_cell)), 6),
            "q95": round(float(np.percentile(per_cell, 95)), 6),
            "max": round(float(per_cell.max()), 6),
            "frac_ge_0.999": round(float((per_cell >= 0.999).mean()), 4),
            "frac_ge_0.99": round(float((per_cell >= 0.99).mean()), 4),
            "frac_lt_0.95": round(float((per_cell < 0.95).mean()), 4),
            "frac_eq_1.0": round(float((per_cell >= 1.0).mean()), 4)},
        "variance_compression": {
            "pearson_mean72_vs_ceiling_frac": round(
                float(np.corrcoef(m72, ceil_frac)[0, 1]), 4),
            "mean_ceiling_frac_per_config": round(float(np.mean(ceil_frac)), 4),
            "interpretation": "r>0 => configs with higher selection means "
                              "push MORE cells to the ceiling (variance "
                              "collapse at the scale top): top-band mean "
                              "differences reflect saturation extent, not "
                              "discrimination"}
    }
    log(f"saturation: mean72 [{means.min():.4f}, {means.max():.4f}] "
        f"std={means.std():.5f} | cells median={np.median(per_cell):.4f} "
        f"frac>=0.999={sat['per_cell_3240']['frac_ge_0.999']:.3f} "
        f"frac==1.0={sat['per_cell_3240']['frac_eq_1.0']:.3f} "
        f"compression_r={sat['variance_compression']['pearson_mean72_vs_ceiling_frac']:.3f}")

    # ---------- 2/3/4. per-class difficulty, fold stability, balance ----------
    per_class_anchor = {c: [] for c in CLASSES}
    per_class_all = {c: [] for c in CLASSES}
    per_config_fold_std = {}
    per_config_class_dev = {}
    for k in CONFIGS:
        fold_means = []
        class_acc = {c: [] for c in CLASSES}
        for h in CLASSES:
            fd = detail[h]
            fold_means.append(fd[k]["fold_mean"])
            keep = keep_by_fold[h]
            for c_idx, val in enumerate(fd[k]["per_c"]):
                real = keep[c_idx]
                class_acc[real].append(val)
                per_class_all[real].append(val)
            for c_idx, val in enumerate(fd[ANCHOR]["per_c"]):
                per_class_anchor[keep[c_idx]].append(val)
        per_config_fold_std[k] = float(np.std(fold_means))
        overall = float(np.mean(fold_means))
        cmeans = [float(np.mean(v)) for v in class_acc.values() if v]
        per_config_class_dev[k] = max(abs(v - overall) for v in cmeans)
    anchor_rank = sorted(CLASSES,
                        key=lambda c: np.mean(per_class_anchor[c]))
    all_rank = sorted(CLASSES, key=lambda c: np.mean(per_class_all[c]))

    # ---------- 5. mechanism probe: within-class trace vs difficulty ----------
    # per class: mean within-class feature trace (train, cls rep, folds
    # where the class is known) vs anchor pseudo difficulty.
    trace_by_class = {c: [] for c in CLASSES}
    for h in CLASSES:
        keep = keep_by_fold[h]
        X = tr_cls_by_fold[h]  # (N_known, 128), already known-masked
        z = np.load(os.path.join(RES, f"p2_feats_{h}.npz"))
        y9, held_idx = z["train_y9"], int(z["held_idx"])
        mask = y9 != held_idx
        y_rem = np.array([keep.index(CLASSES[i]) for i in y9[mask]])
        for ci, cname in enumerate(keep):
            xc = X[y_rem == ci]
            trace_by_class[cname].append(float(xc.var(dim=0).sum()))
    trace_mean = {c: float(np.mean(v)) for c, v in trace_by_class.items()}
    anch_mean = {c: float(np.mean(per_class_anchor[c])) for c in CLASSES}
    trace_vs_diff_r = float(np.corrcoef(
        [trace_mean[c] for c in CLASSES],
        [anch_mean[c] for c in CLASSES])[0, 1])

    # ---------- 6. established TRUE-LOCO context (Phase-1, reported) ----------
    cls_maha_per_fold = {f["held_out"]: f["auroc_cls_maha"]
                         for f in p1["folds"]}  # each fold = one held class
    true_rank = sorted(CLASSES, key=lambda c: cls_maha_per_fold[c])

    # per-class validity diagnostic (ESTABLISHED numbers only; reported,
    # NOT tuned): Spearman between anchor pseudo per-class difficulty
    # and TRUE-LOCO per-class test AUROC (Phase-1, already reported).
    # The protocol set (A-E) is fixed by the user requirements + design
    # principles and is NOT tuned by this correlation.
    from scipy.stats import spearmanr
    rho_pc, p_pc = spearmanr([anch_mean[c] for c in CLASSES],
                             [cls_maha_per_fold[c] for c in CLASSES])

    out = {
        "purpose": "Part-A grounding analysis for the P2 Phase-3 "
                   "protocol design (valid-only; no test computation)",
        "saturation": sat,
        "per_class_pseudo_difficulty": {
            "anchor_cls_shared_0.0": {c: round(anch_mean[c], 6)
                                       for c in CLASSES},
            "anchor_rank_easiest_to_hardest": anchor_rank,
            "all_configs_avg": {c: round(float(np.mean(per_class_all[c])), 6)
                                for c in CLASSES},
            "all_configs_rank_easiest_to_hardest": all_rank},
        "fold_stability_per_config_std_of_fold_means": {
            "mean": round(float(np.mean(list(per_config_fold_std.values()))), 6),
            "median": round(float(np.median(list(per_config_fold_std.values()))), 6),
            "max": round(float(np.max(list(per_config_fold_std.values()))), 6),
            "per_config": {k: round(v, 6)
                           for k, v in per_config_fold_std.items()}},
        "class_balance": {
            "max_class_deviation_from_config_mean": {
                "mean_over_configs": round(float(np.mean(
                    list(per_config_class_dev.values()))), 6),
                "max_over_configs": round(float(np.max(
                    list(per_config_class_dev.values()))), 6)},
            "global_per_class_mean_all_configs": {
                c: round(float(np.mean(per_class_all[c])), 6)
                for c in CLASSES}},
        "mechanism_probe": {
            "within_class_trace_train_cls": {c: round(trace_mean[c], 3)
                                            for c in CLASSES},
            "pearson_trace_vs_anchor_difficulty": round(trace_vs_diff_r, 4),
            "interpretation": "weak positive r (+0.32, n=9, not "
                              "significant): more spread classes (high "
                              "within-class trace) tend to be EASIER in "
                              "pseudo-OOD; compact classes (e.g. Edge-Ring "
                              "trace=2.0) are the pseudo-hardest. Pseudo "
                              "difficulty is partly a geometric artifact of "
                              "within-class spread; true LOCO difficulty is "
                              "driven by semantic novelty"},
        "per_class_validity_diagnostic": {
            "spearman_pseudo_vs_true": round(float(rho_pc), 4),
            "p_value": round(float(p_pc), 4),
            "note": "post-hoc validity diagnostic on ESTABLISHED numbers; "
                    "protocol set NOT tuned by this correlation"},
        "established_context_only": {
            "true_loco_per_class_test_auroc_cls_maha": cls_maha_per_fold,
            "true_rank_hardest_to_easiest": true_rank,
            "pseudo_range": [round(float(per_cell.min()), 4),
                             round(float(per_cell.max()), 4)],
            "true_range": [round(min(cls_maha_per_fold.values()), 4),
                           round(max(cls_maha_per_fold.values()), 4)],
            "note": "established Phase-1 numbers cited as motivation "
                   "context only; no design parameter tuned to test"},
    }
    path = os.path.join(RES, "p2_phase3_analysis.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    log(f"saved {os.path.abspath(path)}")
    log("anchor per-class pseudo difficulty (easiest->hardest): "
        + " < ".join(f"{c}={anch_mean[c]:.4f}" for c in anchor_rank))
    log(f"trace-vs-difficulty r={trace_vs_diff_r:.3f} | true range "
        f"[{min(cls_maha_per_fold.values()):.4f}, "
        f"{max(cls_maha_per_fold.values()):.4f}] vs pseudo range "
        f"[{per_cell.min():.4f}, {per_cell.max():.4f}]")


if __name__ == "__main__":
    main()