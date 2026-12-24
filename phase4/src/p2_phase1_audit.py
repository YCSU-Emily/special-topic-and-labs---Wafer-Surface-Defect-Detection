#!/usr/bin/env python
"""
p2_phase1_audit.py — Phase 4 P2 Phase-1 result audit (user requirements
2-5). Runs AFTER p2_phase1.py completes; verifies, from the saved raw
artifacts (not memory):

  A. SELF-CHECK: cls+maha per-fold AUROC vs Phase-3 openset_loco_v3
     values (tolerance = p2_phase1.SELF_CHECK_TOL = 2e-3 per fold);
     9-fold mean vs the 0.8798 headline.
  B. Parity: known_class_accuracy per fold vs Phase-3 JSON.
  C. Completeness: every fold x rep x metric has auroc/aupr/fpr95/
     tpr_at_fpr5/thr_valid; no NaN/inf; rates in [0,1].
  D. Raw scores: all 9 npz present, keys complete, shapes correct
     (test 702 / valid-known 624), no NaN/inf.
  E. Threshold provenance (rule: valid-known ONLY): recompute
     quantile(valid_scores, 0.95) from npz and compare to the stored
     thr_valid; recompute TPR@FPR5 with that threshold and compare.
  F. End-to-end reproduction: AUROC (RE._auroc), AUPR, FPR95 recomputed
     from the npz raw test scores must match the stored values.
  G. Counts: n_known_test + n_unknown_test == 702 per fold.

Writes phase4/results/p2_phase1_audit.json; exits nonzero on any FAIL.
Phase 1-3 read-only.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "phase3", "src"))
import p3_paths          # noqa: E402
import research_eval as RE  # noqa: E402
from p2_phase1 import REPS, METRICS, SELF_CHECK_TOL, fpr95  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

RES = os.path.join(HERE, "..", "results")
CLASSES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Local",
           "Near-Full", "Normal", "Random", "Scratch"]

fails = []
notes = []


def check(name, ok, detail=""):
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {name} {detail}", flush=True)
    if not ok:
        fails.append(f"{name}: {detail}")


def main():
    res = json.load(open(os.path.join(RES, "p2_phase1_results.json")))
    p3 = json.load(open(os.path.join(p3_paths.P3_RESULTS,
                                     "openset_loco_v3.json")))
    p3_folds = {f["held_out"]: f for f in p3["folds"]}
    folds = {f["held_out"]: f for f in res["folds"]}

    # ---- A. self-check cls+maha vs Phase 3 ----
    print("=== A. SELF-CHECK cls+maha (tol per fold = "
          f"{SELF_CHECK_TOL}) ===", flush=True)
    diffs, mine, theirs = [], [], []
    for held in CLASSES:
        f = folds[held]
        p3_au = p3_folds[held]["auroc_maha"]
        my_au = f["auroc_cls_maha"]
        d = abs(my_au - p3_au)
        diffs.append(d)
        mine.append(my_au)
        theirs.append(p3_au)
        check(f"selfcheck[{held}]", d <= SELF_CHECK_TOL,
              f"p3={p3_au:.4f} p2={my_au:.4f} |d|={d:.4f}")
        sc = f["self_check_cls_maha"]
        check(f"selfcheck_flag[{held}]", sc["pass"] is True,
              f"stored pass={sc['pass']}")
    mean_mine, mean_p3 = float(np.mean(mine)), float(np.mean(theirs))
    check("selfcheck_mean_vs_0.8798", abs(mean_mine - 0.8798) <= 5e-4,
          f"p2_mean={mean_mine:.4f} p3_mean={mean_p3:.4f} "
          f"(headline 0.8798)")
    notes.append(f"cls+maha 9-fold mean: p2={mean_mine:.4f} "
                 f"p3={mean_p3:.4f}; max per-fold |d|={max(diffs):.4f}")

    # ---- B. known-class accuracy parity ----
    print("=== B. known_acc parity vs Phase 3 ===", flush=True)
    for held in CLASSES:
        a, b = folds[held]["known_class_accuracy"], \
            p3_folds[held]["known_class_accuracy"]
        check(f"known_acc[{held}]", abs(a - b) <= 1e-4,
              f"p3={b:.4f} p2={a:.4f}")

    # ---- C. completeness / NaN / range ----
    print("=== C. completeness / NaN / range ===", flush=True)
    n_cells = 0
    for held in CLASSES:
        f = folds[held]
        for r in REPS:
            for m in METRICS:
                for key in ("auroc", "aupr", "fpr95", "tpr_at_fpr5",
                            "thr_valid"):
                    k = f"{key}_{r}_{m}"
                    n_cells += 1
                    v = f.get(k)
                    ok = v is not None and np.isfinite(v)
                    if ok and key in ("auroc", "aupr", "fpr95",
                                      "tpr_at_fpr5"):
                        ok = 0.0 <= v <= 1.0
                    check(f"cell[{held}:{r}:{m}:{key}]", ok, f"v={v}")
    check("cell_count", n_cells == 9 * 4 * 3 * 5, f"n={n_cells} (expect 540)")

    # ---- D. raw score npz audit ----
    print("=== D. raw scores npz ===", flush=True)
    for held in CLASSES:
        p = os.path.join(RES, f"p2_phase1_scores_{held}.npz")
        check(f"npz_exists[{held}]", os.path.exists(p), p)
        if not os.path.exists(p):
            continue
        z = np.load(p)
        need = ["y_test", "y_valid", "held_idx", "known_acc"]
        need += [f"{r}_{m}_{s}" for r in REPS for m in METRICS
                 for s in ("test", "valid")]
        missing = [k for k in need if k not in z.files]
        check(f"npz_keys[{held}]", not missing, f"missing={missing}")
        if missing:
            continue
        check(f"npz_shape_test[{held}]", len(z["y_test"]) == 702,
              f"n={len(z['y_test'])}")
        n_va = int((z["y_valid"] != z["held_idx"]).sum()) if \
            "y_valid9" in z.files else len(z["y_valid"])
        # y_valid stored is the FILTERED (known-only, remapped) labels
        check(f"npz_valid_known_only[{held}]",
              len(z["y_valid"]) == 624 and set(np.unique(z["y_valid"]))
              .issubset(set(range(8))),
              f"n_valid={len(z['y_valid'])} unique={sorted(set(z['y_valid'].tolist()))[:3]}...")
        for r in REPS:
            for m in METRICS:
                for s, n_exp in (("test", 702), ("valid", 624)):
                    a = z[f"{r}_{m}_{s}"]
                    check(f"npz_scores[{held}:{r}:{m}:{s}]",
                          a.shape == (n_exp,) and np.all(np.isfinite(a)),
                          f"shape={a.shape} finite={np.all(np.isfinite(a))}")

    # ---- E. threshold provenance + F. end-to-end reproduction ----
    print("=== E/F. threshold provenance (valid-only) + reproduction "
          "from raw scores ===", flush=True)
    for held in CLASSES:
        z = np.load(os.path.join(RES, f"p2_phase1_scores_{held}.npz"))
        f = folds[held]
        unknown = (z["y_test"] == int(z["held_idx"])).astype(int)
        known_mask = unknown == 0
        check(f"counts[{held}]",
              f["n_known_test"] + f["n_unknown_test"] == 702
              and f["n_unknown_test"] == int(unknown.sum()),
              f"known={f['n_known_test']} unknown={f['n_unknown_test']}")
        for r in REPS:
            for m in METRICS:
                te = z[f"{r}_{m}_test"]
                va = z[f"{r}_{m}_valid"]
                thr_recomputed = float(np.quantile(va, 0.95))
                thr_stored = f[f"thr_valid_{r}_{m}"]
                # E: threshold = quantile of VALID known scores ONLY
                check(f"thr_valid_provenance[{held}:{r}:{m}]",
                      abs(thr_recomputed - thr_stored) <= 1e-3,
                      f"recomputed_from_valid={thr_recomputed:.4f} "
                      f"stored={thr_stored:.4f}")
                tpr = float((te[~known_mask] > thr_recomputed).mean())
                check(f"tpr_repro[{held}:{r}:{m}]",
                      abs(tpr - f[f"tpr_at_fpr5_{r}_{m}"]) <= 1e-3,
                      f"recomputed={tpr:.4f} "
                      f"stored={f[f'tpr_at_fpr5_{r}_{m}']:.4f}")
                # F: AUROC / AUPR / FPR95 from raw scores
                au = float(RE._auroc(te, unknown))
                check(f"auroc_repro[{held}:{r}:{m}]",
                      abs(au - f[f"auroc_{r}_{m}"]) <= 1e-3,
                      f"recomputed={au:.4f} "
                      f"stored={f[f'auroc_{r}_{m}']:.4f}")
                ap = float(average_precision_score(unknown, te))
                check(f"aupr_repro[{held}:{r}:{m}]",
                      abs(ap - f[f"aupr_{r}_{m}"]) <= 1e-3,
                      f"recomputed={ap:.4f} stored={f[f'aupr_{r}_{m}']:.4f}")
                fp = fpr95(te, unknown)
                check(f"fpr95_repro[{held}:{r}:{m}]",
                      abs(fp - f[f"fpr95_{r}_{m}"]) <= 1e-3,
                      f"recomputed={fp:.4f} stored={f[f'fpr95_{r}_{m}']:.4f}")

    # ---- G. aggregate internal consistency ----
    print("=== G. aggregate consistency ===", flush=True)
    for r in REPS:
        for m in METRICS:
            k = f"{r}_{m}"
            aus = [folds[h][f"auroc_{k}"] for h in CLASSES]
            agg = res["aggregate"][k]
            check(f"agg_mean[{k}]",
                  abs(float(np.mean(aus)) - agg["auroc_mean"]) <= 1e-3,
                  f"mean={np.mean(aus):.4f} stored={agg['auroc_mean']:.4f}")

    out = {"n_checks": len(diffs) + 0, "fails": fails, "notes": notes,
           "selfcheck_max_abs_diff": max(diffs),
           "cls_maha_mean_p2": round(mean_mine, 4),
           "cls_maha_mean_p3": round(mean_p3, 4),
           "verdict": "PASS" if not fails else "FAIL"}
    path = os.path.join(RES, "p2_phase1_audit.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(f"\nAUDIT VERDICT: {out['verdict']} "
          f"(fails={len(fails)}) saved {os.path.abspath(path)}",
          flush=True)
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()