#!/usr/bin/env python
"""p3_ood_eval.py — Stage 8b: OOD Detection evaluation of compressed variants.

Frozen LOCO 9-fold protocol (exact P2 replica via p3_lib.ood_fold_metrics):
  - Mahalanobis covariance: fitted on TRAIN-known samples only
  - threshold: valid-known q95 only (never test)
  - test split: SINGLE pass after freeze manifest exists (access logged)

Variants (per fold, on the loco_v3_{fold} 8-class SE model):
  - fp16 / bf16 : weight cast on GPU, cast_inputs (no autocast)
  - dyn_int8    : quantize_dynamic(Linear, qint8) on CPU
  - fx_full      : FX graph-mode static PTQ on CPU, frozen TRAIN-only
                   calibration manifest (same manifest as E2b; calibration
                   is activation statistics — label-free, train-only)
  - fp32_cache  : P2 feature cache + parity recheck (baseline row)

FX functionalization note (probe evidence: p3_ood_probe.json/.log): in FX
graph mode the `se` module hook never fires, so P3RepHook recovers GAP from
the `proj` pre-hook input — mathematically the SAME capture point as P2's
gap (proj input == se_output.flatten(2).transpose(1,2), grid 14x14). All
four representations remain available; the fallback is recorded per fold.

Outputs:
  results/ood/p3_ood_results.json        (aggregate + per-fold + verdicts)
  results/ood/p3_ood_canary.json         (FP32 re-extraction vs P2 cache)
  results/ood/folds/{variant}__{fold}.json
  results/ood/p3_ood_feats_{fold}_{variant}.npz   (float32 features)
  results/ood/p3_ood_scores_{fold}_{variant}.npz (scores + labels + thr)
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_lib as L                                    # noqa: E402
from p3_lib import MultiRepHook, REPS                 # noqa: E402

SCRIPT = "phase4/p3/scripts/p3_ood_eval.py"
P2_DIR = os.path.join(L.ROOT, "phase4", "results")
OOD_DIR = L.DIRS["res_ood"]
FOLDS_DIR = os.path.join(OOD_DIR, "folds")
L.ensure_dirs()
os.makedirs(FOLDS_DIR, exist_ok=True)
L.disable_mha_fastpath()

METRICS = ("maha", "knn", "cosine")
F4 = ("auroc", "aupr", "fpr95", "tpr_at_fpr5")

VARIANTS = {
    "fp16": dict(kind="cast", dtype=torch.float16),
    "bf16": dict(kind="cast", dtype=torch.bfloat16),
    "dyn_int8": dict(kind="dyn"),
    "fx_full": dict(kind="fx", qmode="full"),
}


# ------------------------------------------------------------- P2 cache ----
def load_p2_fold(fold):
    """FP32 baseline inputs straight from the frozen P2 caches."""
    zf = np.load(os.path.join(P2_DIR, f"p2_feats_{fold}.npz"))
    zs = np.load(os.path.join(P2_DIR, f"p2_phase1_scores_{fold}.npz"))
    feats = {s: {r: torch.from_numpy(zf[f"{s}_{r}"]) for r in REPS}
             for s in ("train", "valid", "test")}
    ys9 = {s: zf[f"{s}_y9"] for s in ("train", "valid", "test")}
    held_idx = int(zf["held_idx"])
    keep = [str(c) for c in zf["keep_classes"]]
    return feats, ys9, held_idx, keep, zs


def p2_fold_entries():
    d = json.load(open(os.path.join(P2_DIR, "p2_phase1_results.json")))
    return {e["held_out"]: e for e in d["folds"]}


# ---------------------------------------------------------------- canary --
def run_canary(fold="Center"):
    """Re-extract FP32 (GPU, MultiRepHook = frozen P2 hook) and compare:
      (a) against the P2 feature cache  -> validates the extraction replica
      (b) P3RepHook vs MultiRepHook     -> validates variant-path parity
    """
    ck = L.LOCO_CKPT[fold]
    out = {"fold": fold, "ckpt": ck, "splits": {}}
    m, _ = L.build_original(ck, L.GPU)
    for split in ("train", "valid", "test"):
        t0 = time.time()
        lg1, f1, y1 = L.extract_feats(m, split, L.GPU, bs=64, script=SCRIPT)
        lg2, f2, y2 = L.extract_feats(m, split, L.GPU, bs=64, script=SCRIPT,
                                      hook_cls=L.P3RepHook)
        zf = np.load(os.path.join(P2_DIR, f"p2_feats_{fold}.npz"))
        cmp_cache, cmp_hook = {}, {}
        for r in REPS:
            a = f1[r].numpy()
            b = zf[f"{split}_{r}"]
            cmp_cache[r] = float(np.abs(a - b).max()) if a.shape == b.shape \
                else None
            cmp_hook[r] = float((f1[r] - f2[r]).abs().max())
        out["splits"][split] = {
            "vs_p2_cache_max_abs_diff": cmp_cache,
            "p3hook_vs_multirep_max_abs_diff": cmp_hook,
            "labels_match_cache": bool(np.array_equal(y1, zf[f"{split}_y9"])),
            "seconds": round(time.time() - t0, 1),
        }
        L.log(f"canary {fold}/{split}: cache_max_diff="
              f"{max(v for v in cmp_cache.values() if v is not None):.2e} "
              f"hook_parity={max(cmp_hook.values()):.2e}")
    # FP32 classification logits parity is already covered by E0; here we
    # only validate the FEATURE pipeline.
    L.json_dump(out, os.path.join(OOD_DIR, "p3_ood_canary.json"))
    return out


# ----------------------------------------------------------- variant run ---
def build_variant_model(fold, name):
    """Returns (model, device, in_dtype, cast_inputs, notes)."""
    spec = VARIANTS[name]
    ck = L.LOCO_CKPT[fold]
    if spec["kind"] == "cast":
        m, _ = L.build_original(ck, L.GPU)
        m = m.to(spec["dtype"])
        return m, L.GPU, spec["dtype"], True, f"weight cast {spec['dtype']}"
    if spec["kind"] == "dyn":
        m, _ = L.build_original(ck, "cpu")
        m = L.make_dynamic_int8(m)
        return m, "cpu", None, False, "quantize_dynamic(Linear, qint8)"
    if spec["kind"] == "fx":
        m, _ = L.build_original(ck, "cpu")
        calib = L.calib_loader_from_manifest(L.CLASSES, bs=64,
                                             num_workers=0)
        m = L.make_static_int8_fx(m, calib, spec["qmode"])
        return m, "cpu", None, False, \
            f"FX static PTQ ({spec['qmode']}), frozen train-only manifest"
    raise ValueError(name)


def per_class_breakdown(dump, fold_dict, held_idx):
    """Per-known-class mean maha score + flag rate at the valid-q95
    threshold, and the unknown-class flag rate (TPR at threshold)."""
    y = dump["y_test"]
    s = dump["cls_maha_test"]
    thr = fold_dict["thr_valid_cls_maha"]
    out = {"threshold_valid_q95": thr, "known": {}, "unknown": {}}
    for c in L.CLASSES:
        if c == L.CLASSES[held_idx]:
            continue
        msk = y == L.CLASSES.index(c)
        out["known"][c] = {
            "n": int(msk.sum()),
            "mean_score": round(float(s[msk].mean()), 4),
            "flag_rate_at_thr": round(float((s[msk] > thr).mean()), 4),
        }
    umsk = y == held_idx
    out["unknown"] = {
        "n": int(umsk.sum()),
        "mean_score": round(float(s[umsk].mean()), 4),
        "flag_rate_at_thr": round(float((s[umsk] > thr).mean()), 4),
    }
    return out


def run_variant_fold(name, fold):
    t0 = time.time()
    m, dev, dt, ci, note = build_variant_model(fold, name)
    acct = L.variant_accounting(m)
    feats, ys9 = {}, {}
    logits_test = None
    for split in ("train", "valid", "test"):
        lg, ft, ys = L.extract_feats(m, split, dev, bs=64, in_dtype=dt,
                                     cast_inputs=ci, hook_cls=L.P3RepHook,
                                     script=SCRIPT)
        feats[split] = ft
        ys9[split] = ys
        if split == "test":
            logits_test = lg
    held_idx = L.CLASSES.index(fold)
    keep = [c for c in L.CLASSES if c != fold]
    fold_dict, dump = L.ood_fold_metrics(feats, ys9, logits_test,
                                        held_idx, keep)
    # ---- persist features + scores (audit recompute inputs) ----
    fpath = os.path.join(OOD_DIR, f"p3_ood_feats_{fold}_{name}.npz")
    np.savez(fpath,
             **{f"{s}_{r}": feats[s][r].numpy() for s in feats for r in feats[s]},
             **{f"{s}_y9": ys9[s] for s in ys9},
             held_idx=held_idx, keep_classes=np.array(keep),
             variant=name, fold=fold)
    spath = os.path.join(OOD_DIR, f"p3_ood_scores_{fold}_{name}.npz")
    # dump already carries y_test / y_valid / held_idx + all score arrays
    np.savez(spath, variant=name, fold=fold, **dump)
    # ---- drift diagnostics vs FP32 cache (cls rep + cls_maha scores) ----
    # drift_diagnostics expects torch tensors for the feature args
    zf = np.load(os.path.join(P2_DIR, f"p2_feats_{fold}.npz"))
    zs = np.load(os.path.join(P2_DIR, f"p2_phase1_scores_{fold}.npz"))
    drift = L.drift_diagnostics(torch.from_numpy(zf["test_cls"]),
                                feats["test"]["cls"],
                                zs["cls_maha_test"], dump["cls_maha_test"])
    rec = {
        "variant": name, "fold": fold, "note": note,
        "accounting": acct,
        "reps_captured": sorted(feats["test"].keys()),
        "gap_source": ("se hook" if name != "fx_full"
                       else "proj-input fallback (FX functionalizes se)"),
        "fold_metrics": fold_dict,
        "per_class_cls_maha": per_class_breakdown(dump, fold_dict, held_idx),
        "drift_vs_fp32": drift,
        "seconds": round(time.time() - t0, 1),
    }
    L.json_dump(rec, os.path.join(FOLDS_DIR, f"{name}__{fold}.json"))
    L.log(f"{name}/{fold}: auroc_cls_maha={fold_dict.get('auroc_cls_maha')} "
          f"tpr5={fold_dict.get('tpr_at_fpr5_cls_maha')} "
          f"reps={rec['reps_captured']} ({rec['seconds']}s)")
    return rec


def run_fp32_cache_fold(fold):
    feats, ys9, held_idx, keep, zs = load_p2_fold(fold)
    fold_dict, dump = L.ood_fold_metrics(feats, ys9, None, held_idx, keep)
    fold_dict["known_class_accuracy"] = float(zs["known_acc"])  # P2 stored
    rec = {"variant": "fp32_cache", "fold": fold,
           "note": "P2 feature cache re-scored through the P3 replica "
                   "(parity-checked); known_class_accuracy cited from P2",
           "fold_metrics": fold_dict,
           "per_class_cls_maha": per_class_breakdown(dump, fold_dict,
                                                     held_idx),
           "drift_vs_fp32": None, "seconds": 0.0}
    L.json_dump(rec, os.path.join(FOLDS_DIR, f"fp32_cache__{fold}.json"))
    L.log(f"fp32_cache/{fold}: auroc_cls_maha={fold_dict.get('auroc_cls_maha')}")
    return rec


# ------------------------------------------------------------ aggregate ----
def aggregate(name, recs):
    agg = {}
    for r in REPS:
        for m in METRICS:
            for f4 in F4:
                key = f"{f4}_{r}_{m}"
                vals = [rec["fold_metrics"][key] for rec in recs
                        if key in rec["fold_metrics"]]
                agg[key] = round(float(np.mean(vals)), 4) if vals else None
    known_accs = [rec["fold_metrics"]["known_class_accuracy"] for rec in recs
                  if rec["fold_metrics"]["known_class_accuracy"] is not None]
    agg["known_class_accuracy_mean"] = (round(float(np.mean(known_accs)), 4)
                                        if known_accs else None)
    return agg


def main():
    fm = L.require_frozen(SCRIPT)
    thr = fm["preregistered_thresholds"]
    auroc_min = thr["ood_maha_cls_auroc_mean_min"]
    tpr_min = thr["ood_maha_cls_tpr_at_fpr5_mean_min"]
    results = {
        "stage": "p3_ood_eval",
        "script": SCRIPT,
        "protocol": "frozen P2 LOCO 9-fold replica (p3_lib.ood_fold_metrics): "
                     "cov=train-known, thr=valid-known q95, test single pass",
        "thresholds": {"ood_maha_cls_auroc_mean_min": auroc_min,
                      "ood_maha_cls_tpr_at_fpr5_mean_min": tpr_min},
        "variants": {},
    }

    # ---- canary: extraction-replica parity (Center, FP32) ----
    canary_path = os.path.join(OOD_DIR, "p3_ood_canary.json")
    if os.path.exists(canary_path):
        canary = json.load(open(canary_path))
        L.log("canary already present — reusing (single-pass protocol)")
    else:
        canary = run_canary("Center")
    results["canary"] = canary

    # ---- P2 parity recheck: cache re-score must reproduce P2 results ----
    p2e = p2_fold_entries()
    parity = {"per_fold": {}, "max_abs_diff": 0.0}
    fp32_recs = []
    for fold in L.FOLDS:
        rec = run_fp32_cache_fold(fold)
        fp32_recs.append(rec)
        ref = p2e[fold]
        diffs = {}
        for r in REPS:
            for m in METRICS:
                for f4 in F4:
                    key = f"{f4}_{r}_{m}"
                    if key in rec["fold_metrics"] and key in ref:
                        d = abs(rec["fold_metrics"][key] - ref[key])
                        diffs[key] = d
                        parity["max_abs_diff"] = max(parity["max_abs_diff"], d)
        dk = abs(rec["fold_metrics"]["known_class_accuracy"]
                - ref["known_class_accuracy"])
        diffs["known_class_accuracy"] = dk
        parity["max_abs_diff"] = max(parity["max_abs_diff"], dk)
        parity["per_fold"][fold] = {"max_diff": round(max(diffs.values()), 6),
                                   "n_keys": len(diffs)}
    results["parity_vs_p2"] = parity
    L.log(f"P2 parity: max_abs_diff={parity['max_abs_diff']:.2e}")

    # ---- variants ----
    for name in VARIANTS:
        recs = []
        for fold in L.FOLDS:
            fpath = os.path.join(FOLDS_DIR, f"{name}__{fold}.json")
            if os.path.exists(fpath):
                recs.append(json.load(open(fpath)))
                L.log(f"{name}/{fold}: cached (resume)")
                continue
            recs.append(run_variant_fold(name, fold))
        agg = aggregate(name, recs)
        au, tp = agg.get("auroc_cls_maha"), agg.get("tpr_at_fpr5_cls_maha")
        verdict = ("PASS" if (au is not None and tp is not None
                             and au >= auroc_min and tp >= tpr_min)
                   else "FAIL")
        drift = {}
        for k in ("cos_mean", "cos_min", "spearman_scores"):
            vals = [rec["drift_vs_fp32"][k] for rec in recs
                    if rec.get("drift_vs_fp32")]
            if vals:
                drift[k] = round(float(np.mean(vals)), 6)
        results["variants"][name] = {
            "folds": recs, "aggregate": agg, "verdict": verdict,
            "drift_mean": drift,
            "accounting_example": recs[0]["accounting"] if recs else None,
            "gap_source": recs[0]["gap_source"] if recs else None,
        }
        # incremental write (crash-resilient aggregate)
        results["fp32_baseline"] = {
            "folds": fp32_recs,
            "aggregate": aggregate("fp32_cache", fp32_recs),
            "note": "P2 cache re-scored; parity-checked above",
        }
        L.json_dump(results, os.path.join(OOD_DIR, "p3_ood_results.json"))
        L.log(f"== {name}: verdict={verdict} auroc_cls_maha={au} "
              f"tpr5_cls_maha={tp} (min {auroc_min}/{tpr_min})")

    # ---- final verdict block ----
    results["primary_metric"] = "cls_maha (P2 primary representation)"
    results["verdicts"] = {
        "fp32_cache": "baseline (reference)",
        **{n: results["variants"][n]["verdict"] for n in VARIANTS},
    }
    L.json_dump(results, os.path.join(OOD_DIR, "p3_ood_results.json"))
    L.log("OOD evaluation complete -> results/ood/p3_ood_results.json")


if __name__ == "__main__":
    main()