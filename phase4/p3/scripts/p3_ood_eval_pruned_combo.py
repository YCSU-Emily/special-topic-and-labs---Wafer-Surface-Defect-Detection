#!/usr/bin/env python
"""p3_ood_eval_pruned_combo.py — OOD for the E4 COMBINATION forms on the
LOCO fold models (authorization §9: "Pruning + quantization (若可行)").

OOD detection always uses the 8-class LOCO fold models, so the fold-side
analogue of each E4 combination is: E3-selected pruned fold model
(post-FT checkpoint from p3_ood_eval_pruned.py) + the E4 quantization /
precision recipe:
  - pruned_fp16      (E4a analogue): fp16 weight cast, GPU
  - pruned_dynint8   (E4b analogue): quantize_dynamic(Linear, qint8), CPU
  - pruned_fxstatic  (E4c analogue): FX static PTQ full, frozen manifest, CPU

REQUIRES: phase4/p3/checkpoints/pruning/folds/*.pth (written by
p3_ood_eval_pruned.py — run that script to completion first).
Writes disjoint per-variant artifacts + p3_ood_results_pruned_combo.json.
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_lib as L                                    # noqa: E402
import p3_e3_pruning as E3                            # noqa: E402
import p3_ood_eval as OE                              # noqa: E402
import p3_ood_eval_pruned as PP                       # noqa: E402 (helpers)

SCRIPT = "phase4/p3/scripts/p3_ood_eval_pruned_combo.py"
OOD_DIR = L.DIRS["res_ood"]
FOLDS_DIR = os.path.join(OOD_DIR, "folds")
CKPT_DIR = os.path.join(L.DIRS["ckpt_pruning"], "folds")
L.ensure_dirs()
L.disable_mha_fastpath()

DIMS = {"c1": 29, "c2": 58, "c3": 86}     # conv_10pct (E3 selection)

COMBOS = {
    "pruned_fp16": dict(kind="cast", dtype=torch.float16, device=L.GPU),
    "pruned_dynint8": dict(kind="dyn", device="cpu"),
    "pruned_fxstatic": dict(kind="fx", device="cpu"),
}


def rebuild_pruned_fold(fold):
    ck_path = os.path.join(
        CKPT_DIR, f"ms_pruned_conv_10pct_ft_fold_{fold}.pth")
    blob = torch.load(ck_path, map_location="cpu", weights_only=False)
    pm = E3.PrunedHybridMS(num_classes=8, d_model=128, nhead=4,
                           num_encoder_layers=3, dim_feedforward=256,
                           grid=14, dropout=0.1, use_se=True,
                           c1=DIMS["c1"], c2=DIMS["c2"], c3=DIMS["c3"])
    pm.load_state_dict(blob["state_dict"], strict=True)
    pm.eval()
    return pm, blob["meta"]


def build_combo(pm, kind):
    if kind == "cast":
        m = pm.to(COMBOS["pruned_fp16"]["dtype"])
        return m.to(L.GPU), L.GPU, COMBOS["pruned_fp16"]["dtype"], True, \
            "fp16 weight cast (E4a recipe) on post-FT pruned fold model"
    if kind == "dyn":
        return (L.make_dynamic_int8(pm.cpu()), "cpu", None, False,
                "quantize_dynamic(Linear, qint8) (E4b recipe)")
    if kind == "fx":
        calib = L.calib_loader_from_manifest(L.CLASSES, bs=64,
                                             num_workers=0)
        return (L.make_static_int8_fx(pm.cpu(), calib, "full"), "cpu",
                None, False, "FX static PTQ full (E4c recipe), frozen "
                             "train-only manifest")
    raise ValueError(kind)


def run_fold_combo(vname, fold):
    t0 = time.time()
    fpath = os.path.join(FOLDS_DIR, f"{vname}__{fold}.json")
    if os.path.exists(fpath):
        L.log(f"{vname}/{fold}: cached (resume)")
        return json.load(open(fpath))
    kind = COMBOS[vname]["kind"]
    pm, meta = rebuild_pruned_fold(fold)
    m, dev, dt, ci, note = build_combo(pm, kind)
    acct = L.variant_accounting(m)
    held_idx = L.CLASSES.index(fold)
    keep = [c for c in L.CLASSES if c != fold]
    feats, ys9 = {}, {}
    logits_test = None
    for split in ("train", "valid", "test"):
        lg, ft, ys = L.extract_feats(m, split, dev, bs=64, in_dtype=dt,
                                     cast_inputs=ci, hook_cls=L.P3RepHook,
                                     script=SCRIPT)
        feats[split], ys9[split] = ft, ys
        if split == "test":
            logits_test = lg
    fold_dict, dump = L.ood_fold_metrics(feats, ys9, logits_test,
                                         held_idx, keep)
    np.savez(os.path.join(OOD_DIR, f"p3_ood_feats_{fold}_{vname}.npz"),
             **{f"{s}_{r}": feats[s][r].numpy()
                for s in feats for r in feats[s]},
             **{f"{s}_y9": ys9[s] for s in ys9},
             held_idx=held_idx, keep_classes=np.array(keep),
             variant=vname, fold=fold)
    np.savez(os.path.join(OOD_DIR, f"p3_ood_scores_{fold}_{vname}.npz"),
             variant=vname, fold=fold, **dump)
    zf = np.load(os.path.join(OE.P2_DIR, f"p2_feats_{fold}.npz"))
    zs = np.load(os.path.join(OE.P2_DIR, f"p2_phase1_scores_{fold}.npz"))
    drift = L.drift_diagnostics(torch.from_numpy(zf["test_cls"]),
                                feats["test"]["cls"],
                                zs["cls_maha_test"], dump["cls_maha_test"])
    rec = {"variant": vname, "fold": fold, "note": note,
           "base_ckpt_meta": {k: meta[k] for k in
                              ("post_ft_best_valid_acc", "pre_ft_valid_acc")
                              if k in meta},
           "accounting": {"quantized_modules":
                          len(acct["quantized_modules"]),
                          "total_parameters": acct["total_parameters"]},
           "reps_captured": sorted(feats["test"].keys()),
           "gap_source": ("se hook" if kind != "fx"
                         else "proj-input fallback (FX functionalizes se)"),
           "fold_metrics": fold_dict,
           "per_class_cls_maha": OE.per_class_breakdown(dump, fold_dict,
                                                         held_idx),
           "drift_vs_fp32": drift,
           "seconds": round(time.time() - t0, 1)}
    L.json_dump(rec, fpath)
    L.log(f"{vname}/{fold}: auroc_cls_maha={fold_dict.get('auroc_cls_maha')} "
          f"tpr5={fold_dict.get('tpr_at_fpr5_cls_maha')} "
          f"({rec['seconds']}s)")
    return rec


def main():
    L.require_frozen(SCRIPT)
    fm = L.require_frozen(SCRIPT)
    thr = fm["preregistered_thresholds"]
    out = {"script": SCRIPT}
    for vname in COMBOS:
        recs = [run_fold_combo(vname, fold) for fold in L.FOLDS]
        agg = OE.aggregate(vname, recs)
        au = agg.get("auroc_cls_maha")
        tp = agg.get("tpr_at_fpr5_cls_maha")
        verdict = ("PASS" if au is not None and tp is not None
                   and au >= thr["ood_maha_cls_auroc_mean_min"]
                   and tp >= thr["ood_maha_cls_tpr_at_fpr5_mean_min"]
                   else "FAIL")
        drift = {}
        for k in ("cos_mean", "cos_min", "spearman_scores"):
            vals = [r["drift_vs_fp32"][k] for r in recs
                    if r.get("drift_vs_fp32")]
            if vals:
                drift[k] = round(float(np.mean(vals)), 6)
        out[vname] = {"folds": recs, "aggregate": agg, "verdict": verdict,
                      "drift_mean": drift}
        L.json_dump(out, os.path.join(OOD_DIR,
                                      "p3_ood_results_pruned_combo.json"))
        L.log(f"== {vname}: verdict={verdict} auroc_cls_maha={au} tpr5={tp}")


if __name__ == "__main__":
    main()