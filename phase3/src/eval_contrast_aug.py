#!/usr/bin/env python
"""
eval_contrast_aug.py — Phase 3-A4: evaluate contrast-augmentation candidates
against controls under the FULL metric set, with validation-based selection.

Protocol (rule 6: never select on test):
  * SELECTION uses VALID only: selection_score = mean(valid acc over
    {clean, contrast_x0.7, contrast_x0.5}) — declared before looking at
    any test number for the new candidates.
  * TEST is the single final evaluation, reported for ALL models (controls
    included) so the comparison table is complete and honest.

Conditions: clean, contrast_x0.7, contrast_x0.5, rot135 (RE.rotate_tensor
bilinear — same code path as Phase 1/2 rotation evaluation).
Metrics: accuracy, macro F1, worst-class recall, Normal recall, per-class
recall; plus params, FLOPs (FlopCounterMode), bs1 latency (warmup 20 +
100 timed, median — controls measured in the SAME run for internal
consistency; absolute values may vary with co-tenant load).

Models:
  candidates (phase3/models): e7_caug, ms_rot_se_caug, ms_nose_rot_caug
  controls   (models/):       ms_rot_se_focal (E7), ms_nose, hybrid

Outputs: phase3/results/contrast_aug_results.csv / .json
"""
import csv
import json
import os
import time

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

import p3_paths
import common
import research_eval as RE

DEVICE = common.get_device()
DATA = common.DEFAULT_DATA_ROOT
CANDIDATES = ("e7_caug", "ms_rot_se_caug", "ms_nose_rot_caug")
CONTROLS = ("ms_rot_se_focal", "ms_nose", "hybrid")
CONDS = ("clean", "contrast_x0.7", "contrast_x0.5", "rot135")
SELECTION_CONDS = ("clean", "contrast_x0.7", "contrast_x0.5")


def contrast(X, scale):
    m = X.mean(dim=(1, 2, 3), keepdim=True)
    return ((X - m) * scale + m).clamp(0, 1)


def build_condition(X, cond):
    if cond == "clean":
        return X
    if cond == "contrast_x0.7":
        return contrast(X, 0.7)
    if cond == "contrast_x0.5":
        return contrast(X, 0.5)
    if cond == "rot135":
        return RE.rotate_tensor(X, 135, "bilinear")
    raise ValueError(cond)


def load_model_p3(name, device):
    """phase3/models first (new candidates), then root models/ (controls)."""
    for d in (p3_paths.P3_MODELS, p3_paths.P1_MODELS):
        p = os.path.join(d, f"{name}_best.pth")
        if os.path.exists(p):
            ckpt = torch.load(p, map_location=device, weights_only=False)
            return common.build_model_from_ckpt(ckpt, device), ckpt, p
    raise FileNotFoundError(name)


def model_stats(model, X1):
    n_params = common.count_parameters(model)
    with torch.no_grad():
        with FlopCounterMode(display=False) as fcd:
            model(X1)
        flops = fcd.get_total_flops()
        for _ in range(20):
            model(X1)
        torch.cuda.synchronize()
        ts = []
        for _ in range(100):
            t0 = time.time()
            model(X1)
            torch.cuda.synchronize()
            ts.append((time.time() - t0) * 1000.0)
    return {"num_parameters": n_params, "flops": int(flops),
            "bs1_latency_ms_median": round(float(np.median(ts)), 4)}


def main():
    common.set_seed(42)
    splits = {}
    for s in ("valid", "test"):
        splits[s] = RE.load_split_tensors(DATA, s, DEVICE)
    X1 = splits["test"][0][:1]

    rows = []
    for name in CANDIDATES + CONTROLS:
        model, ckpt, path = load_model_p3(name, DEVICE)
        model.eval()
        stats = model_stats(model, X1)
        print(f"[stats] {name}: params={stats['num_parameters']} "
              f"flops={stats['flops']} bs1={stats['bs1_latency_ms_median']}ms",
              flush=True)
        for split in ("valid", "test"):
            X, y = splits[split]
            y_np = np.asarray(y)
            for cond in CONDS:
                Xc = build_condition(X, cond)
                pred = RE.logits_of(model, Xc).argmax(1).cpu().numpy()
                mm = common.full_metrics(y_np, pred)
                worst = min(common.EXPECTED_CLASSES,
                            key=lambda c: mm["per_class"][c]["recall"])
                rows.append({
                    "model": name, "split": split, "condition": cond,
                    "accuracy": round(mm["accuracy"], 4),
                    "f1_macro": round(mm["f1_macro"], 4),
                    "worst_class": worst,
                    "worst_class_recall": round(
                        mm["per_class"][worst]["recall"], 4),
                    "normal_recall": round(
                        mm["per_class"]["Normal"]["recall"], 4),
                    "checkpoint": os.path.relpath(path,
                                                  p3_paths.PROJECT_ROOT),
                    **stats,
                    "per_class_recall": {c: round(
                        mm["per_class"][c]["recall"], 4)
                        for c in common.EXPECTED_CLASSES},
                })
                r = rows[-1]
                print(f"[eval] {name:16s} {split:5s} {cond:13s} "
                      f"acc={r['accuracy']} f1m={r['f1_macro']} "
                      f"Normal={r['normal_recall']} worst={worst}"
                      f"({r['worst_class_recall']})", flush=True)
        del model
        torch.cuda.empty_cache()

    # ---- selection table (VALID ONLY, rule 6) ----
    vacc = {(r["model"], r["condition"]): r["accuracy"] for r in rows
            if r["split"] == "valid"}
    selection = {}
    for name in CANDIDATES + CONTROLS:
        sel = {c: vacc[(name, c)] for c in SELECTION_CONDS}
        selection[name] = {
            **sel,
            "selection_score_mean3": round(float(np.mean(list(sel.values()))), 4),
            "group": "candidate" if name in CANDIDATES else "control",
        }
    ranked = sorted(selection.items(),
                    key=lambda kv: -kv[1]["selection_score_mean3"])

    out_csv = os.path.join(p3_paths.P3_RESULTS, "contrast_aug_results.csv")
    with open(out_csv, "w", newline="") as f:
        keys = [k for k in rows[0] if k != "per_class_recall"]
        w = csv.DictWriter(f, fieldnames=keys + ["per_class_recall"])
        w.writeheader()
        w.writerows(rows)
    out_json = os.path.join(p3_paths.P3_RESULTS, "contrast_aug_results.json")
    with open(out_json, "w") as f:
        json.dump({"config": {"seed": 42, "device": str(DEVICE),
                             "torch": torch.__version__,
                             "selection_rule": "mean valid acc over "
                             "{clean, x0.7, x0.5}; test never used for "
                             "selection",
                             "conditions": list(CONDS),
                             "rot135_method": "RE.rotate_tensor bilinear "
                             "(Phase1/2 code path)"},
                   "selection_table_valid_only": selection,
                   "ranking_by_valid": [n for n, _ in ranked],
                   "rows": rows}, f, indent=2)
    print("\n=== SELECTION (valid only) ===", flush=True)
    for n, s in ranked:
        print(f"  {n:18s} [{s['group']}] score={s['selection_score_mean3']} "
              f"clean={s['clean']} x0.7={s['contrast_x0.7']} "
              f"x0.5={s['contrast_x0.5']}", flush=True)
    print(f"saved {out_csv} and {out_json}", flush=True)


if __name__ == "__main__":
    main()