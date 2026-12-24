#!/usr/bin/env python
"""
eval_preproc_combo.py — Phase 3-A4b: training-time contrast augmentation vs
inference-time preprocessing vs their COMBINATION (user goal: 比較
training-time augmentation 與 inference-time preprocessing).

Models : e7_caug, ms_rot_se_caug, ms_nose_rot_caug (phase3/models)
Splits : valid (selection) + test (final report)
Conds  : clean, contrast_x0.7, contrast_x0.5
Preproc: none, stats_fix (per-image variance restoration, A2 recipe)

Outputs: phase3/results/preproc_combo.csv / .json
"""
import csv
import json
import os

import numpy as np
import torch

import p3_paths
import common
import research_eval as RE
from contrast_preprocessing import stats_fix, contrast
from eval_contrast_aug import build_condition, load_model_p3

DEVICE = common.get_device()
DATA = common.DEFAULT_DATA_ROOT
MODELS = ("e7_caug", "ms_rot_se_caug", "ms_nose_rot_caug")
PREPROC = {"none": lambda X: X, "stats_fix": stats_fix}


def main():
    common.set_seed(42)
    splits = {s: RE.load_split_tensors(DATA, s, DEVICE)
              for s in ("valid", "test")}
    rows = []
    for name in MODELS:
        model, ckpt, path = load_model_p3(name, DEVICE)
        for split in ("valid", "test"):
            X, y = splits[split]
            y_np = np.asarray(y)
            for cond in ("clean", "contrast_x0.7", "contrast_x0.5"):
                Xc = build_condition(X, cond)
                for pname, fn in PREPROC.items():
                    pred = RE.logits_of(model, fn(Xc)).argmax(1).cpu().numpy()
                    mm = common.full_metrics(y_np, pred)
                    rows.append({
                        "model": name, "split": split, "condition": cond,
                        "preproc": pname,
                        "accuracy": round(mm["accuracy"], 4),
                        "f1_macro": round(mm["f1_macro"], 4),
                        "normal_recall": round(
                            mm["per_class"]["Normal"]["recall"], 4),
                        "checkpoint": os.path.relpath(path,
                                                      p3_paths.PROJECT_ROOT),
                    })
                    r = rows[-1]
                    print(f"[combo] {name:16s} {split:5s} {cond:13s} "
                          f"{pname:9s} acc={r['accuracy']} "
                          f"Normal={r['normal_recall']}", flush=True)
        del model
        torch.cuda.empty_cache()

    out_csv = os.path.join(p3_paths.P3_RESULTS, "preproc_combo.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    out_json = os.path.join(p3_paths.P3_RESULTS, "preproc_combo.json")
    with open(out_json, "w") as f:
        json.dump({"config": {"note": "aug (training) vs stats_fix "
                                        "(inference) vs combination",
                             "seed": 42},
                   "rows": rows}, f, indent=2)
    print(f"saved {out_csv} and {out_json}", flush=True)


if __name__ == "__main__":
    main()