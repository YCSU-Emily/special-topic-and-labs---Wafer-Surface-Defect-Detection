#!/usr/bin/env python
"""
eval_rot135_combo.py — Phase 3-A4c: the missing cell of the A4b grid —
rot135 x {none, stats_fix} for the three contrast-aug candidates
(valid + test). Completes the aug-vs-preprocessing comparison table.

Outputs: phase3/results/preproc_combo_rot135.csv / .json
"""
import csv
import json
import os

import numpy as np
import torch

import p3_paths
import common
import research_eval as RE
from contrast_preprocessing import stats_fix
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
            Xr = build_condition(X, "rot135")
            for pname, fn in PREPROC.items():
                pred = RE.logits_of(model, fn(Xr)).argmax(1).cpu().numpy()
                mm = common.full_metrics(y_np, pred)
                rows.append({
                    "model": name, "split": split, "condition": "rot135",
                    "preproc": pname,
                    "accuracy": round(mm["accuracy"], 4),
                    "f1_macro": round(mm["f1_macro"], 4),
                    "checkpoint": os.path.relpath(path,
                                                  p3_paths.PROJECT_ROOT),
                })
                r = rows[-1]
                print(f"[rot135] {name:16s} {split:5s} {pname:9s} "
                      f"acc={r['accuracy']} f1m={r['f1_macro']}",
                      flush=True)
        del model
        torch.cuda.empty_cache()

    out_csv = os.path.join(p3_paths.P3_RESULTS,
                          "preproc_combo_rot135.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    out_json = os.path.join(p3_paths.P3_RESULTS,
                           "preproc_combo_rot135.json")
    with open(out_json, "w") as f:
        json.dump({"config": {"note": "rot135 x {none, stats_fix} for "
                                        "contrast-aug candidates"},
                   "rows": rows}, f, indent=2)
    print(f"saved {out_csv} and {out_json}", flush=True)


if __name__ == "__main__":
    main()