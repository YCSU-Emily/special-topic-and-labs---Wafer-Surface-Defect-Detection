#!/usr/bin/env python
"""
train_seeds_styleaug.py — Phase 3-D seed verification: ms_nose_rot_caug_
styleaug seeds 43-46 (s42 already trained), then multi-seed comparison
against the Phase 3-A selected model under the SAME rule-6 protocol as
A6 (selection score = mean VALID acc over {clean, contrast_x0.7,
contrast_x0.5}; test reported afterwards, never used for selection).

Training: run_training_p3 with the D1 recipe (hybrid_ms, use_se=False,
CE, rot180, contrast_jitter 0.5, style_jitter {0.3, 0.25, 0.5}, 20ep,
bs16, Adam 1e-3). Checkpoints -> phase3/models/, histories/configs ->
phase3/results/ (trainer_p3 handles).

Outputs: phase3/results/styleaug_seeds.{csv,json}
"""
import csv
import json
import os

import numpy as np
import torch

import p3_paths
import common
import research_eval as RE
from trainer_p3 import run_training_p3

DEVICE = common.get_device()
DATA = common.DEFAULT_DATA_ROOT
SEEDS = (43, 44, 45, 46)
CONDS = ("clean", "contrast_x0.7", "contrast_x0.5")


def contrast(X, scale):
    m = X.mean(dim=(1, 2, 3), keepdim=True)
    return ((X - m) * scale + m).clamp(0, 1)


def build(X, cond):
    if cond == "clean":
        return X
    if cond == "contrast_x0.7":
        return contrast(X, 0.7)
    if cond == "contrast_x0.5":
        return contrast(X, 0.5)
    raise ValueError(cond)


def ckpt_for(seed):
    if seed == 42:
        return os.path.join(p3_paths.P3_MODELS,
                             "ms_nose_rot_caug_styleaug_best.pth")
    return os.path.join(p3_paths.P3_MODELS,
                       f"ms_nose_rot_caug_styleaug_s{seed}_best.pth")


def eval_ckpt(path, splits):
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    model = common.build_model_from_ckpt(ckpt, DEVICE)
    model.eval()
    out = {}
    for split in ("valid", "test"):
        X, y = splits[split]
        y_np = np.asarray(y)
        for cond in CONDS:
            pred = RE.logits_of(model, build(X, cond)).argmax(1).cpu().numpy()
            mm = common.full_metrics(y_np, pred)
            out[(split, cond)] = mm["accuracy"]
    del model
    torch.cuda.empty_cache()
    return out


def main():
    common.set_seed(42)
    # ---- train missing seeds ----
    for seed in SEEDS:
        path = ckpt_for(seed)
        if os.path.exists(path):
            print(f"[skip] seed {seed}: {path} exists", flush=True)
            continue
        run_training_p3(
            f"ms_nose_rot_caug_styleaug_s{seed}",
            model_type="hybrid_ms", model_kwargs={"use_se": False},
            augment_rotation=True, rotation_degrees=180,
            contrast_jitter=0.5,
            style_jitter={"sigma_max": 0.3, "band": 0.25, "p": 0.5},
            loss="ce", epochs=20, batch_size=16, lr=1e-3, seed=seed)

    # ---- multi-seed evaluation (valid for selection, test for report) ----
    splits = {s: RE.load_split_tensors(DATA, s, DEVICE)
              for s in ("valid", "test")}
    rows = []
    for seed in (42,) + SEEDS:
        path = ckpt_for(seed)
        res = eval_ckpt(path, splits)
        row = {"model": "ms_nose_rot_caug_styleaug", "seed": seed,
               "checkpoint": os.path.relpath(path, p3_paths.PROJECT_ROOT)}
        for split in ("valid", "test"):
            for cond in CONDS:
                row[f"{split}_{cond}"] = round(res[(split, cond)], 4)
        row["valid_selection_score"] = round(float(np.mean(
            [res[("valid", c)] for c in CONDS])), 4)
        rows.append(row)
        print(f"[seed] {seed}: valid_sel={row['valid_selection_score']} "
              f"test clean={row['test_clean']} x0.7="
              f"{row['test_contrast_x0.7']} x0.5={row['test_contrast_x0.5']}",
              flush=True)

    # ---- comparison vs A6 selected-model 5-seed numbers ----
    a6_path = os.path.join(p3_paths.P3_RESULTS,
                           "multi_seed_valid_selection.json")
    a6 = json.load(open(a6_path)) if os.path.exists(a6_path) else None

    sel = [r["valid_selection_score"] for r in rows]
    summary = {
        "styleaug_valid_selection": {
            "mean": round(float(np.mean(sel)), 4),
            "std": round(float(np.std(sel, ddof=1)), 4),
            "per_seed": {r["seed"]: r["valid_selection_score"]
                         for r in rows},
        },
        "styleaug_test_mean": {
            c: round(float(np.mean([r[f"test_{c}"] for r in rows])), 4)
            for c in CONDS},
    }
    if a6:
        summary["a6_reference_ms_nose_rot_caug"] = a6.get(
            "summary", {}).get("ms_nose_rot_caug")

    out_json = os.path.join(p3_paths.P3_RESULTS, "styleaug_seeds.json")
    with open(out_json, "w") as f:
        json.dump({"protocol": "rule-6: selection by VALID only "
                               "(mean over clean/x0.7/x0.5); test reported "
                               "afterwards", "rows": rows,
                   "summary": summary}, f, indent=2)
    out_csv = os.path.join(p3_paths.P3_RESULTS, "styleaug_seeds.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\n=== SUMMARY ===", json.dumps(summary, indent=2), flush=True)
    print(f"saved {out_csv} and {out_json}", flush=True)


if __name__ == "__main__":
    main()