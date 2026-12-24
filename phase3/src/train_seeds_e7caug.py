#!/usr/bin/env python
"""
train_seeds_e7caug.py — Phase 3-A5b: seed-reliability verification for
e7_caug (the test-best candidate from A4) vs the E7 control.

Complements train_seeds_p3.py (which seed-verified ms_nose_rot_caug, the
VALID-selected winner). Selection stays valid-based (rule 6); this script
only measures seed variance for reporting.

  * Trains e7_caug seeds 43-46 (seed 42 = existing A3 run).
  * E7 control seeds: s42 = models/ms_rot_se_focal_best.pth,
    s43-46 = phase2/models/ms_rot_se_focal_s{seed}_best.pth.
  * Per seed, test accuracy + macro F1 on {clean, x0.7, x0.5, rot135}.
  * Paired per-seed deltas (e7_caug - E7) with mean/std + 95% CI (t).

Outputs: phase3/results/seed_stats_e7caug.json / .csv
"""
import csv
import json
import os
import time

import numpy as np
import torch

import p3_paths
import common
import research_eval as RE
from trainer_p3 import run_training_p3
from contrast_preprocessing import stats_fix, contrast
from eval_contrast_aug import build_condition, load_model_p3

DEVICE = common.get_device()
DATA = common.DEFAULT_DATA_ROOT
SPEC = dict(model_type="hybrid_ms", loss="focal", augment_rotation=True,
            model_kwargs={"use_se": True}, contrast_jitter=0.5)
NEW_SEEDS = (43, 44, 45, 46)
CONDS = ("clean", "contrast_x0.7", "contrast_x0.5", "rot135")


def ckpt_path(model, seed):
    if model == "e7_caug":
        if seed == 42:
            return os.path.join(p3_paths.P3_MODELS, "e7_caug_best.pth")
        return os.path.join(p3_paths.P3_MODELS,
                           f"e7_caug_s{seed}_best.pth")
    if seed == 42:
        return os.path.join(p3_paths.P1_MODELS,
                            "ms_rot_se_focal_best.pth")
    return os.path.join(p3_paths.P2_MODELS,
                       f"ms_rot_se_focal_s{seed}_best.pth")


def evaluate_ckpt(path, X, y_np):
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    model = common.build_model_from_ckpt(ckpt, DEVICE)
    out = {}
    for cond in CONDS:
        Xc = build_condition(X, cond)
        pred = RE.logits_of(model, Xc).argmax(1).cpu().numpy()
        mm = common.full_metrics(y_np, pred)
        worst = min(common.EXPECTED_CLASSES,
                   key=lambda c: mm["per_class"][c]["recall"])
        out[cond] = {"accuracy": round(mm["accuracy"], 4),
                    "f1_macro": round(mm["f1_macro"], 4),
                    "worst_class": worst,
                    "normal_recall": round(
                        mm["per_class"]["Normal"]["recall"], 4)}
    del model
    torch.cuda.empty_cache()
    return out


def t_stats(d):
    n = len(d)
    mean, std = float(d.mean()), float(d.std(ddof=1))
    se = std / np.sqrt(n)
    t975 = {3: 3.182, 4: 2.776, 5: 2.571}.get(n, 2.0)
    return {"n": n, "mean": round(mean, 4), "std": round(std, 4),
            "ci95": [round(mean - t975 * se, 4),
                     round(mean + t975 * se, 4)],
            "p_delta_le_0": round(float((d <= 0).mean()), 4)}


def main():
    common.set_seed(42)
    for seed in NEW_SEEDS:
        p = ckpt_path("e7_caug", seed)
        if os.path.exists(p):
            print(f"[skip] e7_caug s{seed} exists", flush=True)
            continue
        t0 = time.time()
        print(f"\n===== training e7_caug s{seed} =====", flush=True)
        run_training_p3(model_name=f"e7_caug_s{seed}", seed=seed, **SPEC)
        print(f"[timing] s{seed} wall={time.time()-t0:.0f}s", flush=True)

    X, y = RE.load_split_tensors(DATA, "test", DEVICE)
    y_np = np.asarray(y)
    rows = []
    for model in ("e7_caug", "ms_rot_se_focal"):
        for seed in (42,) + NEW_SEEDS:
            p = ckpt_path(model, seed)
            if not os.path.exists(p):
                print(f"[WARN] missing {p}", flush=True)
                continue
            res = evaluate_ckpt(p, X, y_np)
            rows.append({"model": model, "seed": seed,
                         "checkpoint": os.path.relpath(
                             p, p3_paths.PROJECT_ROOT), **res})
            print(f"[seed] {model:16s} s{seed} " + " ".join(
                f"{c}={res[c]['accuracy']}" for c in CONDS), flush=True)

    # per-model seed statistics with 95% CI (t-dist)
    summary = {}
    for model in ("e7_caug", "ms_rot_se_focal"):
        summary[model] = {}
        for cond in CONDS:
            a = np.array([r[cond]["accuracy"] for r in rows
                          if r["model"] == model])
            n = len(a)
            mean, std = float(a.mean()), float(a.std(ddof=1))
            se = std / np.sqrt(n)
            t975 = {3: 3.182, 4: 2.776, 5: 2.571}.get(n, 2.0)
            summary[model][cond] = {
                "n": n, "mean": round(mean, 4), "std": round(std, 4),
                "ci95": [round(mean - t975 * se, 4),
                         round(mean + t975 * se, 4)]}
    paired = {}
    for cond in CONDS:
        a = {r["seed"]: r[cond]["accuracy"] for r in rows
             if r["model"] == "e7_caug"}
        b = {r["seed"]: r[cond]["accuracy"] for r in rows
             if r["model"] == "ms_rot_se_focal"}
        seeds = sorted(set(a) & set(b))
        d = np.array([a[s] - b[s] for s in seeds])
        paired[cond] = {"seeds": seeds, **t_stats(d)}

    out_csv = os.path.join(p3_paths.P3_RESULTS,
                          "seed_stats_e7caug.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        hdr = ["model", "seed", "checkpoint"]
        for c in CONDS:
            hdr += [f"{c}_acc", f"{c}_f1m", f"{c}_normal"]
        w.writerow(hdr)
        for r in rows:
            line = [r["model"], r["seed"], r["checkpoint"]]
            for c in CONDS:
                line += [r[c]["accuracy"], r[c]["f1_macro"],
                        r[c]["normal_recall"]]
            w.writerow(line)
    out_json = os.path.join(p3_paths.P3_RESULTS,
                           "seed_stats_e7caug.json")
    with open(out_json, "w") as f:
        json.dump({"config": {"purpose": "seed reliability measurement "
                                         "(selection was valid-based)",
                             "spec": SPEC, "new_seeds": list(NEW_SEEDS),
                             "conditions": list(CONDS)},
                   "rows": rows, "summary": summary,
                   "paired_e7caug_minus_e7": paired}, f, indent=2)
    print("\n=== SEED SUMMARY (e7_caug vs E7) ===", flush=True)
    print(json.dumps({"summary": summary, "paired": paired},
                     indent=2), flush=True)
    print(f"saved {out_csv} and {out_json}", flush=True)


if __name__ == "__main__":
    main()