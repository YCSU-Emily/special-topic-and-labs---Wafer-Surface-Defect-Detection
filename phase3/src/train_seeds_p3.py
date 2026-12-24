#!/usr/bin/env python
"""
train_seeds_p3.py — Phase 3-A5: seed-reliability verification for the
A4 winner (ms_nose_rot_caug) and its E7 control.

Selection was already done on VALID (rule 6); this script only MEASURES
seed variance on test for reporting (same pattern as Phase 2
seed_statistics.json — measurement, not selection).

  * Trains ms_nose_rot_caug seeds 43-46 (seed 42 = existing A3 run).
  * E7 control seeds: s42 = models/ms_rot_se_focal_best.pth (Phase 1),
    s43-46 = phase2/models/ms_rot_se_focal_s{seed}_best.pth (Phase 2,
    already trained — no retraining needed).
  * Per seed: test accuracy + macro F1 on {clean, contrast_x0.7}.
  * Paired per-seed deltas (caug - E7) with mean/std; 95% CI via t-dist.

Outputs: phase3/results/seed_stats_contrast_aug.json / .csv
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
from contrast_preprocessing import contrast

DEVICE = common.get_device()
DATA = common.DEFAULT_DATA_ROOT
SPEC = dict(model_type="hybrid_ms", loss="ce", augment_rotation=True,
            model_kwargs={"use_se": False}, contrast_jitter=0.5)
NEW_SEEDS = (43, 44, 45, 46)


def ckpt_path(model, seed):
    if model == "ms_nose_rot_caug":
        if seed == 42:
            return os.path.join(p3_paths.P3_MODELS,
                               "ms_nose_rot_caug_best.pth")
        return os.path.join(p3_paths.P3_MODELS,
                            f"ms_nose_rot_caug_s{seed}_best.pth")
    # E7 control
    if seed == 42:
        return os.path.join(p3_paths.P1_MODELS, "ms_rot_se_focal_best.pth")
    return os.path.join(p3_paths.P2_MODELS,
                       f"ms_rot_se_focal_s{seed}_best.pth")


def evaluate_ckpt(path, X, y_np):
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    model = common.build_model_from_ckpt(ckpt, DEVICE)
    out = {}
    for cond, Xc in (("clean", X), ("contrast_x0.7", contrast(X, 0.7))):
        pred = RE.logits_of(model, Xc).argmax(1).cpu().numpy()
        mm = common.full_metrics(y_np, pred)
        out[cond] = {"accuracy": round(mm["accuracy"], 4),
                     "f1_macro": round(mm["f1_macro"], 4),
                     "normal_recall": round(
                         mm["per_class"]["Normal"]["recall"], 4)}
    del model
    torch.cuda.empty_cache()
    return out


def main():
    common.set_seed(42)
    # ---- train seeds 43-46 (skip if checkpoint already exists) ----
    for seed in NEW_SEEDS:
        p = ckpt_path("ms_nose_rot_caug", seed)
        if os.path.exists(p):
            print(f"[skip] ms_nose_rot_caug s{seed} exists", flush=True)
            continue
        t0 = time.time()
        print(f"\n===== training ms_nose_rot_caug s{seed} =====", flush=True)
        run_training_p3(model_name=f"ms_nose_rot_caug_s{seed}",
                        seed=seed, **SPEC)
        print(f"[timing] s{seed} wall={time.time()-t0:.0f}s", flush=True)

    # ---- evaluate all seeds on test (measurement, not selection) ----
    X, y = RE.load_split_tensors(DATA, "test", DEVICE)
    y_np = np.asarray(y)
    rows = []
    for model in ("ms_nose_rot_caug", "ms_rot_se_focal"):
        for seed in (42,) + NEW_SEEDS:
            p = ckpt_path(model, seed)
            if not os.path.exists(p):
                print(f"[WARN] missing {p}", flush=True)
                continue
            res = evaluate_ckpt(p, X, y_np)
            rows.append({"model": model, "seed": seed,
                         "checkpoint": os.path.relpath(p,
                                                       p3_paths.PROJECT_ROOT),
                         **res})
            print(f"[seed] {model:18s} s{seed} "
                  f"clean={res['clean']['accuracy']} "
                  f"x0.7={res['contrast_x0.7']['accuracy']}", flush=True)

    # ---- seed statistics + paired deltas ----
    def stats(model, cond):
        a = np.array([r[cond]["accuracy"] for r in rows if r["model"] == model])
        n = len(a)
        mean, std = float(a.mean()), float(a.std(ddof=1))
        se = std / np.sqrt(n)
        t975 = {3: 3.182, 4: 2.776, 5: 2.571}[n] if n in (3, 4, 5) else 2.0
        return {"n": n, "mean": round(mean, 4), "std": round(std, 4),
                "ci95": [round(mean - t975 * se, 4),
                        round(mean + t975 * se, 4)]}

    paired = {}
    for cond in ("clean", "contrast_x0.7"):
        a = {r["seed"]: r[cond]["accuracy"] for r in rows
             if r["model"] == "ms_nose_rot_caug"}
        b = {r["seed"]: r[cond]["accuracy"] for r in rows
             if r["model"] == "ms_rot_se_focal"}
        common_seeds = sorted(set(a) & set(b))
        d = np.array([a[s] - b[s] for s in common_seeds])
        n = len(d)
        mean, std = float(d.mean()), float(d.std(ddof=1))
        se = std / np.sqrt(n)
        t975 = {3: 3.182, 4: 2.776, 5: 2.571}[n] if n in (3, 4, 5) else 2.0
        paired[cond] = {
            "seeds": common_seeds,
            "delta_mean_caug_minus_e7": round(mean, 4),
            "delta_std": round(std, 4),
            "delta_ci95": [round(mean - t975 * se, 4),
                           round(mean + t975 * se, 4)],
            "p_delta_le_0": round(float((d <= 0).mean()), 4),
        }

    summary = {
        "ms_nose_rot_caug": {c: stats("ms_nose_rot_caug", c)
                             for c in ("clean", "contrast_x0.7")},
        "ms_rot_se_focal": {c: stats("ms_rot_se_focal", c)
                           for c in ("clean", "contrast_x0.7")},
        "paired_caug_minus_e7": paired,
    }
    out_csv = os.path.join(p3_paths.P3_RESULTS,
                          "seed_stats_contrast_aug.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "seed", "clean_acc", "clean_f1m",
                    "x0.7_acc", "x0.7_f1m", "x0.7_normal_recall",
                    "checkpoint"])
        for r in rows:
            w.writerow([r["model"], r["seed"], r["clean"]["accuracy"],
                        r["clean"]["f1_macro"],
                        r["contrast_x0.7"]["accuracy"],
                        r["contrast_x0.7"]["f1_macro"],
                        r["contrast_x0.7"]["normal_recall"],
                        r["checkpoint"]])
    out_json = os.path.join(p3_paths.P3_RESULTS,
                           "seed_stats_contrast_aug.json")
    with open(out_json, "w") as f:
        json.dump({"config": {"purpose": "seed reliability measurement "
                                         "(selection was valid-based)",
                             "spec": SPEC, "new_seeds": list(NEW_SEEDS)},
                   "rows": rows, "summary": summary}, f, indent=2)
    print("\n=== SEED SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"saved {out_csv} and {out_json}", flush=True)


if __name__ == "__main__":
    main()