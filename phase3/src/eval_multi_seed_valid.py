#!/usr/bin/env python
"""
eval_multi_seed_valid.py — Phase 3-A6: multi-seed VALID re-evaluation of
the top-2 A4 candidates, to resolve the single-seed valid vs test ranking
divergence WITHIN the rule-6 protocol (selection set = validation only).

Context: A4's declared selection rule (mean valid acc over {clean, x0.7,
x0.5}, single seed 42) ranked ms_nose_rot_caug #1 (0.9872) over e7_caug
(0.9801); the test table (reported for all models, not used for selection)
showed e7_caug higher. Single-seed valid differences of ~5 images are a
known-weak estimator. Remedy: re-rank the top-2 candidates by 5-seed VALID
mean under the SAME declared rule. No test data enters this decision.

Candidates: e7_caug, ms_nose_rot_caug (seeds 42-46; checkpoints exist).
Sanity: s42 valid numbers must reproduce A4 contrast_aug_results.json.

Outputs: phase3/results/multi_seed_valid_selection.csv / .json
"""
import csv
import json
import os

import numpy as np
import torch

import p3_paths
import common
import research_eval as RE
from contrast_preprocessing import contrast
from eval_contrast_aug import load_model_p3

DEVICE = common.get_device()
DATA = common.DEFAULT_DATA_ROOT
MODELS = ("e7_caug", "ms_nose_rot_caug")
SEEDS = (42, 43, 44, 45, 46)
CONDS = ("clean", "contrast_x0.7", "contrast_x0.5")


def ckpt_path(name, seed):
    if seed == 42:
        return os.path.join(p3_paths.P3_MODELS, f"{name}_best.pth")
    return os.path.join(p3_paths.P3_MODELS, f"{name}_s{seed}_best.pth")


def main():
    common.set_seed(42)
    X, y = RE.load_split_tensors(DATA, "valid", DEVICE)
    y_np = np.asarray(y)
    cond_tensors = {"clean": X, "contrast_x0.7": contrast(X, 0.7),
                    "contrast_x0.5": contrast(X, 0.5)}

    rows = []
    for name in MODELS:
        for seed in SEEDS:
            p = ckpt_path(name, seed)
            if not os.path.exists(p):
                print(f"[WARN] missing {p}", flush=True)
                continue
            model, _, _ = load_model_p3(name, DEVICE)
            # load_model_p3 resolves by name, not seed -> load explicitly
            ckpt = torch.load(p, map_location=DEVICE, weights_only=False)
            model = common.build_model_from_ckpt(ckpt, DEVICE)
            accs = {}
            for cond in CONDS:
                pred = RE.logits_of(model, cond_tensors[cond]) \
                         .argmax(1).cpu().numpy()
                mm = common.full_metrics(y_np, pred)
                accs[cond] = round(mm["accuracy"], 4)
            score = round(float(np.mean(list(accs.values()))), 4)
            rows.append({"model": name, "seed": seed, **accs,
                         "selection_score_mean3": score,
                         "checkpoint": os.path.relpath(
                             p, p3_paths.PROJECT_ROOT)})
            print(f"[valid] {name:18s} s{seed} " +
                  " ".join(f"{c}={accs[c]}" for c in CONDS) +
                  f" score={score}", flush=True)
            del model
            torch.cuda.empty_cache()

    # aggregate per model
    summary = {}
    for name in MODELS:
        sub = [r for r in rows if r["model"] == name]
        if not sub:
            continue
        scores = np.array([r["selection_score_mean3"] for r in sub])
        summary[name] = {
            "n_seeds": len(sub),
            "score_mean": round(float(scores.mean()), 4),
            "score_std": round(float(scores.std(ddof=1)), 4),
            **{f"{c}_mean": round(float(np.mean(
                [r[c] for r in sub])), 4) for c in CONDS},
        }
    ranking = sorted(summary.items(), key=lambda kv: -kv[1]["score_mean"])

    # sanity vs A4 single-seed valid (s42 must reproduce)
    a4_path = os.path.join(p3_paths.P3_RESULTS, "contrast_aug_results.json")
    sanity = {"checked": False}
    if os.path.exists(a4_path):
        a4 = json.load(open(a4_path))
        a4v = {(r["model"], r["condition"]): r["accuracy"] for r in a4["rows"]
               if r["split"] == "valid"}
        mism = []
        for r in rows:
            if r["seed"] != 42:
                continue
            for c in CONDS:
                ref = a4v.get((r["model"], c))
                if ref is not None and abs(ref - r[c]) > 1e-9:
                    mism.append((r["model"], c, r[c], ref))
        sanity = {"checked": True, "n_mismatch": len(mism),
                  "mismatches": mism}

    out_csv = os.path.join(p3_paths.P3_RESULTS,
                          "multi_seed_valid_selection.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    out_json = os.path.join(p3_paths.P3_RESULTS,
                           "multi_seed_valid_selection.json")
    with open(out_json, "w") as f:
        json.dump({"config": {"rule": "mean valid acc over {clean, x0.7, "
                                        "x0.5}, 5 seeds; test NOT used",
                             "seeds": list(SEEDS), "conds": list(CONDS)},
                   "rows": rows, "summary": summary,
                   "ranking_by_valid_5seed": [n for n, _ in ranking],
                   "sanity_vs_a4_s42": sanity}, f, indent=2)
    print("\n=== MULTI-SEED VALID SELECTION ===", flush=True)
    for n, s in ranking:
        print(f"  {n:18s} score={s['score_mean']} ±{s['score_std']} "
              f"clean={s['clean_mean']} x0.7={s['contrast_x0.7_mean']} "
              f"x0.5={s['contrast_x0.5_mean']}", flush=True)
    print(f"sanity vs A4 s42: {sanity}", flush=True)
    print(f"saved {out_csv} and {out_json}", flush=True)


if __name__ == "__main__":
    main()