#!/usr/bin/env python
"""
stats_seed_reliability.py — Task 2: statistical reliability of the
702-image test set and the E1 vs E7 comparison across 5 seeds.

PROTOCOL NOTE: seeds 43-46 were trained with the identical Phase-1
protocol (best-by-VALIDATION inside each run). These runs measure
reliability; they are NOT used to re-select models on the test set.

Outputs (phase2/results/):
  seed_test_predictions.npz  — per-seed per-image predictions + filenames
  seed_statistics.json       — seed-level means/CIs, image-bootstrap CIs,
                               paired bootstrap E7 vs E1, per-class recall
  error_analysis_e1_e7.csv   — per-image vote counts and category
"""
import csv
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets

import p2_paths  # noqa: F401
import common
import research_eval as RE

DEVICE = common.get_device()
DATA = common.DEFAULT_DATA_ROOT
SEEDS = [42, 43, 44, 45, 46]
MODELS = {"E1_hybrid": "hybrid", "E7_ms_rot_se_focal": "ms_rot_se_focal"}
N_BOOT = 10000
RNG = np.random.default_rng(12345)


def ckpt_path(model_key, seed):
    if seed == 42:  # Phase-1 checkpoint (read-only)
        return os.path.join(common.MODELS_DIR, f"{model_key}_best.pth")
    return os.path.join(p2_paths.P2_MODELS, f"{model_key}_s{seed}_best.pth")


def macro_f1(y_true, y_pred, n_classes=9):
    f1s = []
    for c in range(n_classes):
        tp = ((y_pred == c) & (y_true == c)).sum()
        fp = ((y_pred == c) & (y_true != c)).sum()
        fn = ((y_pred != c) & (y_true == c)).sum()
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1s.append(2 * prec * rec / max(1e-12, prec + rec))
    return float(np.mean(f1s))


def t_ci(vals):
    """95% CI via t-distribution (scipy)."""
    from scipy import stats
    v = np.asarray(vals, dtype=float)
    m = v.mean()
    if len(v) < 2:
        return m, (float("nan"), float("nan"))
    se = v.std(ddof=1) / np.sqrt(len(v))
    half = stats.t.ppf(0.975, len(v) - 1) * se
    return float(m), (float(m - half), float(m + half))


def image_bootstrap_ci(y_true, preds_list, stat_fn, n_boot=N_BOOT):
    """Paired-or-single image bootstrap; preds_list: list of pred arrays
    (one per seed). Returns (point, lo, hi) of the MEAN-over-seeds stat."""
    n = len(y_true)
    stats_per_seed = [stat_fn(y_true, p) for p in preds_list]
    point = float(np.mean(stats_per_seed))
    boots = np.empty(n_boot)
    idx = RNG.integers(0, n, size=(n_boot, n))
    for b in range(n_boot):
        yb = y_true[idx[b]]
        boots[b] = np.mean([stat_fn(yb, p[idx[b]]) for p in preds_list])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def main():
    common.set_seed(42)
    ds = datasets.ImageFolder(os.path.join(DATA, "test"),
                              transform=common.get_transforms(False))
    assert ds.classes == common.EXPECTED_CLASSES
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4)
    xs, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            xs.append(x.to(DEVICE))
            ys.append(y.numpy())
    X = torch.cat(xs)
    y = np.concatenate(ys)
    paths = [p for p, _ in ds.samples]
    print(f"test n={len(y)}", flush=True)

    # ---- evaluate every (model, seed) checkpoint ----
    preds_store = {}
    for mkey, mfile in MODELS.items():
        for seed in SEEDS:
            p = ckpt_path(mfile, seed)
            if not os.path.exists(p):
                print(f"MISSING {p}", flush=True)
                continue
            ckpt = torch.load(p, map_location=DEVICE, weights_only=False)
            model = common.build_model_from_ckpt(ckpt, DEVICE)
            pr = RE.logits_of(model, X).argmax(1).cpu().numpy()
            preds_store[(mkey, seed)] = pr
            acc = float((pr == y).mean())
            f1 = macro_f1(y, pr)
            print(f"[eval] {mkey} seed={seed}: acc={acc:.4f} f1m={f1:.4f} "
                  f"(ckpt val={ckpt.get('val_accuracy'):.4f})", flush=True)
            del model

    np.savez(os.path.join(p2_paths.P2_RESULTS,
                          "seed_test_predictions.npz"),
             y=y, paths=np.array(paths),
             **{f"{k[0]}_s{k[1]}": v for k, v in preds_store.items()})

    out = {"n_test": int(len(y)), "n_seeds": len(SEEDS),
           "bootstrap": {"n_boot": N_BOOT, "rng_seed": 12345}}

    # ---- seed-level stats + CIs ----
    for mkey in MODELS:
        accs, f1s = [], []
        for seed in SEEDS:
            pr = preds_store.get((mkey, seed))
            if pr is None:
                continue
            accs.append(float((pr == y).mean()))
            f1s.append(macro_f1(y, pr))
        m_acc, ci_acc = t_ci(accs)
        m_f1, ci_f1 = t_ci(f1s)
        out[mkey] = {
            "per_seed_acc": [round(a, 4) for a in accs],
            "acc_mean": round(m_acc, 4),
            "acc_ci95_seedlevel": [round(ci_acc[0], 4), round(ci_acc[1], 4)],
            "acc_std_seedlevel": round(float(np.std(accs, ddof=1)), 4),
            "f1m_mean": round(m_f1, 4),
            "f1m_ci95_seedlevel": [round(ci_f1[0], 4), round(ci_f1[1], 4)],
        }
        # image-bootstrap CI (mean over seeds)
        plist = [preds_store[(mkey, s)] for s in SEEDS
                 if (mkey, s) in preds_store]
        p_acc, lo, hi = image_bootstrap_ci(
            y, plist, lambda yt, p: float((p == yt).mean()))
        p_f1, flo, fhi = image_bootstrap_ci(y, plist, macro_f1)
        out[mkey]["acc_ci95_imagebootstrap"] = [round(lo, 4), round(hi, 4)]
        out[mkey]["f1m_ci95_imagebootstrap"] = [round(flo, 4), round(fhi, 4)]
        # per-class recall mean/std across seeds
        per_class = {}
        for c, cname in enumerate(common.EXPECTED_CLASSES):
            recs = []
            for p in plist:
                mask = y == c
                recs.append(float((p[mask] == c).mean()))
            per_class[cname] = {"mean": round(float(np.mean(recs)), 4),
                                "std": round(float(np.std(recs, ddof=1)), 4)}
        out[mkey]["per_class_recall"] = per_class
        print(f"[stats] {mkey}: acc={m_acc:.4f} "
              f"CI_seed={ci_acc} CI_img=[{lo:.4f},{hi:.4f}]", flush=True)

    # ---- paired bootstrap E7 vs E1 ----
    e1 = [preds_store[("E1_hybrid", s)] for s in SEEDS
          if ("E1_hybrid", s) in preds_store]
    e7 = [preds_store[("E7_ms_rot_se_focal", s)] for s in SEEDS
          if ("E7_ms_rot_se_focal", s) in preds_store]
    if e1 and e7:
        n_min = min(len(e1), len(e7))
        e1, e7 = e1[:n_min], e7[:n_min]
        deltas_seed = [float((a == y).mean()) - float((b == y).mean())
                        for a, b in zip(e7, e1)]  # E7 - E1 per seed
        m_d, ci_d = t_ci(deltas_seed)
        n = len(y)
        boots = np.empty(N_BOOT)
        idx = RNG.integers(0, n, size=(N_BOOT, n))
        for b in range(N_BOOT):
            yb = y[idx[b]]
            boots[b] = np.mean([float((a[idx[b]] == yb).mean())
                               - float((b2[idx[b]] == yb).mean())
                               for a, b2 in zip(e7, e1)])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out["paired_E7_minus_E1"] = {
            "per_seed_delta": [round(d, 4) for d in deltas_seed],
            "delta_mean": round(m_d, 4),
            "delta_ci95_seedlevel": [round(ci_d[0], 4), round(ci_d[1], 4)],
            "delta_ci95_imagebootstrap": [round(float(lo), 4),
                                          round(float(hi), 4)],
            "P_delta_le_0": round(float((boots <= 0).mean()), 4),
            "note": "paired by seed AND by test image; delta = E7 - E1",
        }
        print(f"[paired] E7-E1 delta={m_d:.4f} "
              f"CI_img=[{lo:.4f},{hi:.4f}] P(<=0)={(boots <= 0).mean():.3f}",
              flush=True)

    # ---- error analysis E1 vs E7 (vote across seeds) ----
    votes_e1 = np.sum([preds_store[("E1_hybrid", s)] == y
                      for s in SEEDS
                      if ("E1_hybrid", s) in preds_store], axis=0)
    votes_e7 = np.sum([preds_store[("E7_ms_rot_se_focal", s)] == y
                       for s in SEEDS
                       if ("E7_ms_rot_se_focal", s) in preds_store], axis=0)
    n_se = len([s for s in SEEDS if ("E1_hybrid", s) in preds_store])

    def cat(v1, v7):
        if v1 == n_se and v7 == n_se:
            return "both_correct"
        if v1 > v7:
            return "e1_only"
        if v7 > v1:
            return "e7_only"
        return "both_wrong" if v1 == 0 else "tie_mixed"

    rows = []
    counts = {}
    for i, p in enumerate(paths):
        c = cat(int(votes_e1[i]), int(votes_e7[i]))
        counts[c] = counts.get(c, 0) + 1
        if c in ("e1_only", "e7_only", "both_wrong", "tie_mixed"):
            rows.append({"path": os.path.relpath(p, DATA),
                         "true_class": common.EXPECTED_CLASSES[y[i]],
                         "e1_correct_votes": int(votes_e1[i]),
                         "e7_correct_votes": int(votes_e7[i]),
                         "category": c})
    with open(os.path.join(p2_paths.P2_RESULTS,
                           "error_analysis_e1_e7.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "true_class",
                                          "e1_correct_votes",
                                          "e7_correct_votes", "category"])
        w.writeheader()
        w.writerows(rows)
    out["error_analysis_votes"] = {"n_seeds_used": n_se,
                                   "categories": counts}
    # per-class breakdown of the disagreement categories
    per_class_dis = {}
    for r in rows:
        if r["category"] in ("e1_only", "e7_only"):
            key = (r["category"], r["true_class"])
            per_class_dis["/".join(key)] = per_class_dis.get(
                "/".join(key), 0) + 1
    out["error_analysis_votes"]["by_class"] = per_class_dis
    print(f"[errors] categories={counts}", flush=True)

    with open(os.path.join(p2_paths.P2_RESULTS,
                           "seed_statistics.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("saved seed_statistics.json + seed_test_predictions.npz "
          "+ error_analysis_e1_e7.csv", flush=True)


if __name__ == "__main__":
    main()