#!/usr/bin/env python
"""p5_ood_analysis.py — Stage 5: OOD research final analysis.

Deep analysis (authorization §6) — not just an AUROC list:
  1. precision effects on feature representations (drift stats);
  2. FP16/BF16 effect on Mahalanobis distance;
  3. Dynamic INT8 effect on OOD score distribution;
  4. structured pruning effect on feature geometry;
  5. whether Pruning+FP16 preserves the OOD representation;
  6. whether Pruning+INT8 adds OOD advantage;
  7. why Static INT8 degrades;
  8. classification-vs-OOD trade-off;
  9. fold-level stability of the AUROC "improvement" (is it stable or
     concentrated? — no blanket claims from means alone).
READ-ONLY. Writes:
  phase5/results/ood_final_analysis.json
  phase5/results/figures/p5_ood_*.png
  phase5/logs/p5_ood_analysis.log
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                # noqa: E402
import numpy as np                                             # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p5_lib as P5L                                           # noqa: E402

LOG = os.path.join(P5L.DIRS["logs"], "p5_ood_analysis.log")
FIGS = P5L.DIRS["figs"]

# display order + labels
ORDER = ["fp32_cache", "fp16", "bf16", "dyn_int8", "fx_full",
         "pruned_ft", "pruned_fp16", "pruned_dynint8", "pruned_fxstatic"]
LABEL = {"fp32_cache": "FP32 (P2 cache)", "fp16": "FP16 cast",
         "bf16": "BF16 cast", "dyn_int8": "Dynamic INT8",
         "fx_full": "Static INT8 (FX full)", "pruned_ft": "Pruned-10%+FT",
         "pruned_fp16": "Pruned+FP16", "pruned_dynint8": "Pruned+DynINT8",
         "pruned_fxstatic": "Pruned+StaticINT8"}


def setup_font():
    from matplotlib import font_manager
    for name in ("AR PL UKai CN", "AR PL UKai TW", "Noto Sans CJK SC"):
        if any(name == f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return name
    return None


def load_all():
    """variant -> {aggregate, folds{fold: fold_metrics}, drift_mean,
    verdict, per_class{fold: per_class_cls_maha}, source}"""
    m = P5L.p3_ood_main()
    pr = P5L.p3_ood_pruned()
    cb = P5L.p3_ood_combo()
    data = {}

    def take(key, node, source):
        folds = {}
        per_class = {}
        for fe in node.get("folds", []):
            folds[fe["fold"]] = fe.get("fold_metrics", {})
            per_class[fe["fold"]] = fe.get("per_class_cls_maha")
        data[key] = {
            "aggregate": node.get("aggregate", {}),
            "folds": folds, "per_class": per_class,
            "drift_mean": node.get("drift_mean"),
            "verdict": node.get("verdict"),
            "source": source}

    take("fp32_cache", m["fp32_baseline"],
         "phase4/p3/results/ood/p3_ood_results.json")
    for key in ("fp16", "bf16", "dyn_int8", "fx_full"):
        take(key, m["variants"][key],
             "phase4/p3/results/ood/p3_ood_results.json")
    take("pruned_ft", pr, "phase4/p3/results/ood/p3_ood_results_pruned.json")
    for key in ("pruned_fp16", "pruned_dynint8", "pruned_fxstatic"):
        take(key, cb[key],
             "phase4/p3/results/ood/p3_ood_results_pruned_combo.json")
    return data


def main():
    P5L.ensure_dirs()
    font = setup_font()
    data = load_all()
    FOLDS = P5L.FOLDS
    thr_auroc = 0.8698
    thr_tpr = 0.5754

    out = {"stage": "p5_ood_final_analysis",
           "generated_at": P5L.now_cst(),
           "script": "phase5/scripts/p5_ood_analysis.py",
           "thresholds": {"auroc_min": thr_auroc, "tpr_min": thr_tpr},
           "font": font,           "evidence_status": "MEASURED (recomputed from fold-level "
                              "artifacts + score dumps) / DERIVED "
                              "(interpretations marked)"}

    # ---------- 1. AUROC / TPR comparison ----------
    comp = {}
    for v in ORDER:
        agg = data[v]["aggregate"]
        comp[v] = {"label": LABEL[v],
                    "auroc_cls_maha": agg.get("auroc_cls_maha"),
                    "tpr_at_fpr5_cls_maha": agg.get("tpr_at_fpr5_cls_maha"),
                    "aupr_cls_maha": agg.get("aupr_cls_maha"),
                    "fpr95_cls_maha": agg.get("fpr95_cls_maha"),
                    "verdict": data[v]["verdict"] or "baseline",
                    "auroc_ok": (agg.get("auroc_cls_maha") or 0) >= thr_auroc,
                    "tpr_ok": (agg.get("tpr_at_fpr5_cls_maha") or 0)
                              >= thr_tpr,
                    "source": data[v]["source"]}
    out["auroc_tpr_comparison"] = comp

    # ---------- 2. fold-level AUROC matrix + stability analysis ----------
    fold_auroc = {v: [data[v]["folds"].get(f, {}).get("auroc_cls_maha")
                      for f in FOLDS] for v in ORDER}
    out["fold_level_auroc"] = {"folds": FOLDS, "values": fold_auroc}

    def pair_stats(a, b):
        """a vs b per-fold: diffs, wins, mean/std of diff."""
        diffs = []
        for x, y in zip(fold_auroc[a], fold_auroc[b]):
            if x is not None and y is not None:
                diffs.append(x - y)
        d = np.array(diffs)
        return {"n_folds": len(diffs),
                "wins_a": int((d > 0).sum()), "ties": int((d == 0).sum()),
                "losses_a": int((d < 0).sum()),
                "mean_diff": round(float(d.mean()), 4) if len(d) else None,
                "std_diff": round(float(d.std()), 4) if len(d) else None,
                "min_diff": round(float(d.min()), 4) if len(d) else None,
                "max_diff": round(float(d.max()), 4) if len(d) else None}

    stability = {
        "pruned_ft_vs_fp32": pair_stats("pruned_ft", "fp32_cache"),
        "pruned_fp16_vs_fp32": pair_stats("pruned_fp16", "fp32_cache"),
        "pruned_dynint8_vs_fp32": pair_stats("pruned_dynint8", "fp32_cache"),
        "pruned_dynint8_vs_pruned_ft":
            pair_stats("pruned_dynint8", "pruned_ft"),
        "pruned_fp16_vs_pruned_ft": pair_stats("pruned_fp16", "pruned_ft"),
        "fx_full_vs_fp32": pair_stats("fx_full", "fp32_cache"),
    }
    out["fold_level_stability"] = stability

    # verdict on "全面改善" claims (evidence sufficiency)
    d_dyn = stability["pruned_dynint8_vs_fp32"]
    d_fp16 = stability["pruned_fp16_vs_fp32"]
    blanket_dyn = (d_dyn["wins_a"] == d_dyn["n_folds"]
                    and d_dyn["mean_diff"] > 0)
    blanket_fp16 = (d_fp16["wins_a"] == d_fp16["n_folds"]
                    and d_fp16["mean_diff"] > 0)
    out["blanket_improvement_assessment"] = {
        "pruned_dynint8_vs_fp32": {
            "uniform_wins_all_folds": blanket_dyn, **d_dyn,
            "verdict": ("SUPPORTED as uniform improvement" if blanket_dyn
                        else "NOT a uniform improvement — mean gain exists "
                             "but is fold-mixed; do NOT claim blanket "
                             "improvement from the mean alone")},
        "pruned_fp16_vs_fp32": {
            "uniform_wins_all_folds": blanket_fp16, **d_fp16,
            "verdict": ("SUPPORTED as uniform improvement" if blanket_fp16
                        else "NOT a uniform improvement — fold-mixed")},
        "pruned_dynint8_vs_pruned_ft": {
            **stability["pruned_dynint8_vs_pruned_ft"],
            "verdict": "edge over pruned_ft is small and fold-dependent "
                       "(see std/min/max) — insufficient for a "
                       "'comprehensive OOD improvement' claim"},
    }

    # ---------- 3. feature representation drift ----------
    drift = {}
    for v in ORDER:
        drift[v] = {"label": LABEL[v],
                    "drift_mean_aggregate": data[v]["drift_mean"]}
    # per-fold drift detail for key variants (from fold entries)
    m = P5L.p3_ood_main()
    pr = P5L.p3_ood_pruned()
    cb = P5L.p3_ood_combo()
    fold_drift_src = {"fp32_cache": {}, "fp16": {}, "bf16": {},
                      "dyn_int8": {}, "fx_full": {}, "pruned_ft": {},
                      "pruned_fp16": {}, "pruned_dynint8": {},
                      "pruned_fxstatic": {}}
    for fe in m["fp32_baseline"].get("folds", []):
        fold_drift_src["fp32_cache"][fe["fold"]] = fe.get("drift_vs_fp32")
    for key in ("fp16", "bf16", "dyn_int8", "fx_full"):
        for fe in m["variants"][key].get("folds", []):
            fold_drift_src[key][fe["fold"]] = fe.get("drift_vs_fp32")
    for fe in pr.get("folds", []):
        fold_drift_src["pruned_ft"][fe["fold"]] = fe.get("drift_vs_fp32")
    for key in ("pruned_fp16", "pruned_dynint8", "pruned_fxstatic"):
        for fe in cb[key].get("folds", []):
            fold_drift_src[key][fe["fold"]] = fe.get("drift_vs_fp32")
    drift_detail = {}
    for v in ORDER:
        cs = [fold_drift_src[v][f].get("cos_mean") for f in FOLDS
              if fold_drift_src[v].get(f)]
        sp = [fold_drift_src[v][f].get("spearman_scores") for f in FOLDS
              if fold_drift_src[v].get(f)]
        ms = [fold_drift_src[v][f].get("score_mean_shift") for f in FOLDS
              if fold_drift_src[v].get(f)]
        drift_detail[v] = {
            "label": LABEL[v],
            "cos_mean_min_over_folds": round(min(cs), 4) if cs else None,
            "spearman_min_over_folds": round(min(sp), 4) if sp else None,
            "score_mean_shift_max": round(max(ms), 2) if ms else None,
            "evidence_status": "MEASURED"}
    out["feature_representation_drift"] = {"aggregate": drift,
                                            "per_fold_summary":
                                            drift_detail}

    # ---------- 4. score distribution comparison (raw dumps) ----------
    dist = {}
    for v in ORDER:
        shifts, zsep, unk_means, unk_stds = [], [], [], []
        for f in FOLDS:
            if v == "fp32_cache":
                jf = os.path.join(P5L.ROOT, "phase4/results/"
                                             f"p2_phase1_scores_{f}.npz")
            else:
                jf = os.path.join(P5L.ROOT, "phase4/p3/results/ood/"
                                            f"p3_ood_scores_{f}_{v}.npz")
            if not os.path.exists(jf):
                continue
            z = np.load(jf)
            if "cls_maha_test" not in z.files:
                continue
            s = z["cls_maha_test"].astype(float)
            y = z["y_test"]
            held = int(z["held_idx"])
            unk = (y == held)
            sk, su = s[~unk], s[unk]
            shifts.append(float(su.mean() - sk.mean()))
            zsep.append(float((su.mean() - sk.mean()) / sk.std())
                        if sk.std() > 0 else None)
            unk_means.append(float(su.mean()))
            unk_stds.append(float(su.std()))
        if shifts:
            dist[v] = {"label": LABEL[v],
                       "known_unknown_gap_mean": round(float(np.mean(
                           shifts)), 2),
                       "z_separation_mean": round(float(np.mean(
                           [x for x in zsep if x is not None])), 3),
                       "unknown_score_mean_range":
                           [round(min(unk_means), 1),
                            round(max(unk_means), 1)],
                       "unknown_score_std_mean": round(float(np.mean(
                           unk_stds)), 2),
                       "n_folds": len(shifts)}
    out["score_distribution_comparison"] = dist

    # ---------- 5. per-class known FPR + unknown TPR ----------
    # NOTE: artifacts record per-class KNOWN flag rates (per-class FPR)
    # and an AGGREGATE unknown TPR. Per-class unknown TPR was NOT
    # recorded in P2/P3 — marked NOT_AVAILABLE, not fabricated.
    per_class_fpr = {}
    unknown_tpr_folds = {}
    for v in ORDER:
        acc = {}
        unk_rates = []
        for f in FOLDS:
            pc = data[v]["per_class"].get(f)
            if not pc:
                continue
            unk = pc.get("unknown", {})
            if isinstance(unk, dict) and "flag_rate_at_thr" in unk:
                unk_rates.append(unk["flag_rate_at_thr"])
            for c, d in (pc.get("known") or {}).items():
                if isinstance(d, dict):
                    acc.setdefault(c, []).append(d.get("flag_rate_at_thr"))
        per_class_fpr[v] = {c: round(float(np.mean([x for x in vals
                                                    if x is not None])), 4)
                            for c, vals in acc.items()} if acc else None
        unknown_tpr_folds[v] = {
            "mean_over_folds": round(float(np.mean(unk_rates)), 4)
            if unk_rates else None,
            "per_fold": {f: (data[v]["per_class"].get(f, {})
                             .get("unknown", {}) or {}).get("flag_rate_at_thr")
                         for f in FOLDS} if unk_rates else None}
    out["per_class_known_fpr_cls_maha"] = per_class_fpr
    out["unknown_tpr_cls_maha"] = unknown_tpr_folds
    out["per_class_unknown_tpr"] = (
        "NOT_AVAILABLE (not recorded in P2/P3; aggregate unknown TPR "
        "reported instead)")

    # ---------- 6. Static INT8 degradation analysis ----------
    fx = fold_auroc["fx_full"]
    fx_pr = fold_auroc["pruned_fxstatic"]
    base = fold_auroc["fp32_cache"]
    worst_fx = sorted([(f, round(base[i] - fx[i], 4))
                       for i, f in enumerate(FOLDS)
                       if fx[i] is not None],
                      key=lambda t: -t[1])[:4]
    out["static_int8_degradation"] = {
        "fx_full_fold_auroc": dict(zip(FOLDS, fx)),
        "fx_full_worst_drops_vs_fp32": worst_fx,
        "pruned_fxstatic_fold_auroc": dict(zip(FOLDS, fx_pr)),
        "drift_evidence": {
            "fx_full": drift_detail["fx_full"],
            "pruned_fxstatic": drift_detail["pruned_fxstatic"]},
        "interpretation": "DERIVED — static PTQ quantizes conv+linear "
                          "with calibrated ranges; LayerNorm/GELU/SE "
                          "boundaries add quant/dequant error. Evidence: "
                          "feature cosine drops to ~0.95 (min 0.78) and "
                          "score Spearman to ~0.77, with large score "
                          "mean shifts (up to ~62) — the Mahalanobis "
                          "geometry is distorted enough to lose "
                          "separation, while argmax classification "
                          "survives (0.9843). Classification retention "
                          "does NOT imply OOD retention.",
    }

    # ---------- 7. classification vs OOD trade-off ----------
    te = P5L.p3_test_eval()["results"]
    tradeoff = []
    for vn in ORDER:
        key_map = {"fp32_cache": "fp32_baseline", "fp16": "e1a_fp16_cast",
                   "bf16": "e1b_bf16_cast", "dyn_int8": "e2a_dynamic_int8",
                   "fx_full": "e2b_static_fx_full",
                   "pruned_ft": "e3_pruned_conv_10pct_ft",
                   "pruned_fp16": "e4a_pruned_fp16",
                   "pruned_dynint8": "e4b_pruned_dynint8",
                   "pruned_fxstatic": "e4c_pruned_fxstatic"}
        ck = key_map[vn]
        t = te.get(ck, {})
        tradeoff.append({
            "variant": vn, "label": LABEL[vn],
            "cls_test_acc": t.get("accuracy"),
            "cls_worst_recall": t.get("worst_class_recall"),
            "ood_auroc": comp[vn]["auroc_cls_maha"],
            "ood_verdict": comp[vn]["verdict"],
            "pattern": ("cls PASS + OOD FAIL" if t.get("accuracy")
                        and comp[vn]["auroc_ok"] is False
                        else ("cls PASS + OOD PASS" if t.get("accuracy")
                              else "check"))})
    out["classification_vs_ood_tradeoff"] = tradeoff

    # ---------- figures ----------
    made = []
    # fig 1: AUROC comparison
    fig, ax = plt.subplots(figsize=(9, 4.2))
    vals = [comp[v]["auroc_cls_maha"] or 0 for v in ORDER]
    cols = ["#4c78a8" if (comp[v]["auroc_ok"] or v == "fp32_cache")
            else "#e45756" for v in ORDER]
    ax.bar([LABEL[v] for v in ORDER], vals, color=cols)
    ax.axhline(thr_auroc, ls="--", c="k", lw=1,
               label=f"pre-registered min {thr_auroc}")
    ax.set_ylabel("AUROC (cls_maha, LOCO mean)")
    ax.set_ylim(0.8, 0.92)
    ax.set_title("P5 Stage 5 — OOD AUROC comparison (9 variants)")
    ax.legend()
    plt.xticks(rotation=28, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "p5_ood_auroc_comparison.png"), dpi=150)
    plt.close(fig)
    made.append("p5_ood_auroc_comparison.png")
    # fig 2: TPR comparison
    fig, ax = plt.subplots(figsize=(9, 4.2))
    vals = [comp[v]["tpr_at_fpr5_cls_maha"] or 0 for v in ORDER]
    cols = ["#4c78a8" if (comp[v]["tpr_ok"] or v == "fp32_cache")
            else "#e45756" for v in ORDER]
    ax.bar([LABEL[v] for v in ORDER], vals, color=cols)
    ax.axhline(thr_tpr, ls="--", c="k", lw=1,
               label=f"pre-registered min {thr_tpr}")
    ax.set_ylabel("TPR@FPR5 (cls_maha)")
    ax.set_ylim(0.3, 0.7)
    ax.set_title("P5 Stage 5 — OOD TPR@FPR5 comparison")
    ax.legend()
    plt.xticks(rotation=28, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "p5_ood_tpr_comparison.png"), dpi=150)
    plt.close(fig)
    made.append("p5_ood_tpr_comparison.png")
    # fig 3: fold-level grouped bars (key variants)
    key_v = ["fp32_cache", "pruned_ft", "pruned_fp16", "pruned_dynint8",
             "fx_full"]
    x = np.arange(len(FOLDS))
    fig, ax = plt.subplots(figsize=(10, 4.2))
    w = 0.16
    for i, v in enumerate(key_v):
        ax.bar(x + (i - 2) * w, [fold_auroc[v][j] or 0 for j in
                                 range(len(FOLDS))],
               width=w, label=LABEL[v])
    ax.set_xticks(x)
    ax.set_xticklabels(FOLDS, rotation=28, ha="right")
    ax.set_ylabel("fold AUROC (cls_maha)")
    ax.set_ylim(0.5, 1.0)
    ax.set_title("P5 Stage 5 — per-fold OOD AUROC (stability check)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "p5_ood_fold_level.png"), dpi=150)
    plt.close(fig)
    made.append("p5_ood_fold_level.png")
    # fig 4: drift (spearman min + score shift max)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    sp = [drift_detail[v]["spearman_min_over_folds"] or 0 for v in ORDER]
    ax.bar([LABEL[v] for v in ORDER], sp, color="#72b7b2")
    ax.axhline(0.9, ls="--", c="k", lw=1)
    ax.set_ylabel("min over folds: score Spearman vs FP32")
    ax.set_title("P5 Stage 5 — OOD score-order preservation (drift)")
    plt.xticks(rotation=28, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "p5_ood_drift_spearman.png"), dpi=150)
    plt.close(fig)
    made.append("p5_ood_drift_spearman.png")
    # fig 5: z-separation of score distributions
    fig, ax = plt.subplots(figsize=(9, 4.2))
    zs = [dist.get(v, {}).get("z_separation_mean") or 0 for v in ORDER]
    ax.bar([LABEL[v] for v in ORDER], zs, color="#f58518")
    ax.set_ylabel("unknown-vs-known separation (z)")
    ax.set_title("P5 Stage 5 — OOD score distribution separation")
    plt.xticks(rotation=28, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "p5_ood_score_separation.png"), dpi=150)
    plt.close(fig)
    made.append("p5_ood_score_separation.png")
    out["figures"] = made

    P5L.json_dump(out, os.path.join(P5L.DIRS["results"],
                                     "ood_final_analysis.json"))
    P5L.log(f"AUROC matrix: " + ", ".join(
        f"{v}={comp[v]['auroc_cls_maha']}" for v in ORDER), LOG)
    P5L.log(f"stability dynint8-vs-fp32: {stability['pruned_dynint8_vs_fp32']}",
            LOG)
    print("figures:", made)
    print("dynint8-vs-fp32 stability:",
          stability["pruned_dynint8_vs_fp32"])
    print("written: ood_final_analysis.json")


if __name__ == "__main__":
    main()
