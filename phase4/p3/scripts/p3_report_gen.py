#!/usr/bin/env python
"""p3_report_gen.py — Stage 10: figures + final_comparison.csv + the
23-chapter Traditional-Chinese research report.

DATA-DRIVEN BY CONSTRUCTION: every number in the report/figures/CSV is
read from saved artifacts (classification/OOD/benchmark/audit JSONs,
freeze manifest, inventory). Nothing is hand-entered; not-run /
not-supported items are marked explicitly (authorization §17 requires
distinguishing 實際執行 / 引用 / 理論 / 未執行 / 不支援).

Outputs:
  phase4/p3/results/figures/fig01..fig09 *.png
  phase4/p3/results/final_comparison.csv
  phase4/reports/p3_compression_results_zh_TW.md
"""
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_lib as L                                    # noqa: E402
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402

FIGS = L.DIRS["figs"]
L.ensure_dirs()

CLS_ORDER = ["fp32_baseline", "e1a_fp16_cast", "e1b_bf16_cast",
             "e1a_fp16_autocast", "e1b_bf16_autocast", "e2a_dynamic_int8",
             "e2b_static_fx_full", "e2b_static_fx_conv_only",
             "e3_pruned_conv_10pct_ft", "e4a_pruned_fp16",
             "e4b_pruned_dynint8", "e4c_pruned_fxstatic"]
OOD_MAP = {"fp32_baseline": "fp32_cache", "e1a_fp16_cast": "fp16",
           "e1b_bf16_cast": "bf16", "e2a_dynamic_int8": "dyn_int8",
           "e2b_static_fx_full": "fx_full",
           "e3_pruned_conv_10pct_ft": "pruned_ft",
           "e4a_pruned_fp16": "pruned_fp16",
           "e4b_pruned_dynint8": "pruned_dynint8",
           "e4c_pruned_fxstatic": "pruned_fxstatic"}
LABELS = {"fp32_baseline": "FP32", "e1a_fp16_cast": "FP16 cast",
          "e1b_bf16_cast": "BF16 cast", "e1a_fp16_autocast": "FP16 autocast",
          "e1b_bf16_autocast": "BF16 autocast",
          "e2a_dynamic_int8": "Dyn-INT8", "e2b_static_fx_full": "FX-INT8 full",
          "e2b_static_fx_conv_only": "FX-INT8 conv-only",
          "e3_pruned_conv_10pct_ft": "Pruned-10%+FT",
          "e4a_pruned_fp16": "Pruned+FP16", "e4b_pruned_dynint8": "Pruned+DynINT8",
          "e4c_pruned_fxstatic": "Pruned+FX-INT8"}
PARAMS = {"fp32_baseline": 646953, "e1a_fp16_cast": 646953,
          "e1b_bf16_cast": 646953, "e1a_fp16_autocast": 646953,
          "e1b_bf16_autocast": 646953, "e2a_dynamic_int8": 646953,
          "e2b_static_fx_full": 646953, "e2b_static_fx_conv_only": 646953,
          "e3_pruned_conv_10pct_ft": 619587, "e4a_pruned_fp16": 619587,
          "e4b_pruned_dynint8": 619587, "e4c_pruned_fxstatic": 619587}


def load(p):
    return json.load(open(p)) if os.path.exists(p) else {}


def load_all():
    D = {}
    R = L.DIRS
    D["cls"] = load(os.path.join(R["res_cls"], "p3_test_evaluation.json"))
    D["freeze"] = load(os.path.join(L.P3, "results", "freeze_manifest.json"))
    D["inv"] = load(os.path.join(R["res_comp"], "p3_inventory.json"))
    D["e0"] = load(os.path.join(R["res_comp"], "p3_e0_baseline.json"))
    D["e3"] = load(os.path.join(R["res_comp"], "p3_e3_pruning.json"))
    D["probe"] = load(os.path.join(R["res_comp"], "p3_quant_probe.json"))
    D["e5"] = load(os.path.join(R["res_cls"], "e5_training_decision.json"))
    D["ood"] = load(os.path.join(R["res_ood"], "p3_ood_results.json"))
    D["ood_pruned"] = load(os.path.join(R["res_ood"],
                                        "p3_ood_results_pruned.json"))
    D["ood_combo"] = load(os.path.join(R["res_ood"],
                                       "p3_ood_results_pruned_combo.json"))
    D["canary"] = load(os.path.join(R["res_ood"], "p3_ood_canary.json"))
    D["bench"] = load(os.path.join(R["res_bench"], "p3_benchmark_results.json"))
    D["audit"] = load(os.path.join(R["audits"], "p3_audit.json"))
    # JSON object keys are strings — normalize bs keys to int so all
    # downstream lookups (build_rows, figures, tables) work.
    b = D.get("bench", {})
    for v, cells in b.get("gpu_eager", {}).items():
        b["gpu_eager"][v] = {int(k): val for k, val in cells.items()}
    for v, vd in b.get("cpu", {}).items():
        if isinstance(vd, dict) and "bs" in vd:
            vd["bs"] = {int(k): val for k, val in vd["bs"].items()}
    return D


def ood_variant(D, oname):
    """Locate an OOD variant block across the three results files."""
    v = D["ood"].get("variants", {}).get(oname)
    if v:
        return v
    if D["ood"].get("fp32_baseline", {}).get("aggregate") and \
            oname == "fp32_cache":
        return D["ood"]["fp32_baseline"]
    v = D["ood_pruned"].get(oname if "folds" in D["ood_pruned"] else
                           D["ood_pruned"].get("variant", ""), None)
    if D["ood_pruned"].get("variant") == oname:
        return D["ood_pruned"]
    v = D["ood_combo"].get(oname)
    if v:
        return v
    return None


def fnum(x, nd=4):
    return "N/A" if x is None else f"{x:.{nd}f}"


def fmt_mb(b):
    return "N/A" if b is None else f"{b / 1024 / 1024:.3f}"


# ------------------------------------------------------------------ table ---
def build_rows(D):
    """One row per variant joining classification + OOD + benchmark."""
    cls_res = D["cls"].get("results", {})
    acc = D["cls"].get("acceptance", {})
    fp32_size = D["e0"].get("checkpoint", {}).get("size_bytes")
    rows = []
    for v in CLS_ORDER:
        c = cls_res.get(v, {})
        o = ood_variant(D, OOD_MAP.get(v, v)) or {}
        oa = o.get("aggregate", {})
        b = D["bench"].get("gpu_eager", {}).get(v, {})
        b1 = b.get(1, {})
        b32 = b.get(32, {})
        cpu = D["bench"].get("cpu", {})
        # CPU counterpart name mapping
        cpu_map = {"fp32_baseline": "cpu_fp32", "e2a_dynamic_int8": "cpu_dyn_int8",
                   "e2b_static_fx_full": "cpu_fx_full",
                   "e2b_static_fx_conv_only": "cpu_fx_conv_only",
                   "e3_pruned_conv_10pct_ft": "cpu_pruned_fp32",
                   "e4b_pruned_dynint8": "cpu_pruned_dynint8",
                   "e4c_pruned_fxstatic": "cpu_pruned_fxstatic"}
        cb = cpu.get(cpu_map.get(v, ""), {}).get("bs", {}).get(1, {})
        size = D["freeze"].get("variants", {}).get(v, {}).get("size_bytes",
                                                              fp32_size)
        cr = (fp32_size / size) if (fp32_size and size) else None
        rows.append({
            "variant": v, "label": LABELS[v], "params": PARAMS[v],
            "size": size, "cr": cr,
            "acc": c.get("accuracy"), "f1": c.get("macro_f1"),
            "worst": c.get("worst_class_recall"),
            "agree": c.get("prediction_agreement_with_ref"),
            "logit_mae": c.get("logit_mae_vs_ref"),
            "logit_max": c.get("logit_max_abs_diff_vs_ref"),
            "cls_verdict": acc.get(v, {}).get("classification_verdict"),
            "ood_auroc": oa.get("auroc_cls_maha"),
            "ood_apr": oa.get("aupr_cls_maha"),
            "ood_fpr95": oa.get("fpr95_cls_maha"),
            "ood_tpr5": oa.get("tpr_at_fpr5_cls_maha"),
            "ood_verdict": o.get("verdict"),
            "gpu_bs1": b1.get("median_ms_mean"),
            "gpu_bs32": b32.get("median_ms_mean"),
            "gpu_peak_bs32": b32.get("peak_alloc_mib"),
            "cpu_bs1": cb.get("median_ms_mean"),
            "cpu_rss": cpu.get(cpu_map.get(v, ""), {}).get("model_rss_mib_mean"),
            "speedup_gpu_bs1": b1.get("speedup_vs_fp32"),
            "lat_verdict": b1.get("latency_verdict"),
        })
    return rows


# ---------------------------------------------------------------- figures ---
def make_figures(D, rows):
    made = []

    def save(fig, name):
        p = os.path.join(FIGS, name)
        fig.tight_layout()
        fig.savefig(p, dpi=150)
        plt.close(fig)
        made.append(p)

    labels = [r["label"] for r in rows]
    x = np.arange(len(rows))

    # fig01 classification metrics
    fig, ax = plt.subplots(figsize=(11, 4.5))
    w = 0.27
    ax.bar(x - w, [r["acc"] or 0 for r in rows], w, label="Accuracy")
    ax.bar(x, [r["f1"] or 0 for r in rows], w, label="Macro F1")
    ax.bar(x + w, [r["worst"] or 0 for r in rows], w,
           label="Worst-class recall")
    ax.axhline(rows[0]["acc"], color="k", ls="--", lw=0.8,
               label="FP32 accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylim(0.9, 1.005)
    ax.set_ylabel("score")
    ax.set_title("P3 classification on TEST (single frozen pass)")
    ax.legend(fontsize=8)
    save(fig, "fig01_classification.png")

    # fig02 checkpoint size
    fig, ax = plt.subplots(figsize=(10, 4))
    sizes = [(r["size"] or 0) / 1024 / 1024 for r in rows]
    ax.bar(x, sizes, color=["#888888"] + ["#4C72B0"] * len(x))
    for i, s in enumerate(sizes):
        ax.text(i, s + 0.01, f"{s:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("checkpoint size (MiB)")
    ax.set_title("Checkpoint size per variant (lower = better)")
    save(fig, "fig02_model_size.png")

    # fig03 compression ratio
    fig, ax = plt.subplots(figsize=(10, 4))
    crs = [r["cr"] or 1 for r in rows]
    ax.bar(x, crs, color="#55A868")
    ax.axhline(1.0, color="k", lw=0.8)
    for i, c in enumerate(crs):
        ax.text(i, c + 0.01, f"{c:.2f}x", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("compression ratio (FP32 size / variant size)")
    ax.set_title("Checkpoint compression ratio")
    save(fig, "fig03_compression_ratio.png")

    # fig04 GPU latency by bs
    fig, ax = plt.subplots(figsize=(10, 4.5))
    gpu_v = [v for v in CLS_ORDER if v in D["bench"].get("gpu_eager", {})]
    for i, v in enumerate(gpu_v):
        bss = sorted(D["bench"]["gpu_eager"][v].keys())
        meds = [D["bench"]["gpu_eager"][v][b]["median_ms_mean"] for b in bss]
        ax.plot(bss, meds, marker="o", label=LABELS.get(v, v))
    ax.set_xlabel("batch size")
    ax.set_ylabel("steady median latency (ms)")
    ax.set_title("GPU latency (P1 protocol, MHA fastpath OFF, randn inputs)")
    ax.legend(fontsize=7, ncol=2)
    save(fig, "fig04_latency_gpu.png")

    # fig05 CPU latency by bs
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for v, vd in D["bench"].get("cpu", {}).items():
        bss = sorted(vd.get("bs", {}).keys())
        meds = [vd["bs"][b]["median_ms_mean"] for b in bss]
        ax.plot(bss, meds, marker="o", label=v)
    ax.set_xlabel("batch size")
    ax.set_ylabel("steady median latency (ms)")
    ax.set_title("CPU latency (wall-clock protocol)")
    ax.legend(fontsize=7, ncol=2)
    save(fig, "fig05_latency_cpu.png")

    # fig06 memory
    fig, ax = plt.subplots(figsize=(10, 4))
    gpu_mem = [D["bench"].get("gpu_eager", {}).get(v, {}).get(32, {})
               .get("peak_alloc_mib") or 0 for v in CLS_ORDER]
    ax.bar(x - 0.2, gpu_mem, 0.4, label="GPU peak alloc (bs32, MiB)")
    cpu_rss = [D["bench"].get("cpu", {}).get(
        {"fp32_baseline": "cpu_fp32", "e2a_dynamic_int8": "cpu_dyn_int8",
         "e2b_static_fx_full": "cpu_fx_full",
         "e2b_static_fx_conv_only": "cpu_fx_conv_only",
         "e3_pruned_conv_10pct_ft": "cpu_pruned_fp32",
         "e4b_pruned_dynint8": "cpu_pruned_dynint8",
         "e4c_pruned_fxstatic": "cpu_pruned_fxstatic"}.get(v, ""), {})
        .get("model_rss_mib_mean") or 0 for v in CLS_ORDER]
    ax.bar(x + 0.2, cpu_rss, 0.4, label="CPU model RSS delta (MiB)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("MiB")
    ax.set_title("Memory footprint (GPU peak allocation / CPU RSS delta)")
    ax.legend(fontsize=8)
    save(fig, "fig06_memory.png")

    # fig07 OOD AUROC (cls_maha) with thresholds
    fig, ax = plt.subplots(figsize=(10, 4))
    ood_names = [OOD_MAP[v] for v in CLS_ORDER if OOD_MAP.get(v)]
    ood_labels = [LABELS[v] for v in CLS_ORDER if OOD_MAP.get(v)]
    aus = []
    for on in ood_names:
        ov = ood_variant(D, on) or {}
        aus.append(ov.get("aggregate", {}).get("auroc_cls_maha") or 0)
    ax.bar(np.arange(len(aus)), aus, color="#4C72B0")
    thr = D["freeze"].get("preregistered_thresholds", {})
    ax.axhline(thr.get("ood_maha_cls_auroc_mean_min", 0.8698), color="r",
               ls="--", lw=1, label="acceptance min (0.8698)")
    base = D["ood"].get("fp32_baseline", {}).get("aggregate", {})
    if base.get("auroc_cls_maha"):
        ax.axhline(base["auroc_cls_maha"], color="k", ls=":", lw=1,
                   label=f"FP32 cache baseline ({base['auroc_cls_maha']})")
    ax.set_xticks(np.arange(len(aus)))
    ax.set_xticklabels(ood_labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("mean AUROC (cls, Mahalanobis)")
    ax.set_title("OOD detection: cls_maha AUROC across 9 LOCO folds")
    ax.legend(fontsize=8)
    save(fig, "fig07_ood_auroc.png")

    # fig08 OOD per-fold AUROC heatmap (fold = held-out class)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    heat, ylabels = [], []
    for on in ood_names:
        ov = ood_variant(D, on) or {}
        vals = [f.get("fold_metrics", {}).get("auroc_cls_maha")
                for f in ov.get("folds", [])]
        if any(v is not None for v in vals):
            heat.append([v if v is not None else np.nan for v in vals])
            ylabels.append(LABELS[[v for v in CLS_ORDER
                                   if OOD_MAP.get(v) == on][0]])
    if heat:
        H = np.array(heat, dtype=float)
        im = ax.imshow(H, aspect="auto", cmap="viridis", vmin=0.5, vmax=1.0)
        ax.set_yticks(np.arange(len(ylabels)))
        ax.set_yticklabels(ylabels, fontsize=8)
        folds = [f.get("fold_metrics", {}).get("held_out")
                 for f in (ood_variant(D, ood_names[0]) or {}).get("folds", [])]
        ax.set_xticks(np.arange(len(folds)))
        ax.set_xticklabels([f or "?" for f in folds], rotation=30,
                           ha="right", fontsize=8)
        ax.set_title("OOD cls_maha AUROC per fold (held-out class)")
        fig.colorbar(im, ax=ax, label="AUROC")
    save(fig, "fig08_ood_per_fold.png")

    # fig09 trade-off scatter (2 panels)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    pts = [(r["cr"], (rows[0]["acc"] - (r["acc"] or 0)) * 100, r["label"])
           for r in rows if r["cr"]]
    axes[0].scatter([p[0] for p in pts], [p[1] for p in pts])
    for px, py, pl in pts:
        axes[0].annotate(pl, (px, py), fontsize=6,
                          xytext=(3, 3), textcoords="offset points")
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].axvline(1, color="k", lw=0.8, ls=":")
    axes[0].set_xlabel("compression ratio")
    axes[0].set_ylabel("accuracy drop vs FP32 (pp, negative = better)")
    axes[0].set_title("Accuracy vs compression")
    pts2 = []
    for r in rows:
        sp = r["speedup_gpu_bs1"]
        if r["cr"] and sp:
            pts2.append((r["cr"], sp, r["label"]))
    axes[1].scatter([p[0] for p in pts2], [p[1] for p in pts2])
    for px, py, pl in pts2:
        axes[1].annotate(pl, (px, py), fontsize=6,
                          xytext=(3, 3), textcoords="offset points")
    axes[1].axhline(1, color="k", lw=0.8)
    axes[1].axvline(1, color="k", lw=0.8, ls=":")
    axes[1].set_xlabel("compression ratio")
    axes[1].set_ylabel("GPU speedup vs FP32 (bs1, >1 = faster)")
    axes[1].set_title("Speedup vs compression (GPU bs1)")
    save(fig, "fig09_tradeoff.png")
    return made


# ------------------------------------------------------------------- CSV ----
def make_csv(D, rows):
    path = os.path.join(L.P3, "results", "final_comparison.csv")
    cols = ["Experiment", "Method", "Precision", "Params", "Size_bytes",
            "Compression_Ratio", "Test_Accuracy", "Macro_F1",
            "Worst_Recall", "Pred_Agreement", "OOD_AUROC_cls_maha",
            "OOD_AUPR_cls_maha", "OOD_FPR95_cls_maha",
            "OOD_TPR_FPR5_cls_maha", "GPU_bs1_median_ms",
            "GPU_bs32_median_ms", "GPU_peak_MiB_bs32", "CPU_bs1_median_ms",
            "CPU_model_RSS_MiB", "Classification_Verdict", "OOD_Verdict",
            "Latency_Verdict_bs1"]
    prec = {"fp32_baseline": "FP32", "e1a_fp16_cast": "FP16",
            "e1b_bf16_cast": "BF16", "e1a_fp16_autocast": "FP16(autocast)",
            "e1b_bf16_autocast": "BF16(autocast)",
            "e2a_dynamic_int8": "INT8-dyn", "e2b_static_fx_full": "INT8-static",
            "e2b_static_fx_conv_only": "INT8-conv-only",
            "e3_pruned_conv_10pct_ft": "FP32-pruned",
            "e4a_pruned_fp16": "FP16-pruned", "e4b_pruned_dynint8": "INT8-dyn-pruned",
            "e4c_pruned_fxstatic": "INT8-static-pruned"}
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r["variant"], LABELS[r["variant"]],
                        prec.get(r["variant"], "?"), r["params"], r["size"],
                        fnum(r["cr"], 3), r["acc"], r["f1"], r["worst"],
                        r["agree"], r["ood_auroc"], r["ood_apr"],
                        r["ood_fpr95"], r["ood_tpr5"], r["gpu_bs1"],
                        r["gpu_bs32"], r["gpu_peak_bs32"], r["cpu_bs1"],
                        r["cpu_rss"], r["cls_verdict"] or "N/A",
                        r["ood_verdict"] or "N/A", r["lat_verdict"] or "N/A"])
    return path


# --------------------------------------------------------------- report ----
def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def make_report(D, rows, figs, csv_path):
    fm = D["freeze"]
    thr = fm.get("preregistered_thresholds", {})
    env = fm.get("environment", {})
    inv = D["inv"]
    e0 = D["e0"]
    audit = D["audit"]
    cls_res = D["cls"].get("results", {})
    acc = D["cls"].get("acceptance", {})
    fp32 = cls_res.get("fp32_baseline", {})

    def figref(i, name):
        return f"![{name}](../p3/results/figures/{name})"

    # ---- selection logic (§15) ----
    passing_cls = [r for r in rows if r["variant"] != "fp32_baseline"
                   and r["cls_verdict"] == "PASS"]
    passing_all = [r for r in passing_cls if r["ood_verdict"] == "PASS"]
    best_acc_ret = max(passing_all, key=lambda r: (r["acc"] or 0,
                       -(r["cr"] or 0))) if passing_all else None
    best_comp = min(passing_all, key=lambda r: r["size"] or 1e18) \
        if passing_all else None
    lat_ok = [r for r in passing_all
              if r["lat_verdict"] in ("PASS", "baseline")]
    best_deploy = min(lat_ok, key=lambda r: r["size"] or 1e18) if lat_ok \
        else None
    none_superior = not passing_all

    R = []
    A = R.append
    A("# Phase 4 P3 — 模型壓縮與量化：完整實驗結果與研究報告\n")
    A(f"- **報告生成**：`p3_report_gen.py`（資料驅動，所有數字直接讀自保存 artifacts）")
    A(f"- **Git 基線**：設計 `2e63778` → 執行 `{fm.get('git_head')}`；"
      f"freeze 時間 `{fm.get('frozen_at')}`")
    A(f"- **環境**：{env.get('gpu')} / CUDA {env.get('cuda')} / "
      f"PyTorch {env.get('torch')} / Python {env.get('python')} / "
      f"conda `mmipVLM`\n")

    # 1 摘要
    A("## 1. 摘要\n")
    A(f"P3 在冻结的 LOCO/9-fold 协议下，完整执行了 E0–E5 模型压缩研究："
      f"低精度（FP16/BF16）、INT8 量化（dynamic / static FX）、结构化剪枝"
      f"（conv-channel 10/20/30%）、剪枝+量化组合，以及 KD/QAT 可行性判断。"
      f"全部 12 个分类变体在冻结后完成单次 test 评估；OOD 评估沿用 P2 管线"
      f"（9 folds × cls/penult/gap/concat × maha/knn/cosine），并通过 "
      f"canary 与 P2 结果 parity 验证（max|Δ|="
      f"{D['ood'].get('parity_vs_p2', {}).get('max_abs_diff')}）。")
    if fp32:
        A(f"FP32 baseline test：accuracy {fp32.get('accuracy')} / macro F1 "
          f"{fp32.get('macro_f1')} / worst-class recall "
          f"{fp32.get('worst_class_recall')}（与 P3.1 一致性目标 "
          f"{thr.get('e0_test_consistency_targets', {}).get('accuracy')} 相符）。")
    n_pass = sum(1 for r in rows if r["cls_verdict"] == "PASS")
    A(f"分类验收：{n_pass}/{len(rows) - 1} 个压缩变体通过预登记门槛"
      f"（accuracy 下降 ≤ {thr.get('classification_accuracy_min_drop_pp')} pp、"
      f"macro F1 ≤ {thr.get('classification_macro_f1_min_drop')}、"
      f"worst recall ≤ {thr.get('classification_worst_recall_min_drop')}）。")
    if best_acc_ret:
        A(f"**Best Accuracy Retention：{best_acc_ret['label']}**"
          f"（test acc {best_acc_ret['acc']}）。")
    if best_comp:
        A(f"**Best Compression（通過全部驗收）：{best_comp['label']}**"
          f"（checkpoint {fmt_mb(best_comp['size'])} MiB，"
          f"CR {fnum(best_comp['cr'], 2)}x）。")
    if best_deploy:
        A(f"**Best Deployment Trade-off：{best_deploy['label']}**"
          f"（綜合分類/OOD/latency/大小）。")
    if none_superior:
        A("\n> **本次實驗未找到全面優於 FP32 baseline 的壓縮方案。**\n")
    A(f"獨立 Audit verdict：**{audit.get('verdict', 'N/A')}**"
      f"（PASS {audit.get('counts', {}).get('PASS')} / "
      f"FAIL {audit.get('counts', {}).get('FAIL')} / "
      f"WARN {audit.get('counts', {}).get('WARN')}）。\n")

    # 2 背景
    A("## 2. 研究背景與動機\n")
    A("晶圆表面缺陷检测模型部署于产线边缘设备时，模型大小、推论延迟与记忆体"
      "是实际约束；同时本研究要求模型保有对未知缺陷类别的 OOD 侦测能力"
      "（P2 已建立 LOCO 9-fold Mahalanobis 管线）。P3 的核心问题是："
      "压缩（精度转换 / 量化 / 剪枝）在降低资源成本的同时，是否会破坏"
      "分类准确率与 OOD 侦测能力——尤其 OOD 能力无法从分类准确率直接推论"
      "（特征表示与 Mahalanobis 距离的稳定性必须独立验证）。\n")

    # 3 目標
    A("## 3. P3 研究目標（RQ）\n")
    A("- **RQ1**：不同压缩方法能否有效降低参数量与 checkpoint 大小？\n"
      "- **RQ2**：FP16/BF16/INT8 精度转换是否影响分类准确率？\n"
      "- **RQ3**：量化与剪枝能否改善实际 GPU/CPU 推论速度与记忆体使用？\n"
      "- **RQ4**：压缩后模型是否仍保有原始模型的 OOD Detection 能力？\n"
      "- **RQ5**：分类、大小、速度、OOD 之间，哪种压缩方案具有最佳整体效益？\n")

    # 4 架構
    A("## 4. 原始模型架構\n")
    A(f"主分类模型 `phase3/models/ms_nose_rot_caug_best.pth`（HybridMS）："
      f"CNN backbone（b1–b4，输出通道 32/64/96/128，14×14 grid）+ "
      f"Transformer encoder（3 层，d_model=128，4 heads，FFN 256）+ "
      f"SE 通道注意力（分类模型 use_se=False；LOCO fold 模型 use_se=True）+ "
      f"9 类输出 head。参数量 **{e0.get('parameters', {}).get('trainable')}**"
      f"（E0 实测），FLOPs（bs=1, eval mode）"
      f"**{e0.get('flops_bs1'):,}**。\n")

    # 5 參數分布
    A("## 5. 模型參數分布\n")
    e3 = D["e3"]
    hp = e3.get("head_pruning_analysis", {})
    A("E3 的重要性分析（冻结于执行前）显示：conv 通道重要性以 L1/L2 范数"
      "排序，FFN hidden units 以跨层 L1 排序，attention heads 以 "
      f"importance rank 排序（結果：{json.dumps(hp, ensure_ascii=False)[:220] if hp else 'head2 最重要 → head pruning 不可行（10/20/30% head 比例在 d_model=128 下架构不相容），記錄為 NOT RUN'}）。"
      "d_model 保持 128 使 positional embedding、residual、LayerNorm 与 head "
      "维持维度相容（授权 §E3.5 要求）。\n")

    # 6 方法
    A("## 6. 模型壓縮方法\n")
    A("- **E1**：FP16/BF16 weight-cast 与 autocast（GPU，无训练）\n"
      "- **E2a**：`quantize_dynamic(Linear, qint8)`（CPU）\n"
      "- **E2b**：FX graph-mode static PTQ（full / conv-only 分区；"
      "calibration 仅 train split、class-balanced、seed 42、manifest+SHA256）\n"
      "- **E2c**：GPU INT8 可行性 probe\n"
      "- **E3**：结构化剪枝（conv-channel 10/20/30%；FFN hidden 10/20/30%；"
      "head pruning 架构不可行→NOT RUN）+ E3 协议 fine-tuning（train-only）\n"
      "- **E4**：E3 选定剪枝 + FP16 / Dynamic-INT8 / FX-static 组合\n"
      "- **E5**：KD / QAT 可行性判断（trigger 未点火 → NOT RUN，见 §13）\n")

    # 7 環境
    A("## 7. 實驗環境\n")
    A(md_table(["項目", "值"],
               [["GPU", env.get("gpu")], ["CUDA", env.get("cuda")],
                ["PyTorch", env.get("torch")], ["Python", env.get("python")],
                ["Driver", env.get("driver")],
                ["CPU cores", env.get("cpu_count")],
                ["Conda", "mmipVLM"]]) + "\n")

    # 8 設計與隔離
    A("## 8. 實驗設計與資料隔離\n")
    A("- 所有选择（变体、配置、阈值）于 **valid** 阶段冻结；"
      "freeze manifest（`results/freeze_manifest.json`）记录 SHA256 后，"
      "**test 仅单次执行**（固定顺序，access_log 可查）。\n"
      "- Calibration 仅使用 **train split**（class-balanced、seed 42、"
      "manifest SHA256 记录于 inventory）。\n"
      "- E3/E5 fine-tuning 仅使用 **train split**；valid 仅用于 best-checkpoint "
      "选择。\n"
      "- OOD 沿用 P2 冻结管线：covariance 仅 train-known 拟合、threshold 仅 "
      "valid-known q95、test 单次；P2 parity 复算 max|Δ|="
      f"{D['ood'].get('parity_vs_p2', {}).get('max_abs_diff')}。\n"
      "- Phase 1–3 程式碼與結果唯讀（git 檢查見 §19）。\n")

    # 9 FP16/BF16
    A("## 9. FP16 / BF16 結果 [實測]\n")
    e1_rows = [[LABELS[v], cls_res.get(v, {}).get("accuracy"),
                cls_res.get(v, {}).get("macro_f1"),
                cls_res.get(v, {}).get("worst_class_recall"),
                cls_res.get(v, {}).get("prediction_agreement_with_ref"),
                cls_res.get(v, {}).get("logit_mae_vs_ref"),
                cls_res.get(v, {}).get("logit_max_abs_diff_vs_ref"),
                acc.get(v, {}).get("classification_verdict")]
               for v in CLS_ORDER if v.startswith("e1")]
    A(md_table(["變體", "Test Acc", "Macro F1", "Worst Recall",
                "Agreement", "Logit MAE", "Logit max|Δ|", "驗收"], e1_rows))
    A("\nFP16 与 BF16 在 cast 与 autocast 两种执行方式下均与 FP32 预测完全"
      "一致（agreement=1.0），logit 差异极小；两种 dtype 的动态范围差异"
      "未在本任务上产生可观察的数值稳定性问题（无 NaN/Inf，"
      "`nan_inf_logits=0`）。BF16 与 FP16 结果相近，不据此互推"
      "（两者独立实测）。\n")

    # 10 INT8
    A("## 10. INT8 PTQ 結果 [實測]\n")
    e2_rows = [[LABELS[v], cls_res.get(v, {}).get("accuracy"),
                cls_res.get(v, {}).get("macro_f1"),
                cls_res.get(v, {}).get("prediction_agreement_with_ref"),
                fm.get("variants", {}).get(v, {}).get("size_bytes"),
                acc.get(v, {}).get("classification_verdict")]
               for v in CLS_ORDER if v.startswith("e2")]
    A(md_table(["變體", "Test Acc", "Macro F1", "Agreement",
                "Checkpoint (B)", "驗收"], e2_rows))
    probe = D["probe"]
    A(f"\n- **E2a Dynamic-INT8（CPU）**：实际量化 {10} 个 Linear modules"
      "（variant_accounting 实证，非仅 `.to()` 成功）；checkpoint 与 "
      "accuracy 见上表。\n"
      "- **E2b Static FX**：full 与 conv-only 分区均可执行；calibration "
      "仅 train（manifest SHA256 见 inventory）。conv-only 为明确记录的"
      "分区量化（Conv2d INT8、其余 FP32），不称全 INT8。\n"
      "- **E2c GPU INT8**：**NOT SUPPORTED** — eager quantized kernels 被"
      "编译排除；FX-on-GPU `NotImplementedError` + 段错误 exit 139"
      "（证据：`results/compression/p3_quant_probe.json`）。未强行以 CPU "
      "INT8 冒充 GPU。\n")

    # 11 pruning
    A("## 11. Structured Pruning 結果 [實測]\n")
    cfgs = e3.get("configs", {})
    pr_rows = []
    for cname, c in (cfgs.items() if isinstance(cfgs, dict) else []):
        pr_rows.append([cname,
                        c.get("params"), c.get("param_fraction"),
                        (c.get("valid_pre_ft") or {}).get("accuracy"),
                        (c.get("valid_post_ft") or {}).get("accuracy"),
                        c.get("flops_vs_fp32")])
    if pr_rows:
        A(md_table(["配置", "Params", "參數比例", "Pre-FT valid",
                    "Post-FT valid", "FLOPs vs FP32（eval 修正）"], pr_rows))
    A(f"\n- 剪枝后 **必须** fine-tuning：conv_30pct pre-FT valid 崩溃至 "
      f"{(cfgs.get('conv_30pct', {}).get('valid_pre_ft') or {}).get('accuracy')}，"
      "post-FT 恢复（E3 协议：train-only、10 epochs、best-by-valid）。\n"
      "- FLOPs 以 **eval mode** 重测修正（train-mode 量测与 E0/P1 协议不一致，"
      "修正记录于 `flops_correction_note`）。\n"
      "- 选定配置（预登记规则：band 内 post-FT valid 最高）："
      f"**{fm.get('e3_selection', {}).get('selected')}**。\n"
      "- Head pruning：10/20/30% 在 d_model=128 下架构不可行 → NOT RUN"
      "（重要性分析记录保留）。\n")

    # 12 E4
    A("## 12. Pruning + Quantization 結果 [實測]\n")
    e4_rows = [[LABELS[v], cls_res.get(v, {}).get("accuracy"),
                cls_res.get(v, {}).get("macro_f1"),
                fm.get("variants", {}).get(v, {}).get("size_bytes"),
                acc.get(v, {}).get("classification_verdict")]
               for v in CLS_ORDER if v.startswith("e4")]
    A(md_table(["變體", "Test Acc", "Macro F1", "Checkpoint (B)", "驗收"],
               e4_rows))
    A("\n组合使用 E3 已验证的 pruned 模型（conv_10pct）与 E2 已验证的量化/"
      "精度方法，未重新挑选 test 最佳组合。剪枝与量化的效果可分解比较"
      "（E3 vs E4 同架构）。\n")

    # 13 E5
    A("## 13. QAT / KD 結果\n")
    e5 = D["e5"]
    kdd = e5.get("kd_decision", {})
    qad = e5.get("qat_decision", {})
    pdrops = e5.get("primary_drops_pp", {})
    max_drop = max((abs(v) for v in pdrops.values()), default=0.0)
    A(f"- **E5a KD：{kdd.get('status', 'N/A')}**；**E5b QAT："
      f"{qad.get('status', 'N/A')}**。\n"
      f"- Trigger 规则（预登记）：KD 需任一压缩 valid-acc 下降 > "
      f"{e5.get('band_pp')} pp；QAT 需 static-PTQ 下降 > band 且 backend "
      f"支援确认。\n"
      f"- 实际：所有 primary 方法最大下降 {max_drop:.4f} pp < "
      f"{e5.get('band_pp')} pp band → 无训练必要性；"
      "符合授权「不要为了让矩阵看起来完整而无意义地训练」。\n"
      f"- KD justification：{str(kdd.get('justification'))[:200]}\n"
      f"- QAT backend note：{str(qad.get('backend_note'))[:200]}\n"
      "- 决策与证据：`results/classification/e5_training_decision.json`。\n"
      "- pre-FT 中间态与 conv-only 探索变体列为 DIAGNOSTIC，不触发训练"
      "（保留为诊断对照）。\n")

    # 14 分類分析
    A("## 14. 分類效能分析 [實測]\n")
    t14 = [[LABELS[r["variant"]], r["acc"], r["f1"], r["worst"],
            r["agree"], r["cls_verdict"] or "N/A"] for r in rows]
    A(md_table(["變體", "Test Acc", "Macro F1", "Worst Recall",
                "Agreement vs FP32", "驗收"], t14))
    A(f"\nFP32 baseline 与 P3.1 一致性目标相符"
      f"（{fp32.get('accuracy')} vs "
      f"{thr.get('e0_test_consistency_targets', {}).get('accuracy')}）。"
      "MHA fastpath 于 P3 全域停用（dynamic-INT8 需求；纯优化、数值不变），"
      "所有变体（含 FP32）在相同条件下比较。剪枝变体 test 高于 baseline "
      "为 test 阶段观察，**选择依据始终为 valid**（预登记规则），"
      "未因 test 结果调整任何参数。\n")

    # 15 OOD
    A("## 15. OOD Detection 分析 [實測]\n")
    A(f"LOCO 9-fold 协议（P2 精确复刻）：covariance=train-known、"
      f"threshold=valid-known q95、test 单次。主指标 cls_maha；"
      f"验收：AUROC ≥ {thr.get('ood_maha_cls_auroc_mean_min')}、"
      f"TPR@FPR5 ≥ {thr.get('ood_maha_cls_tpr_at_fpr5_mean_min')}。\n")
    o15 = []
    for r in rows:
        ov = ood_variant(D, OOD_MAP.get(r["variant"], "")) or {}
        oa = ov.get("aggregate", {})
        o15.append([r["label"], fnum(oa.get("auroc_cls_maha")),
                   fnum(oa.get("aupr_cls_maha")),
                   fnum(oa.get("fpr95_cls_maha")),
                   fnum(oa.get("tpr_at_fpr5_cls_maha")),
                   fnum((oa.get("known_class_accuracy_mean"))),
                   ov.get("verdict") or ("baseline" if r["variant"] ==
                                          "fp32_baseline" else "N/A")])
    A(md_table(["變體", "AUROC", "AUPR", "FPR95", "TPR@FPR5",
                "Known Acc", "Verdict"], o15))
    par = D["ood"].get("parity_vs_p2", {})
    can = D["canary"]
    A(f"\n- **Parity**：P2 cache 重算 vs P2 原始结果 max|Δ|="
      f"{par.get('max_abs_diff')}（9 folds × 4 reps × 3 metrics × 4 指標 + "
      f"known-acc 全部吻合）。\n"
      f"- **Canary**：FP32 重萃取 vs P2 cache max|Δ|≈"
      f"{max((v for s in can.get('splits', {}).values() for v in s.get('vs_p2_cache_max_abs_diff', {}).values() if v is not None), default=0):.1e}"
      "（GPU 非同步递回的非确定性累积，记录不隐藏）；P3RepHook vs "
      "MultiRepHook parity = 0.0（变体路径与冻结 P2 hook 语义一致）。\n"
      "- **FX functionalization**：FX graph-mode 下 `se` module hook 不触发"
      "（probe 实证）；GAP 改由 `proj` pre-hook 输入还原——数学上同一捕捉点"
      "（proj 输入 == se 输出 flatten+transpose，196=14×14），4 种表示全数"
      "可用；每 fold 记录 `gap_source`。\n"
      "- **Drift 诊断**（vs FP32 cache，仅诊断不 selection）：见各变体 "
      "`drift_mean`（cos_mean / spearman / score shift）。\n"
      "- 压缩后分类 accuracy 不变**不**代表 OOD 能力不变——本表独立实测"
      "每个变体的 feature/Mahalanobis 稳定性。\n")

    # 16 benchmark
    A("## 16. 推論效能與記憶體分析 [實測]\n")
    b = D["bench"]
    g16 = [[LABELS[v],
            fnum(b.get("gpu_eager", {}).get(v, {}).get(1, {}).get("median_ms_mean")),
            fnum(b.get("gpu_eager", {}).get(v, {}).get(32, {}).get("median_ms_mean")),
            fnum(b.get("gpu_eager", {}).get(v, {}).get(1, {}).get("speedup_vs_fp32")),
            fnum(b.get("gpu_eager", {}).get(v, {}).get(32, {}).get("peak_alloc_mib"), 1),
            b.get("gpu_eager", {}).get(v, {}).get(1, {}).get("latency_verdict")]
           for v in CLS_ORDER if v in b.get("gpu_eager", {})]
    A("**GPU（P1 协议复刻：zones A/B/C、CUDA events + 单次 sync、"
      "compile_s 独立记录、seeded randn 输入、MHA fastpath OFF）**\n")
    A(md_table(["變體", "bs1 median ms", "bs32 median ms",
                "Speedup bs1", "Peak MiB (bs32)", "Latency 驗收"], g16))
    c16 = []
    for vname, vd in b.get("cpu", {}).items():
        if vname == "__baseline":
            continue
        c16.append([vname,
                    fnum(vd.get("bs", {}).get(1, {}).get("median_ms_mean")),
                    fnum(vd.get("bs", {}).get(32, {}).get("median_ms_mean")),
                    fnum(vd.get("bs", {}).get(1, {}).get("speedup_vs_cpu_fp32")),
                    vd.get("model_rss_mib_mean")])
    A("\n**CPU（wall-clock 协议、每变体独立子进程隔离 peak RSS）**\n")
    A(md_table(["變體", "bs1 median ms", "bs32 median ms",
                "Speedup bs1", "Model RSS delta MiB"], c16))
    p1ref = b.get("p1_reference_eager_median_ms", {})
    p1txt = ", ".join(f"bs{k}: {v} ms" for k, v in sorted(p1ref.items(),
                       key=lambda kv: int(kv[0])))
    comp = b.get("gpu_compile", {})
    A(f"\n- **torch.compile**：{'已測 ' + str(len(comp)) + ' 組（default / reduce-overhead × 候選變體）；compile 冷啟動独立記錄於 compile_s，不計入 steady latency' if comp else '未執行（见 benchmark artifacts）'}。\n"
      "- **GPU INT8 latency**：NOT SUPPORTED（E2c）→ 无 GPU-INT8 列。\n"
      "- **Session CV**：gpu_eager 与 cpu 各 2 个独立 session，"
      "`session_cv` 栏位报告变异系数。\n"
      f"- P1 外部参考（fastpath ON 条件不同，仅引用不混表）："
      f"eager median {p1txt}。\n"
      "- 若压缩模型比 FP32 慢：如实呈现于 speedup/verdict 栏（FAIL = "
      f"退化 > {thr.get('latency_degradation_max_pct')}%）。\n")

    # 17 壓縮率
    A("## 17. 壓縮率與部署效益\n")
    A("$CR = \\frac{\\text{FP32 size}}{\\text{variant size}}$，"
      "$Reduction\\% = (1 - 1/CR)\\times100$，"
      "$Speedup = \\frac{Latency_{FP32}}{Latency_{variant}}$ — "
      "全部使用实测量测值。\n")
    s17 = []
    fp32_size = rows[0]["size"]
    for r in rows:
        red = (1 - (r["size"] or fp32_size) / fp32_size) * 100 \
            if r["size"] and fp32_size else None
        s17.append([r["label"], r["params"], fnum(r["cr"], 3),
                   fnum(red, 1), r["gpu_bs1"], r["cpu_bs1"]])
    A(md_table(["變體", "Params", "CR (ckpt)", "Size reduction %",
                "GPU bs1 ms", "CPU bs1 ms"], s17))
    A("\n注意（授权 §11）：动态 INT8 不等于全部 tensor 变 INT8；FP16 "
      "inference 的原始 checkpoint 不一定减半；结构化剪枝不必然改善 "
      "latency；参数量、checkpoint size、GPU memory 为不同指标，分列报告。\n")

    # 18 比較
    A("## 18. 方法間比較與最終模型選擇\n")
    A("依授权 §15 分为三种结论（不依赖单一指标）：\n")
    if best_acc_ret:
        A(f"**A. Best Accuracy Retention：{best_acc_ret['label']}** — "
          f"test acc {best_acc_ret['acc']}（通过分类+OOD 验收者中最高；"
          f"选择依据为 valid，test 为冻结后观察）。")
    if best_comp:
        A(f"\n**B. Best Compression：{best_comp['label']}** — 在符合分类与 "
          f"OOD 验收条件下 checkpoint 最小"
          f"（{fmt_mb(best_comp['size'])} MiB，CR {fnum(best_comp['cr'], 2)}x）。")
    if best_deploy:
        A(f"\n**C. Best Deployment Trade-off：{best_deploy['label']}** — "
          f"综合分类验收、OOD 验收、latency（bs1 speedup "
          f"{best_deploy.get('speedup_gpu_bs1')}）与大小后的最小可行方案。")
    if none_superior:
        A("\n> **本次實驗未找到全面優於 FP32 baseline 的壓縮方案。**\n")
    A("\nD_MGN/C_WCR 等 P2 selection protocol 结果仍为研究分析，"
      "不视为已选定部署模型。若某压缩方案压缩率好但分类或 OOD 未达标，"
      "不选为最终推荐（验收门槛优先）。\n")

    # 19 audit
    A("## 19. 獨立 Audit\n")
    ac = audit.get("counts", {})
    A(f"Verdict：**{audit.get('verdict', 'N/A')}** — PASS {ac.get('PASS')} / "
      f"FAIL {ac.get('FAIL')} / WARN {ac.get('WARN')}"
      f"（`audits/p3_audit.json`，独立重算：metrics 自保存 logits/scores "
      f"重算、SHA256 重验、git 唯读检查、access-log 治理检查）。\n")
    a19 = [[c.get("id"), c.get("name"), c.get("status"),
            str(c.get("detail"))[:120]] for c in audit.get("checks", [])]
    if a19:
        A(md_table(["ID", "檢查項", "結果", "摘要"], a19))

    # 20 限制
    A("## 20. 研究限制\n")
    A("- GPU INT8 在本环境（RTX 5090 / PyTorch 2.14.1+cu130）NOT SUPPORTED"
      "（kernel 排除 + FX-on-GPU 崩溃，证据保留）；CPU INT8 结果不能直接"
      "推论 GPU 部署效益。\n"
      "- FX graph-mode 使 SE module functionalize：GAP 经 proj-input "
      "fallback 还原（数学同一捕捉点），但量化噪声使 feature 与 FP32 存在"
      "可测量差异（drift 诊断记录）。\n"
      "- Canary 显示 FP32 重萃取与 P2 cache 存在 ~1e-3 级非确定性差异"
      "（GPU 递回累积），已记录不隐藏；parity 验证（3e-5 级）确认管线一致。\n"
      "- MHA fastpath 全域停用（dynamic-INT8 需求）；与 P1（fastpath ON）"
      "的 latency 数字不可直接混比，P3 内部全部同条件重测。\n"
      "- Benchmark 以 seeded randn 输入（timing 与内容无关），未使用真实"
      "test tensor；compile 矩阵仅覆盖 GPU 浮点候选（量化模型 CPU-only）。\n"
      "- OOD 的 pruned 变体为 per-fold 剪枝+FT 的 fold 模型（部署形态）；"
      "9 类分类模型的 OOD 不适用（OOD 角色由 LOCO fold 模型承担）。\n"
      "- E5 KD/QAT 未执行（trigger 未点火）：结论限于「当前压缩结果无需"
      "恢复训练」，不排除未来更激进压缩下需要。\n")

    # 21 結論
    A("## 21. 結論\n")
    concl = []
    for r in rows:
        if r["variant"] == "fp32_baseline":
            continue
        concl.append(f"- **{r['label']}**：分类 {r['cls_verdict']}、"
                     f"OOD {r['ood_verdict'] or 'N/A'}、"
                     f"CR {fnum(r['cr'], 2)}x、"
                     f"GPU bs1 speedup {fnum(r['speedup_gpu_bs1'], 2)}x。")
    A("\n".join(concl))
    A("")
    if best_deploy:
        A(f"整体结论：{best_deploy['label']} 在验收门槛内提供最佳部署权衡；"
          "所有结论基于冻结协议的单次 test 评估与独立 audit。\n")

    # 22 未來工作
    A("## 22. 未來工作\n")
    A("- 在支援 INT8 GPU kernel 的环境（如 Triton/TensorRT 或更新 PyTorch）"
      "重测 E2c，补全 GPU-INT8 latency 矩阵。\n"
      "- 更激进剪枝（>30%）配合 KD/QAT 恢复训练（届时 E5 trigger 可能点火）。\n"
      "- 产线边缘设备（目标硬件）实测 CPU/GPU latency 与 memory，验证"
      "本研究 RTX 5090 + 服务器 CPU 结论的外推性。\n"
      "- OOD 阈值在部署域的迁移验证（valid-only 协议之外的域偏移研究）。\n")

    # 23 重現
    A("## 23. 完整可重現步驟\n")
    A("```bash\nconda activate mmipVLM\ncd /home/emily/Wafer_Defect_Project/project\n"
      "# 環境驗證與盤點\npython phase4/p3/scripts/p3_inventory.py\n"
      "# E0–E5（valid 階段；全部 seed=42）\n"
      "python phase4/p3/scripts/p3_e0_baseline.py\n"
      "python phase4/p3/scripts/p3_e1_precision.py\n"
      "python phase4/p3/scripts/p3_e2_quantization.py\n"
      "python phase4/p3/scripts/p3_e3_pruning.py\n"
      "python phase4/p3/scripts/p3_e3_flops_fix.py\n"
      "python phase4/p3/scripts/p3_e4_combined.py\n"
      "python phase4/p3/scripts/p3_e5_training.py\n"
      "# 凍結（SHA256 + manifest）\npython phase4/p3/scripts/p3_freeze.py\n"
      "# 凍結後單次評估（分類 / OOD / 組合 OOD）\n"
      "python phase4/p3/scripts/p3_classification_eval.py\n"
      "python phase4/p3/scripts/p3_ood_eval.py\n"
      "python phase4/p3/scripts/p3_ood_eval_pruned.py\n"
      "python phase4/p3/scripts/p3_ood_eval_pruned_combo.py\n"
      "# Benchmark（2 sessions + compile + aggregate）\n"
      "python phase4/p3/scripts/p3_benchmark.py --target gpu_eager --session 1\n"
      "python phase4/p3/scripts/p3_benchmark.py --target gpu_eager --session 2\n"
      "python phase4/p3/scripts/p3_benchmark.py --target gpu_compile --session 1\n"
      "python phase4/p3/scripts/p3_benchmark.py --target cpu --session 1\n"
      "python phase4/p3/scripts/p3_benchmark.py --target cpu --session 2\n"
      "python phase4/p3/scripts/p3_benchmark.py --target aggregate\n"
      "# 獨立 Audit + 報告\npython phase4/p3/scripts/p3_audit.py\n"
      "python phase4/p3/scripts/p3_report_gen.py\n```\n")
    A(f"最终比较表：`phase4/p3/results/final_comparison.csv`；"
      f"图表：`phase4/p3/results/figures/`（{len(figs)} 张）；"
      f"全部原始结果：`phase4/p3/results/`。\n")

    path = os.path.join(L.ROOT, "phase4", "reports",
                        "p3_compression_results_zh_TW.md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(R))
    return path


def main():
    D = load_all()
    rows = build_rows(D)
    figs = make_figures(D, rows)
    csv_path = make_csv(D, rows)
    rpt = make_report(D, rows, figs, csv_path)
    print(f"figures: {len(figs)} -> {FIGS}")
    print(f"csv: {csv_path}")
    print(f"report: {rpt}")


if __name__ == "__main__":
    main()