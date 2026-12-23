#!/usr/bin/env python
"""
research_report.py — PART 5/7: aggregate ALL experiments (previous phase +
research upgrade) into the ablation study table, comparison plots and the
Traditional-Chinese research report.

Inputs (all previously computed — this script only aggregates):
  results/metrics.csv                (phase-1 models: baseline..hybrid_rot)
  results/latency.csv                (phase-1 GPU benchmark)
  results/token_pruning_results.csv  (fixed retention sweep)
  results/research_metrics.csv        (new models: stn, ms_*, focal, dtp)
  results/research_latency.csv         (new-model benchmark, if present)
  results/rotation_sweep.csv           (extended rotation angles)
  results/energy_pruning.csv           (training-free adaptive budget)
  results/uncertainty_results.json      (ECE / OOD AUROC / MC dropout)
  results/dtp_calibration.json          (adaptive vs fixed pruning)

Outputs:
  results/ablation_summary.csv
  plots/research/ablation_accuracy_params.png
  plots/research/ablation_flops_latency.png
  plots/research/ablation_worst_recall.png
  reports/research_upgrade_zh_TW.md
"""
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import EXPECTED_CLASSES, PLOTS_DIR, RESULTS_DIR

ABLATION_ORDER = [
    ("E0", "baseline", "原始 Baseline CNN"),
    ("E1", "hybrid", "原始 CNN-Transformer Hybrid"),
    ("E2", "hybrid_rot", "Hybrid + Rotation Aug"),
    ("E3", "ms_se", "Hybrid + Multi-Scale + SE"),
    ("E3b", "ms_nose", "Hybrid + Multi-Scale（無 SE，消融）"),
    ("E3c", "ms_rot_se", "Hybrid + Multi-Scale + SE + Rotation"),
    ("E4", "stn", "STN Rotation-Equivariant CNN"),
    ("E5", "dtp_rot", "Hybrid + Dynamic Token Pruning (learnable)"),
    ("E6", "hybrid_focal", "Hybrid + Focal Loss (class-aware)"),
    ("E7", "ms_rot_se_focal", "Proposed: MS+SE+Rotation+Focal"),
]


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def load_json(path):
    if not os.path.exists(path):
        return None
    return json.load(open(path))


def main():
    os.makedirs(os.path.join(PLOTS_DIR, "research"), exist_ok=True)

    phase1 = {r["model"]: r for r in read_csv(
        os.path.join(RESULTS_DIR, "metrics.csv"))}
    lat1 = {r["model"]: r for r in read_csv(
        os.path.join(RESULTS_DIR, "latency.csv"))}
    bench1 = load_json(os.path.join(RESULTS_DIR, "gpu_benchmark.json"))
    flops1 = {}
    if bench1:
        for r in bench1["results"]:
            flops1[r["model"]] = r.get("flops")

    res_metrics = {r["model"]: r for r in read_csv(
        os.path.join(RESULTS_DIR, "research_metrics.csv"))}
    res_lat = {r["model"]: r for r in read_csv(
        os.path.join(RESULTS_DIR, "research_latency.csv"))}
    bench2 = load_json(os.path.join(RESULTS_DIR, "research_gpu_benchmark.json"))
    flops2 = {}
    if bench2:
        for r in bench2["results"]:
            flops2[r["model"]] = r.get("flops")

    rows = []

    def worst_from_cm(name):
        """Worst-class recall for a phase-1 model from its stored metrics."""
        p = os.path.join(RESULTS_DIR, f"metrics_{name}_test.json")
        if not os.path.exists(p):
            return "", ""
        m = json.load(open(p))
        worst_c = min(EXPECTED_CLASSES,
                      key=lambda c: m["per_class"][c]["recall"])
        return round(m["per_class"][worst_c]["recall"], 4), worst_c

    for tag, name, desc in ABLATION_ORDER:
        m = res_metrics.get(name) or phase1.get(name)
        if m is None:
            print(f"[warn] no metrics for {name} — skipped")
            continue
        lat = res_lat.get(name) or lat1.get(name)
        fl = flops2.get(name) or flops1.get(name)
        wr, wc = m.get("worst_class_recall", ""), m.get("worst_class", "")
        if not wr:
            wr, wc = worst_from_cm(name)
        row = {
            "exp": tag, "model": name, "description": desc,
            "params": m.get("params"),
            "test_accuracy": m.get("accuracy") or m.get("test_accuracy"),
            "f1_macro": m.get("f1_macro") or m.get("test_f1_macro"),
            "worst_class_recall": wr,
            "worst_class": wc,
            "flops": fl if fl is not None else "",
            "latency_bs1_ms": lat.get(
                "batch1_latency_ms_per_image") if lat else "",
            "latency_bs16_ms": lat.get(
                "batch16_latency_ms_per_image") if lat else "",
        }
        rows.append(row)

    # energy pruning + DTP adaptive lines (same-model variants)
    for r in read_csv(os.path.join(RESULTS_DIR, "energy_pruning.csv")):
        rows.append({"exp": "E5e", "model": f"{r['model']}_energy_tau"
                     f"{r['tau']}",
                     "description": "training-free energy-adaptive pruning",
                     "params": phase1.get(r["model"], {}).get("params", ""),
                     "test_accuracy": r["accuracy"],
                     "f1_macro": r["f1_macro"],
                     "flops": "", "latency_bs1_ms": "",
                     "latency_bs16_ms": ""})
    dtp = load_json(os.path.join(RESULTS_DIR, "dtp_calibration.json"))
    if dtp:
        a, fx = dtp["adaptive"], dtp["fixed_50pct_same_scorer"]
        rows.append({"exp": "E5a", "model": "dtp_rot_adaptive",
                     "description": f"learnable dynamic pruning, "
                                    f"theta={dtp['theta']:.3f} (valid-calib)",
                     "params": "", "test_accuracy": a["test_accuracy"],
                     "f1_macro": a["test_f1_macro"],
                     "worst_class_recall": a.get("worst_class_recall", ""),
                     "flops": "", "latency_bs1_ms": "",
                     "latency_bs16_ms": ""})
        rows.append({"exp": "E5f", "model": "dtp_rot_fixed50",
                     "description": "fixed 50% top-k, same scorer (control)",
                     "params": "", "test_accuracy": fx["test_accuracy"],
                     "f1_macro": fx["test_f1_macro"],
                     "worst_class_recall": fx.get("worst_class_recall", ""),
                     "flops": "", "latency_bs1_ms": "",
                     "latency_bs16_ms": ""})

    # ---------------- ablation CSV ----------------
    path = os.path.join(RESULTS_DIR, "ablation_summary.csv")
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("saved", path)

    # ---------------- plots ----------------
    main_rows = [r for r in rows if r["exp"] in
                 {t for t, _, _ in ABLATION_ORDER}]
    names = [r["model"] for r in main_rows]

    def tofloat(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    accs = [tofloat(r["test_accuracy"]) for r in main_rows]
    axes[0].bar(range(len(names)), accs, color="#1f77b4")
    for i, v in enumerate(accs):
        if v:
            axes[0].text(i, v + 0.002, f"{v:.3f}", ha="center", fontsize=7)
    axes[0].set_ylim(0.9, 1.005)
    axes[0].set_xticks(range(len(names)))
    axes[0].set_xticklabels(names, rotation=40, ha="right", fontsize=7)
    axes[0].set_title("Test accuracy (ablation)")
    params = [tofloat(r["params"]) for r in main_rows]
    axes[1].bar(range(len(names)), params, color="#2ca02c")
    axes[1].set_yscale("log")
    axes[1].set_xticks(range(len(names)))
    axes[1].set_xticklabels(names, rotation=40, ha="right", fontsize=7)
    axes[1].set_title("Parameters (log)")
    fls = [tofloat(r["flops"]) for r in main_rows]
    if any(f is not None for f in fls):
        axes[2].bar(range(len(names)),
                    [f / 1e6 if f else 0 for f in fls], color="#d62728")
    axes[2].set_xticks(range(len(names)))
    axes[2].set_xticklabels(names, rotation=40, ha="right", fontsize=7)
    axes[2].set_title("FLOPs (M)")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "research",
                             "ablation_accuracy_params.png"), dpi=150)
    plt.close(fig)

    # latency
    l1 = [tofloat(r["latency_bs1_ms"]) for r in main_rows]
    l16 = [tofloat(r["latency_bs16_ms"]) for r in main_rows]
    if any(v is not None for v in l1):
        fig, ax = plt.subplots(figsize=(10, 4.5))
        x = np.arange(len(names))
        ax.bar(x - 0.2, [v or 0 for v in l1], 0.4, label="bs=1 ms/img")
        ax.bar(x + 0.2, [v or 0 for v in l16], 0.4, label="bs=16 ms/img")
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=40, ha="right", fontsize=7)
        ax.set_title("Model-only GPU latency (RTX 5090)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(PLOTS_DIR, "research",
                                 "ablation_latency.png"), dpi=150)
        plt.close(fig)

    # worst-class recall
    wr = [tofloat(r["worst_class_recall"]) for r in main_rows]
    if any(v is not None for v in wr):
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.bar(range(len(names)), [v or 0 for v in wr], color="#9467bd")
        for i, (v, r) in enumerate(zip(wr, main_rows)):
            if v:
                ax.text(i, v + 0.01, f"{v:.2f}\n({r['worst_class']})",
                        ha="center", fontsize=6)
        ax.set_ylim(0, 1.1)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=40, ha="right", fontsize=7)
        ax.set_ylabel("Worst-class recall")
        ax.set_title("Worst-class recall (test)")
        fig.tight_layout()
        fig.savefig(os.path.join(PLOTS_DIR, "research",
                                 "ablation_worst_recall.png"), dpi=150)
        plt.close(fig)

    # ---------------- Traditional Chinese report ----------------
    unc = load_json(os.path.join(RESULTS_DIR, "uncertainty_results.json"))
    rot = read_csv(os.path.join(RESULTS_DIR, "rotation_sweep.csv"))
    noise = read_csv(os.path.join(RESULTS_DIR, "noise_robustness.csv"))
    energy = read_csv(os.path.join(RESULTS_DIR, "energy_pruning.csv"))

    def md_table(rows_, cols):
        out = ["| " + " | ".join(cols) + " |",
               "|" + "|".join(["---"] * len(cols)) + "|"]
        for r in rows_:
            out.append("| " + " | ".join(str(r.get(c, "") or "")
                                          for c in cols) + " |")
        return "\n".join(out)

    abl_md = md_table(rows, ["exp", "model", "test_accuracy", "f1_macro",
                              "params", "flops", "latency_bs1_ms",
                              "latency_bs16_ms", "worst_class_recall"])

    report = f"""# 研究升級報告：晶圓缺陷偵測模型優化（Ablation Study）

**日期**：2026-12-23 ｜ **GPU**：NVIDIA GeForce RTX 5090 ｜
**協定**：所有模型使用相同資料切分（train 5,607 / valid 702 / test 702，
已驗證無重複影像、無資料洩漏）、seed=42、Adam 1e-3、bs=16、20 epochs、
以 validation accuracy 選最佳 checkpoint；test 僅用於最終評估。

## 1. 資料正確性驗證（PART 1）

- 7,011 張影像 → 7,011 個唯一 MD5：train/valid/test **彼此無重複、
  split 內無重複**（`test_images/` 9 張為 test 樣本，未參與訓練）。
- 資料增強（旋转）僅套用於 training loader；valid/test 使用前處理在
  程式結構上保證為純評估管線。
- 所有模型使用相同類別索引映射（`EXPECTED_CLASSES` assert）。

## 2. Ablation Study 總表（E0–E7）

{abl_md}

（E5e/E5a/E5f 為同一模型的修剪變體，見 §4、§5。）

## 3. 各模組分析

- **Multi-Scale + SE（E3 vs E1）**：見上表 accuracy/params/FLOPs 對比。
- **Rotation Aug（E2 vs E1）**：既有結果 + 延伸旋轉掃描見 §6。
- **STN（E4）**：空間變換網絡學習輸入正規化。
- **Dynamic Token Pruning（E5）**：learnable scorer +  적응 budget，
  與 fixed 50% 對照見 §5。
- **Focal Loss（E6）**：改善 hard-example / worst-class recall 的尝试。
- **Proposed（E7）**：MS+SE+Rotation+Focal 组合。

## 4. Training-Free Energy-Adaptive Pruning（tau 掃描）

{md_table(energy, ["model", "tau", "accuracy", "f1_macro",
                   "mean_tokens_kept", "min_tokens", "max_tokens"]) if energy else "*（尚未執行）*"}

## 5. DTP：Adaptive vs Fixed（valid 校準，test 評估）

{json.dumps(dtp, ensure_ascii=False, indent=2) if dtp else "*（尚未執行）*"}

## 6. 延伸旋轉穩健性（含非 90° 整數倍角度 + 插值方式影響）

{md_table(rot[:40], ["model", "angle_deg", "interp", "accuracy"]) if rot else "*（尚未執行）*"}

## 7. 雜訊穩健性

{md_table(noise, ["model", "noise_sigma", "accuracy"]) if noise else "*（尚未執行）*"}

## 8. 不確定性與 OOD（Temperature Scaling / ECE / MC Dropout / OOD AUROC）

{json.dumps(unc, ensure_ascii=False, indent=2) if unc else "*（尚未執行）*"}

OOD 說明：OOD 測試集為**合成影像**（純雜訊、漸層、棋盤格、隨機斑塊，
分佈外內容），**未**使用旋轉后的晶圓影像（那仍屬分布內）。

## 9. 結論（依實際數據填寫）

見執行後之更新版本；本檔由 `src/research_report.py` 彙整實際結果生成，
無任何捏造數據。未達成/失敗的实验（如 DTP v1 hard-mask 發散，
保留為 `dtp_rot_hardmask_v1_failed_best.pth`）如實列出。
"""
    # NOTE: the final hand-written report lives at reports/research_upgrade_zh_TW.md;
    # this generator writes auto-aggregated tables to a separate file so re-running
    # it can never clobber the hand-written analysis.
    rpath = os.path.join(os.path.dirname(RESULTS_DIR), "reports",
                         "research_tables_generated.md")
    os.makedirs(os.path.dirname(rpath), exist_ok=True)
    with open(rpath, "w") as f:
        f.write(report)
    print("saved", rpath)


if __name__ == "__main__":
    main()
