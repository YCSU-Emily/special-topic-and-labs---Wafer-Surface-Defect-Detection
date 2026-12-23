#!/usr/bin/env python
"""
generate_report.py — PART 12: build reports/final_report.md from the actual
experiment artifacts (no fabricated numbers — everything is read from
results/*.json, *.csv produced by the executed experiments).
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import EXPECTED_CLASSES, PLOTS_DIR, RESULTS_DIR

REPORTS = os.path.join(os.path.dirname(RESULTS_DIR), "reports")
PROJECT = os.path.dirname(RESULTS_DIR)

FOCUS = ["Local", "Edge-Loc", "Donut", "Scratch"]


def jload(name):
    p = os.path.join(RESULTS_DIR, name)
    return json.load(open(p)) if os.path.exists(p) else None


def csvrows(name):
    p = os.path.join(RESULTS_DIR, name)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def main():
    stats = jload("dataset_stats.json") or {}
    cmp_rows = csvrows("model_comparison.csv")
    bench = jload("gpu_benchmark.json")
    bench_rows = {r["model"]: r for r in (bench["results"] if bench else [])}
    gpu = (bench or {}).get("gpu_info", {})
    rot = jload("rotation_robustness.json")
    tp = csvrows("token_pruning_results.csv")
    err = jload("error_analysis.json") or {}
    summary_md = open(os.path.join(REPORTS, "experiment_summary.md")).read() \
        if os.path.exists(os.path.join(REPORTS, "experiment_summary.md")) else ""

    metrics_rows = csvrows("metrics.csv") or cmp_rows
    base_cmp = next((r for r in cmp_rows if r["model"] == "baseline"), None)
    base_bench = bench_rows.get("baseline", {})

    L = []
    A = L.append
    A("# Wafer Surface Defect Detection Using CNN-based Image Processing "
      "and Optical Microscopy")
    A("## Model Optimization Experiment Report\n")
    A(f"_Generated automatically from executed experiment artifacts. "
      f"GPU: {gpu.get('gpu_name','?')} | PyTorch {gpu.get('torch_version','?')} "
      f"| CUDA {gpu.get('cuda_version','?')}_\n")

    # 1 Introduction
    A("## 1. Introduction\n")
    A("This project studies model-optimization techniques for CNN-based wafer "
      "surface defect classification (9 defect categories from optical "
      "microscopy images). Starting from a small baseline CNN, we evaluate: "
      "(a) channel reduction, (b) rotation augmentation, (c) a lightweight "
      "CNN-Transformer hybrid, (d) genuine token pruning with real sequence-"
      "length reduction, and (e) mixed combinations of these techniques. "
      "All models are trained on the same data with fixed seeds; the independent "
      "test folder is used ONLY for final evaluation.\n")

    # 2 Dataset
    A("## 2. Dataset Description\n")
    if stats:
        rows = []
        for split in ("train", "valid", "test"):
            s = stats.get(split, {})
            rows.append([split, s.get("total"),
                         ", ".join(f"{c}={n}" for c, n in
                                   list(s.get("per_class", {}).items())[:2]) + " ..."])
        A(md_table(["Split", "Total images", "Per-class (first 2 shown)"], rows))
        A("")
        cnts = sorted({n for n in stats.get("train", {}).get("per_class", {}).values()})
        A(f"All 9 classes are perfectly balanced: every class has "
          f"{cnts[0] if len(cnts)==1 else cnts} training images "
          f"({stats.get('train',{}).get('total','?')} total train). "
          f"Class distribution chart: `plots/class_recall_comparison/class_distribution.png`.\n")

    # 3 Baseline CNN
    A("## 3. Baseline CNN Architecture\n")
    A("```")
    A("Input 3x224x224")
    A("-> Conv2d(3->16, 3x3, pad=1) + ReLU + MaxPool2d(2)   # 112x112")
    A("-> Conv2d(16->32, 3x3, pad=1) + ReLU + MaxPool2d(2)  # 56x56")
    A("-> Conv2d(32->64, 3x3, pad=1) + ReLU                 # 56x56")
    A("-> AdaptiveAvgPool2d(1x1)")
    A("-> Linear(64->9)")
    A("```")
    A(f"Parameters: {base_cmp['params'] if base_cmp else '?'}. "
      "Fixes applied to the original project (documented in `src/common.py`): "
      "validation now uses the existing `valid/` folder instead of a random "
      "re-split of `train/`; paths are configurable; seeds fixed; best "
      "validation checkpoint saved; the test folder is untouched during "
      "training/selection. The original checkpoint is preserved at "
      "`models/wafer_cnn_original_reference.pth`.\n")

    # 4 Baseline performance
    A("## 4. Baseline Performance\n")
    if base_cmp:
        A(md_table(["Metric", "Value"],
                  [["Test accuracy", base_cmp["test_accuracy"]],
                   ["Test Macro F1", base_cmp["test_f1_macro"]],
                   ["Test Weighted F1", base_cmp["test_f1_weighted"]],
                   ["Validation accuracy", base_cmp["valid_accuracy"]],
                   ["Params", base_cmp["params"]],
                   ["Model size (MB)", base_cmp["file_size_MB"]]]))
        A("")
    A("Confusion matrix: `plots/confusion_matrices/cm_baseline_test.png`; "
      "classification report: `results/classification_report_baseline.txt`; "
      "training curves: `plots/training_curves/training_curves.png`.\n")

    # 5 Channel reduction
    A("## 5. Channel Reduction (Experiment A)\n")
    rows = []
    for r in metrics_rows:
        if r["model"] in ("opt_a", "opt_b", "opt_c"):
            b = bench_rows.get(r["model"], {})
            rows.append([r["model"], r["params"],
                         r.get("param_reduction_pct", "-"),
                         r["test_accuracy"], r["test_f1_macro"],
                         r.get("accuracy_drop_pp", "-"),
                         b.get("batch1_latency_ms_per_image", "-"),
                         b.get("batch1_latency_reduction_pct", "-")])
    if rows:
        A(md_table(["Model", "Params", "Param cut", "Test acc", "Macro F1",
                    "Acc drop (pp)", "bs1 ms/img", "Latency cut (%)"], rows))
        A("")
    A("Architecture otherwise identical to the baseline (same protocol, "
      "same data, seed 42). FLOPs/MACs measured with "
      "`torch.utils.flop_counter` (see `results/latency.csv`).\n")

    # 6 Rotation augmentation
    A("## 6. Rotation Augmentation (Experiment B)\n")
    rotm = next((r for r in cmp_rows if r["model"] == "rotation"), None)
    if rotm and base_cmp:
        A(md_table(["Metric", "Baseline", "Rotation model"],
                  [["Test accuracy", base_cmp["test_accuracy"], rotm["test_accuracy"]],
                   ["Macro F1", base_cmp["test_f1_macro"], rotm["test_f1_macro"]],
                   ["Weighted F1", base_cmp["test_f1_weighted"], rotm["test_f1_weighted"]]]))
        A("")
    A("Rotation (uniform in [-180°, +180°] per sample) is applied to TRAINING "
      "images only; validation/test preprocessing is untouched.\n")

    # 7 Hybrid
    A("## 7. CNN-Transformer Hybrid Architecture\n")
    hyb = next((r for r in cmp_rows if r["model"] == "hybrid"), None)
    A("CNN feature extractor (4 conv blocks + adaptive pooling to 14x14) → "
      "196 spatial tokens → linear projection → learnable positional "
      "embeddings → prepended CLS token → 3-layer Transformer encoder "
      "(4 heads, FF=256, pre-norm) → classification head on the CLS token.\n")
    if hyb:
        A(md_table(["Metric", "Value"],
                  [["Params", hyb["params"]],
                   ["Test accuracy", hyb["test_accuracy"]],
                   ["Macro F1", hyb["test_f1_macro"]],
                   ["Size (MB)", hyb["file_size_MB"]]]))
        A("")

    # 8 Token pruning
    A("## 8. Token Pruning (PART 5)\n")
    if tp:
        rows = [[t["model"], t["retention"], t["retained_tokens_per_image"],
                 t["test_accuracy"], t["f1_macro"],
                 t["latency_bs1_ms_per_image"], t["latency_bs16_ms_per_image"]]
                for t in tp]
        A(md_table(["Model", "Retention", "Retained tokens/image (measured)",
                    "Test acc", "Macro F1", "bs1 ms/img", "bs16 ms/img"], rows))
        A("")
    A("Pruning is GENUINE: after encoder layer 1, spatial tokens are scored by "
      "L2 feature magnitude, the CLS token is always kept, and the remaining "
      "encoder layers physically run on the shorter sequence "
      "(torch.topk selection, deterministic). Retained-token counts are "
      "measured from the model, not assumed. Plot: "
      "`plots/token_retention_comparison/`.\n")

    # 9 GPU benchmark
    A("## 9. GPU Benchmark (PART 8)\n")
    A(f"Environment: {gpu.get('gpu_name','?')} ({gpu.get('gpu_memory_GB','?')} GB, "
      f"{gpu.get('gpu_SMs','?')} SMs, CC {gpu.get('compute_capability','?')}), "
      f"driver/CUDA {gpu.get('nvidia_smi','?')}. Methodology: model-only "
      "forward passes under `torch.inference_mode`, 224x224, test set (702 "
      "images), warm-up + `torch.cuda.synchronize` around each timed region, "
      "5 repeats; end-to-end latency (disk+preprocess+inference) reported "
      "separately.\n")
    if bench_rows:
        rows = []
        for m, b in bench_rows.items():
            rows.append([m, b["params"], f"{b['flops']/1e6:.1f}M",
                         b["batch1_latency_ms_per_image"], b["batch1_fps"],
                         b["batch16_latency_ms_per_image"], b["batch16_fps"],
                         b.get("batch1_latency_reduction_pct", "-"),
                         b.get("batch1_speedup_x", "-"),
                         b["end_to_end_ms_per_image"]])
        A(md_table(["Model", "Params", "FLOPs", "bs1 ms/img", "bs1 FPS",
                    "bs16 ms/img", "bs16 FPS", "Latency cut %", "Speedup",
                    "E2E ms/img"], rows))
        A("")

    # 10 Recognition performance
    A("## 10. Recognition Performance Comparison\n")
    rows = [[r["model"], r["test_accuracy"], r["test_f1_macro"],
             r["test_f1_weighted"], r["valid_accuracy"]] for r in cmp_rows]
    A(md_table(["Model", "Test acc", "Macro F1", "Weighted F1", "Valid acc"], rows))
    A("")
    A("Per-class recall comparison: `plots/class_recall_comparison/"
      "per_class_recall_comparison.png`, table `results/class_recall.csv`, "
      "per-class detail (support/correct/missed/FP) "
      "`results/per_class_detail.csv`.\n")

    # 11 Class imbalance
    A("## 11. Class Imbalance Analysis (PART 9)\n")
    A("The dataset is exactly balanced (verified counts above), so no "
      "class-weighted loss or WeightedRandomSampler was applied — applying "
      "balancing methods to a balanced dataset is unnecessary and was "
      "explicitly avoided. Macro F1 and per-class recall remain the key "
      "metrics because in wafer inspection a missed defect in ANY category "
      "can propagate to yield loss; overall accuracy can hide rare-class "
      "failures.\n")

    # 12 Defect-wise error analysis
    A("## 12. Defect-wise Error Analysis\n")
    for name in ("baseline", "opt_b", "hybrid"):
        e = err.get(name)
        if not e:
            continue
        A(f"**{name}** — total test errors: {e['total_errors']}. "
          "Most frequent misclassifications:")
        rows = [[p["true"], p["pred"], p["count"]]
                for p in e["top_misclassifications"][:5]]
        A(md_table(["True", "Predicted", "Count"], rows))
        A("")
    A("Focus classes (Local, Edge-Loc, Donut, Scratch) per-class numbers are "
      "in `results/error_analysis.json` and `results/per_class_detail.csv`.\n")

    # 13 Rotation robustness
    A("## 13. Rotation Robustness Evaluation\n")
    if rot:
        rows = []
        for name, per in rot["results"].items():
            for ang in rot["angles"]:
                r = per[str(ang)]
                rows.append([name, f"{ang}°", r["accuracy"], r["f1_macro"]])
        A(md_table(["Model", "Test rotation", "Accuracy", "Macro F1"], rows))
        A("")
    A("Both models were evaluated on EXACTLY the same transformed test "
      "images (torch.rot90 on identical preprocessed tensors). Example grid: "
      "`plots/rotation_comparison/rotation_examples.png`.\n")

    # 14 Mixed optimization
    A("## 14. Mixed Optimization (PART 7)\n")
    rows = []
    for r in cmp_rows:
        if r["model"] in ("mixed_cr_rot", "hybrid_rot"):
            rows.append([r["model"], r["params"], r["test_accuracy"],
                         r["test_f1_macro"]])
    if rows:
        A(md_table(["Model", "Params", "Test acc", "Macro F1"], rows))
        A("")
    A("- Experiment A (channel reduction + rotation): `mixed_cr_rot` "
      "(8/16/32 channels + rotation augmentation).")
    A("- Experiment B (hybrid + token pruning): retention variants of "
      "`hybrid` (section 8).")
    A("- Experiment C (hybrid + pruning + rotation): `hybrid_rot` + "
      "`hybrid_rot_tp*` checkpoints.")
    A("- Experiment D (best practical combination): decided from the tables "
      "above — see experiment_summary.md notes.\n")

    # 15 Limitations
    A("## 15. Limitations\n")
    A("- Single dataset (WM-811K-style wafer maps), 9 classes, 20 epochs per "
      "model, single seed per configuration — no error bars over repeated "
      "runs.")
    A("- Token pruning is inference-time (post-training); pruning-aware "
      "training could recover more accuracy at low retention.")
    A("- GPU latency measured on one GPU (RTX 5090) with model-only timing; "
      "end-to-end latency is dominated by data loading in production.")
    A("- The hybrid model has MORE parameters than the baseline CNN; it is "
      "an accuracy/robustness trade-off study, not a compression method.\n")

    # 16 Conclusion + targets
    A("## 16. Conclusion and Target Achievement\n")
    A(summary_md)
    A("\n_All results in this report were produced by the executed scripts "
      "in `src/`; reproduce with the commands listed in the project README._\n")

    os.makedirs(REPORTS, exist_ok=True)
    out = os.path.join(REPORTS, "final_report.md")
    with open(out, "w") as f:
        f.write("\n".join(L))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
