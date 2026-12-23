#!/usr/bin/env python
"""
compare_experiments.py — aggregate every experiment into the required
deliverable tables and check them against the predefined targets (PART 10).

Outputs:
  results/metrics.csv        — all models: params, size, FLOPs, accuracy,
                               macro/weighted F1, latency, reduction %, speedup
  results/class_recall.csv    — per-class recall for every model
  results/rotation_results.csv— rotation robustness (copied/normalized)
  results/token_pruning_results.csv (produced by token_pruning.py)
  reports/experiment_summary.md — target-vs-actual summary table
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import EXPECTED_CLASSES, RESULTS_DIR

REPORTS = os.path.join(os.path.dirname(RESULTS_DIR), "reports")

TARGETS = {
    "latency_reduction_pct": 20.0,
    "param_reduction_pct": 20.0,
    "accuracy_drop_pp": 2.0,
    "macro_f1_drop_pp": 2.0,
    "minority_recall_drop_pp": 3.0,
}


def load_json(name):
    p = os.path.join(RESULTS_DIR, name)
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    metrics = load_json("model_comparison.json")  # filled below from CSVs
    cmp_rows = list(csv.DictReader(open(os.path.join(RESULTS_DIR, "model_comparison.csv"))))
    bench = load_json("gpu_benchmark.json")
    bench_rows = {r["model"]: r for r in (bench["results"] if bench else [])}
    rot = load_json("rotation_robustness.json")
    tp = list(csv.DictReader(open(os.path.join(RESULTS_DIR, "token_pruning_results.csv")))) \
        if os.path.exists(os.path.join(RESULTS_DIR, "token_pruning_results.csv")) else []

    base = next((r for r in cmp_rows if r["model"] == "baseline"), None)
    base_bench = bench_rows.get("baseline")

    # ---------- metrics.csv ----------
    out_rows = []
    for r in cmp_rows:
        name = r["model"]
        b = bench_rows.get(name, {})
        row = {
            "model": name,
            "params": r["params"],
            "file_size_MB": r["file_size_MB"],
            "flops": b.get("flops", ""),
            "macs": b.get("macs", ""),
            "test_accuracy": r["test_accuracy"],
            "test_f1_macro": r["test_f1_macro"],
            "test_f1_weighted": r["test_f1_weighted"],
            "valid_accuracy": r["valid_accuracy"],
            "latency_bs1_ms_per_image": b.get("batch1_latency_ms_per_image", ""),
            "latency_bs16_ms_per_image": b.get("batch16_latency_ms_per_image", ""),
            "fps_bs1": b.get("batch1_fps", ""),
            "fps_bs16": b.get("batch16_fps", ""),
            "end_to_end_ms_per_image": b.get("end_to_end_ms_per_image", ""),
        }
        if base and name != "baseline":
            bp = int(base["params"]); pp = int(r["params"])
            row["param_reduction_pct"] = round((bp - pp) / bp * 100, 2)
            row["accuracy_drop_pp"] = round(
                (float(base["test_accuracy"]) - float(r["test_accuracy"])) * 100, 2)
            row["macro_f1_drop_pp"] = round(
                (float(base["test_f1_macro"]) - float(r["test_f1_macro"])) * 100, 2)
            if base_bench:
                bl = base_bench["batch1_latency_ms_per_image"]
                ol = b.get("batch1_latency_ms_per_image")
                if ol:
                    row["latency_reduction_pct_bs1"] = round((bl - ol) / bl * 100, 2)
                    row["speedup_bs1"] = round(bl / ol, 3)
        out_rows.append(row)
    # add token-pruning rows (same weights, different inference config)
    for t in tp:
        out_rows.append({
            "model": f"{t['model']}_tp{int(float(t['retention'])*100)}",
            "params": "", "file_size_MB": "", "flops": "", "macs": "",
            "test_accuracy": t["test_accuracy"],
            "test_f1_macro": t["f1_macro"],
            "test_f1_weighted": "", "valid_accuracy": "",
            "latency_bs1_ms_per_image": t["latency_bs1_ms_per_image"],
            "latency_bs16_ms_per_image": t["latency_bs16_ms_per_image"],
            "fps_bs1": t["fps_bs1"], "fps_bs16": t["fps_bs16"],
            "end_to_end_ms_per_image": "",
            "retained_tokens": t["retained_tokens_per_image"],
        })
    all_keys = []
    for row in out_rows:
        for k in row:
            if k not in all_keys:
                all_keys.append(k)
    with open(os.path.join(RESULTS_DIR, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
        w.writeheader(); w.writerows(out_rows)

    # ---------- class_recall.csv ----------
    pcr = list(csv.DictReader(open(os.path.join(RESULTS_DIR,
                                                "per_class_recall_comparison.csv"))))
    with open(os.path.join(RESULTS_DIR, "class_recall.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class"] + [k for k in pcr[0].keys() if k != "class"])
        for r in pcr:
            w.writerow([r["class"]] + [r[k] for k in r.keys() if k != "class"])

    # ---------- rotation_results.csv ----------
    if rot:
        with open(os.path.join(RESULTS_DIR, "rotation_results.csv"), "w",
                  newline="") as f:
            w = csv.writer(f)
            w.writerow(["model", "angle_deg", "accuracy", "f1_macro"] +
                       [f"recall_{c}" for c in EXPECTED_CLASSES])
            for name, per in rot["results"].items():
                for ang in rot["angles"]:
                    r = per[str(ang)]
                    w.writerow([name, ang, r["accuracy"], r["f1_macro"]] +
                               [r["per_class_recall"][c] for c in EXPECTED_CLASSES])

    # ---------- targets check ----------
    summary = ["# Experiment Summary — targets vs. actual\n",
               "| Target | Threshold | Best achieved | Status |",
               "|---|---|---|---|"]
    notes = []

    def check(label, threshold, achieved, higher_is_better=True):
        ok = (achieved >= threshold) if higher_is_better else (achieved <= threshold)
        summary.append(f"| {label} | {threshold} | {achieved} | "
                       f"{'ACHIEVED' if ok else 'NOT MET'} |")
        if not ok:
            notes.append(f"- {label}: target {threshold}, actual {achieved}")

    # param reduction: best model meeting accuracy constraints
    cands = [r for r in out_rows if r["model"] not in ("baseline",) and
             r.get("param_reduction_pct") not in ("", None)]
    if cands and base:
        ok_cands = [r for r in cands
                    if float(r.get("accuracy_drop_pp", 99) or 99) <= TARGETS["accuracy_drop_pp"]]
        best = max(ok_cands or cands, key=lambda r: float(r["param_reduction_pct"]))
        check("Parameter reduction (vs baseline)", TARGETS["param_reduction_pct"],
              best["param_reduction_pct"])
        notes.append(f"Best param-reduction candidate: {best['model']} "
                     f"({best['param_reduction_pct']}%, accuracy drop "
                     f"{best.get('accuracy_drop_pp','?')} pp)")

    # latency reduction from benchmark (bs=1 AND bs=16; at bs=1 these tiny
    # models are kernel-launch-bound, so report both honestly)
    if bench_rows.get("baseline"):
        bl = bench_rows["baseline"]["batch1_latency_ms_per_image"]
        bl16 = bench_rows["baseline"]["batch16_latency_ms_per_image"]
        lat_cands = [(m, b) for m, b in bench_rows.items()
                     if m not in ("baseline",) and b.get("batch1_latency_ms_per_image")]
        if lat_cands:
            best_lat = min(lat_cands, key=lambda mb: mb[1]["batch1_latency_ms_per_image"])
            red = (bl - best_lat[1]["batch1_latency_ms_per_image"]) / bl * 100
            check("Inference latency reduction (bs=1, model-only)",
                  TARGETS["latency_reduction_pct"], round(red, 2))
            notes.append(f"Fastest model (bs=1): {best_lat[0]} "
                         f"({best_lat[1]['batch1_latency_ms_per_image']} ms/img vs "
                         f"baseline {bl} ms/img, {red:.1f}% reduction). "
                         f"At bs=1 these sub-0.1ms models are dominated by "
                         f"kernel-launch overhead, not compute.")
        # CNN-only candidates for the bs=16 check
        cnn_cands = [(m, b) for m, b in lat_cands
                     if int(b.get("params", 0)) < 100000]
        if cnn_cands:
            best16 = min(cnn_cands, key=lambda mb: mb[1]["batch16_latency_ms_per_image"])
            red16 = (bl16 - best16[1]["batch16_latency_ms_per_image"]) / bl16 * 100
            check("Inference latency reduction (bs=16, CNN candidates)",
                  TARGETS["latency_reduction_pct"], round(red16, 2))
            notes.append(f"Fastest CNN (bs=16): {best16[0]} "
                         f"({best16[1]['batch16_latency_ms_per_image']} ms/img vs "
                         f"baseline {bl16} ms/img, {red16:.1f}% reduction)")

    # accuracy / F1 degradation of the recommended optimized model
    # (recommendation: highest test accuracy among models with >=20% param cut,
    #  else overall best non-baseline)
    rec = None
    if cands:
        ok_cands2 = [r for r in cands
                    if float(r.get("accuracy_drop_pp", -99) or -99) >= -TARGETS["accuracy_drop_pp"]
                    and float(r.get("param_reduction_pct", 0)) >= TARGETS["param_reduction_pct"]]
        if ok_cands2:
            rec = max(ok_cands2, key=lambda r: float(r["test_accuracy"]))
    if rec is None and len(cmp_rows) > 1:
        rec = max((r for r in cmp_rows if r["model"] != "baseline"),
                  key=lambda r: float(r["test_accuracy"]))
    if rec and base:
        check("Accuracy degradation of recommended model (pp)",
              TARGETS["accuracy_drop_pp"],
              -float(rec.get("accuracy_drop_pp", 0)), higher_is_better=False)
        check("Macro-F1 degradation of recommended model (pp)",
              TARGETS["macro_f1_drop_pp"],
              -float(rec.get("macro_f1_drop_pp", 0)), higher_is_better=False)
        notes.append(f"Recommended optimized model: {rec['model']}")

    # minority-class recall drop (worst per-class recall drop vs baseline).
    # original_reference (old flawed protocol) is EXCLUDED — targets apply to
    # optimized models vs the FIXED baseline.
    detail = {}
    for r in cmp_rows:
        if r["model"] == "original_reference":
            continue
        m = load_json(f"metrics_{r['model']}_test.json")
        if m:
            detail[r["model"]] = m
    if "baseline" in detail:
        worst = None
        for name, m in detail.items():
            if name == "baseline":
                continue
            for c in EXPECTED_CLASSES:
                drop = (detail["baseline"]["per_class"][c]["recall"] -
                        m["per_class"][c]["recall"]) * 100
                if worst is None or drop > worst[2]:
                    worst = (name, c, drop)
        if worst:
            check("Worst per-class Recall degradation (pp)",
                  TARGETS["minority_recall_drop_pp"], round(worst[2], 2),
                  higher_is_better=False)
            notes.append(f"Worst class drop: {worst[1]} in {worst[0]} "
                         f"({worst[2]:.2f} pp)")

    with open(os.path.join(REPORTS, "experiment_summary.md"), "w") as f:
        f.write("\n".join(summary) + "\n\nNotes:\n" + "\n".join(notes) + "\n")

    print("Wrote results/metrics.csv, class_recall.csv, rotation_results.csv,")
    print("reports/experiment_summary.md")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
