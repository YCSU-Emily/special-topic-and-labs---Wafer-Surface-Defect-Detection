#!/usr/bin/env python
"""
eval_equivariant.py — Task 3 evaluation: fair comparison of the
equivariant models vs Phase-1 E7 / ms_se / ms_nose.

Per equivariant model:
  * test metrics (accuracy, macro F1, worst-class recall)
  * EXACT invariance verification on 64 real test images (90/180/270 deg)
  * 10-angle rotation sweep (bilinear, same rotate_tensor code path as
    Phase 1 => identical transformed images for every model)
  * FLOPs (FlopCounterMode, grad-enabled forward — Phase-1 methodology)
  * model-only latency bs1/bs16 (warm-up 20 batches, synchronize,
    5 repeats — Phase-1 benchmark_gpu.py methodology)
Outputs: phase2/results/equivariant_metrics.csv, equivariant_rotation.csv,
         equivariant_benchmark.json
Phase-1 files are read for the comparison table, never modified.
"""
import csv
import json
import os
import sys
import time

import numpy as np
import torch

import p2_paths  # noqa: F401
import common
import research_eval as RE
from equivariant_models import EQUIV_REGISTRY

DEVICE = common.get_device()
DATA = common.DEFAULT_DATA_ROOT
ANGLES = (0, 15, 30, 45, 90, 135, 180, 225, 270, 315)


def build_equiv(name, ckpt):
    model = EQUIV_REGISTRY[ckpt["model_type"]](
        num_classes=len(common.EXPECTED_CLASSES),
        **ckpt.get("model_kwargs", {}))
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return model.to(DEVICE)


def count_flops(model, X1):
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fcp:
        model(X1)
    return int(fcp.get_total_flops())


def time_blocks(model, X, batch_size, repeats=5, warmup_batches=20):
    n = X.shape[0]
    with torch.inference_mode():
        for i in range(0, min(warmup_batches * batch_size, n), batch_size):
            model(X[i:i + batch_size])
    torch.cuda.synchronize()
    totals = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            for i in range(0, n, batch_size):
                model(X[i:i + batch_size])
        torch.cuda.synchronize()
        totals.append(time.perf_counter() - t0)
    return totals


def main():
    common.set_seed(42)
    X_test, y_test = RE.load_split_tensors(DATA, "test", DEVICE)
    names = sorted(f[:-len("_best.pth")]
                   for f in os.listdir(p2_paths.P2_MODELS)
                   if f.endswith("_best.pth")
                   and f[:-len("_best.pth")] in EQUIV_REGISTRY)
    print("equivariant checkpoints found:", names, flush=True)

    metric_rows, rot_rows, bench = [], [], []
    per_class_rows, cm_data = [], {}
    for name in names:
        ckpt = torch.load(os.path.join(p2_paths.P2_MODELS,
                                       f"{name}_best.pth"),
                           map_location=DEVICE, weights_only=False)
        model = build_equiv(name, ckpt)
        model.eval()
        n_params = sum(p.numel() for p in model.parameters())

        # ---- test metrics ----
        pred = RE.logits_of(model, X_test).argmax(1).cpu().numpy()
        m = common.full_metrics(y_test, pred)
        worst_c = min(common.EXPECTED_CLASSES,
                      key=lambda c: m["per_class"][c]["recall"])
        metric_rows.append({
            "model": name, "params": n_params,
            "accuracy": round(m["accuracy"], 4),
            "precision_macro": round(m["precision_macro"], 4),
            "recall_macro": round(m["recall_macro"], 4),
            "f1_macro": round(m["f1_macro"], 4),
            "f1_weighted": round(m["f1_weighted"], 4),
            "worst_class": worst_c,
            "worst_class_recall": round(m["per_class"][worst_c]["recall"], 4),
            "val_accuracy_ckpt": ckpt.get("val_accuracy"),
        })
        for c in common.EXPECTED_CLASSES:
            pc = m["per_class"][c]
            per_class_rows.append({
                "model": name, "class": c, "support": pc["support"],
                "recall": round(pc["recall"], 4),
                "precision": round(pc["precision"], 4),
                "f1": round(pc["f1"], 4)})
        cm_data[name] = {"classes": common.EXPECTED_CLASSES,
                         "confusion_matrix": m["confusion_matrix"]}
        print(f"[metrics] {name}: acc={m['accuracy']:.4f} "
              f"f1m={m['f1_macro']:.4f} worst={worst_c} "
              f"({m['per_class'][worst_c]['recall']:.4f})", flush=True)

        # ---- exact invariance on 64 real test images ----
        G = 2 if ckpt["model_type"] == "c2_hybrid" else 4
        rs = (2,) if G == 2 else (1, 2, 3)
        inv_err = {}
        with torch.no_grad():
            base = RE.logits_of(model, X_test[:64])
            for r in rs:
                out = RE.logits_of(model,
                                   RE.rotate_tensor(X_test[:64], 90 * r,
                                                    "nearest"))
                inv_err[90 * r] = float((out - base).abs().max())
        print(f"[invariance] {name}: " +
              ", ".join(f"{k}deg max|dlogit|={v:.2e}"
                       for k, v in inv_err.items()), flush=True)

        # ---- 10-angle sweep (same code path as Phase 1) ----
        for deg in ANGLES:
            Xr = RE.rotate_tensor(X_test, deg, "bilinear")
            p = RE.logits_of(model, Xr).argmax(1).cpu().numpy()
            acc = float((p == y_test).mean())
            rot_rows.append({"model": name, "angle_deg": deg,
                             "interp": "bilinear",
                             "accuracy": round(acc, 4),
                             "invariance_max_dlogit": inv_err.get(
                                 ((deg // 90) * 90) % 360, None)
                             if deg % 90 == 0 else None})
            print(f"[rot] {name} {deg:3d}deg: acc={acc:.4f}", flush=True)

        # ---- FLOPs + latency (Phase-1 methodology) ----
        flops = count_flops(model, X_test[:1])
        rec = {"model": name, "params": n_params, "flops": flops,
               "invariance_max_dlogit": inv_err}
        for bs in (1, 16):
            totals = time_blocks(model, X_test, bs)
            per_img = [t / X_test.shape[0] for t in totals]
            rec[f"batch{bs}_latency_ms_per_image"] = round(
                float(np.mean(per_img)) * 1e3, 4)
            rec[f"batch{bs}_latency_std_ms"] = round(
                float(np.std(per_img)) * 1e3, 4)
            rec[f"batch{bs}_throughput_img_s"] = round(
                1000.0 / rec[f"batch{bs}_latency_ms_per_image"], 1)
        bench.append(rec)
        print(f"[bench] {name}: FLOPs={flops/1e6:.1f}M "
              f"bs1={rec['batch1_latency_ms_per_image']}ms "
              f"bs16={rec['batch16_latency_ms_per_image']}ms", flush=True)
        del model

    # ---- write outputs ----
    def write_csv(rows, fname):
        path = os.path.join(p2_paths.P2_RESULTS, fname)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("saved", path, flush=True)

    write_csv(metric_rows, "equivariant_metrics.csv")
    write_csv(rot_rows, "equivariant_rotation.csv")
    write_csv(per_class_rows, "equivariant_per_class.csv")
    with open(os.path.join(p2_paths.P2_RESULTS,
                           "equivariant_confusion_matrices.json"), "w") as f:
        json.dump(cm_data, f, indent=2)
    with open(os.path.join(p2_paths.P2_RESULTS,
                           "equivariant_benchmark.json"), "w") as f:
        json.dump({"angles": list(ANGLES), "device": torch.cuda.get_device_name(0)
                   if DEVICE == "cuda" else DEVICE,
                   "methodology": "Phase-1 benchmark_gpu.py protocol "
                                 "(warm-up 20 batches, synchronize, 5 "
                                 "repeats, model-only; FlopCounterMode "
                                 "grad-enabled forward)",
                   "results": bench}, f, indent=2)

    # ---- comparison table vs Phase-1 (read-only) ----
    comp = []
    for r in metric_rows:
        comp.append({**r, "source": "phase2"})
    for fname, label in (("research_metrics.csv", "phase1"),):
        p = os.path.join(common.RESULTS_DIR, fname)
        if os.path.exists(p):
            for r in csv.DictReader(open(p)):
                if r["model"] in ("ms_rot_se_focal", "ms_se", "ms_nose",
                                 "hybrid", "baseline"):
                    comp.append({"model": r["model"],
                                 "params": int(r["params"]),
                                 "accuracy": float(r["accuracy"]),
                                 "f1_macro": float(r["f1_macro"]),
                                 "worst_class": r["worst_class"],
                                 "worst_class_recall": float(
                                     r["worst_class_recall"]),
                                 "source": label})
    write_csv(comp, "equivariant_vs_phase1.csv")
    print("\nEquivariant evaluation done.", flush=True)


if __name__ == "__main__":
    main()