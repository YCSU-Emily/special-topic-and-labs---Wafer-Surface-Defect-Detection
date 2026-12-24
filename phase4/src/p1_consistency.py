#!/usr/bin/env python
"""
p1_consistency.py — Phase 4 P1: eager-vs-compiled prediction consistency
on the FULL test set (702 images), for all four torch.compile modes.

User gate: compiled accuracy must be ACTUALLY verified before any
"lossless speedup" claim; argmax agreement alone is NOT sufficient.
Measured per mode:
  - logits max absolute error, logits MAE
  - mean relative error (elementwise with eps, + normalized variant)
  - argmax agreement
  - accuracy (eager vs compiled), macro F1 (eager vs compiled)
  - per-class prediction consistency (conditional agreement, per-class
    accuracy/recall eager vs compiled)
  - flip inventory (up to 20 examples with confidences)

Read-only: phase3 model + data. Writes phase4/results only.
Methodology note: bs1 per-image forwards (matches deployment path;
HybridMS has no BatchNorm/LayerNorm-across-batch, so no batch coupling).
"""
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.metrics import f1_score, recall_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "phase3", "src"))
import p3_paths          # noqa: E402
import common            # noqa: E402
import research_eval as RE  # noqa: E402

DEVICE = common.get_device()
MODES = ["default", "reduce-overhead",
         "max-autotune-no-cudagraphs", "max-autotune"]
CKPT = os.path.join(p3_paths.P3_MODELS, "ms_nose_rot_caug_best.pth")
EPS = 1e-6


def log(msg):
    print(msg, flush=True)


def load_model():
    ck = torch.load(CKPT, map_location=DEVICE, weights_only=False)
    model = common.build_model_from_ckpt(ck, DEVICE)
    model.eval()
    return model


def per_image_logits(fn, X):
    outs = []
    with torch.no_grad():
        for i in range(X.shape[0]):
            outs.append(fn(X[i:i + 1])[0].float().cpu().numpy())
    return np.stack(outs).astype(np.float64)


def metrics_against(y, pred):
    return {"accuracy": float((pred == y).mean()),
            "macro_f1": float(f1_score(y, pred, average="macro"))}


def per_class(y, pred_e, pred_c, classes):
    rec_e = recall_score(y, pred_e, average=None,
                         labels=list(range(len(classes))))
    out = {}
    for ci, c in enumerate(classes):
        mask_e = pred_e == ci
        n = int(mask_e.sum())
        agree = int((mask_e & (pred_c == ci)).sum()) if n else 0
        out[c] = {
            "n_eager": n,
            "conditional_agreement": round(agree / n, 6) if n else None,
            "accuracy_eager": round(float((pred_e[mask_e] == y[mask_e]).mean()), 6) if n else None,
            "accuracy_compiled": round(float((pred_c[mask_e] == y[mask_e]).mean()), 6) if n else None,
            "recall_eager": round(float(rec_e[ci]), 6),
        }
    return out


def main():
    t_start = time.time()
    model = load_model()
    X, y = RE.load_split_tensors(common.DEFAULT_DATA_ROOT, "test", DEVICE)
    y_np = np.asarray(y)
    classes = list(common.EXPECTED_CLASSES)
    log(f"[consistency] test images={X.shape[0]} model={CKPT}")

    # ---- eager reference ----
    t0 = time.time()
    eager = per_image_logits(model, X)
    log(f"[consistency] eager pass done in {time.time()-t0:.1f}s")
    pred_e = eager.argmax(1)
    em = metrics_against(y_np, pred_e)
    np.save(os.path.join(ROOT, "phase4", "results",
                         "p1_eager_logits.npy"), eager)
    result = {"model": "ms_nose_rot_caug (seed42)",
              "n_test": int(X.shape[0]),
              "classes": classes, "eager": em, "modes": {}}

    # ---- each compile mode ----
    for mode in MODES:
        log(f"[consistency] compiling mode={mode} ...")
        t0 = time.time()
        cmodel = torch.compile(model, mode=mode)
        _ = cmodel(X[0:1])          # trigger compile
        torch.cuda.synchronize()
        compile_s = round(time.time() - t0, 2)
        comp = per_image_logits(cmodel, X)
        pred_c = comp.argmax(1)
        cm = metrics_against(y_np, pred_c)

        delta = np.abs(comp - eager)
        denom = np.abs(eager) + EPS
        rel_elem = delta / denom
        flips = np.where(pred_e != pred_c)[0]
        entry = {
            "compile_s": compile_s,
            "logits_max_abs_err": float(delta.max()),
            "logits_mae": float(delta.mean()),
            "mean_rel_err_elementwise": float(rel_elem.mean()),
            "p99_rel_err_elementwise": float(np.percentile(rel_elem, 99)),
            "normalized_rel_err": float(delta.mean() / (np.abs(eager).mean() + 1e-12)),
            "argmax_agreement": float((pred_e == pred_c).mean()),
            "compiled": cm,
            "accuracy_lossless": bool(cm["accuracy"] == em["accuracy"]),
            "macro_f1_lossless": bool(cm["macro_f1"] == em["macro_f1"]),
            "n_flips": int(len(flips)),
            "flip_examples": [
                {"idx": int(i), "eager_pred": classes[pred_e[i]],
                 "compiled_pred": classes[pred_c[i]],
                 "eager_true_conf": float(eager[i][pred_e[i]]),
                 "compiled_true_conf": float(comp[i][pred_c[i]])}
                for i in flips[:20]],
            "per_class": per_class(y_np, pred_e, pred_c, classes),
        }
        result["modes"][mode] = entry
        log(f"[consistency] {mode}: max|Δ|={entry['logits_max_abs_err']:.3e} "
            f"MAE={entry['logits_mae']:.3e} argmax={entry['argmax_agreement']:.6f} "
            f"acc {em['accuracy']:.4f}->{cm['accuracy']:.4f} "
            f"f1 {em['macro_f1']:.4f}->{cm['macro_f1']:.4f} "
            f"flips={entry['n_flips']} compile={compile_s}s")
        del cmodel
        torch._dynamo.reset()
        torch.cuda.empty_cache()

    result["total_s"] = round(time.time() - t_start, 1)
    out = os.path.join(HERE, "..", "results", "p1_consistency.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    log(f"saved {os.path.abspath(out)}")


if __name__ == "__main__":
    main()