#!/usr/bin/env python
"""
diag_dtp_probe.py — DECISIVE small-scale check before any full training.

Question: does the v3.1 probe model ACTUALLY shorten the sequence under
hard top-k, and does accuracy survive genuine pruning? (The ep8 val jump
to 0.96 could be a fake keep-all collapse.) We evaluate the probe ckpt on
the independent test set at fixed budgets k in {50,98,147,196} and
dynamic, reporting accuracy + retained tokens + worst-class recall +
batch-1 wall-clock latency. No training, no test-based selection: this is
a diagnostic to decide whether the v3.1 design is worth a full run.
"""
import json
import os
import time

import numpy as np
import torch

import p2_paths  # noqa: F401
import common
import research_eval as RE
from dtp_v31 import DTPv31Hybrid

DEVICE = common.get_device()
DATA = common.DEFAULT_DATA_ROOT
CKPT = os.path.join(p2_paths.P2_MODELS, "dtp_v31_probe_best.pth")
FIXED_KS = (50, 98, 147, 196)


def build():
    ckpt = torch.load(CKPT, map_location=DEVICE, weights_only=False)
    model = DTPv31Hybrid(num_classes=len(common.EXPECTED_CLASSES))
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return model.to(DEVICE).eval(), ckpt


@torch.no_grad()
def eval_policy(model, X, y, policy):
    model.eval()
    model.dynamic_budget = policy[0] == "dynamic"
    if policy[0] == "fixed":
        model.fixed_eval_k = policy[1]
    preds, kept = [], []
    for i in range(X.shape[0]):
        out = model(X[i:i + 1])
        preds.append(out.argmax(1).item())
        kept.append(model.last_retained_tokens - 1)
    pred = np.array(preds)
    kept = np.array(kept)
    acc = float((pred == y).mean())
    # worst-class recall
    rec = []
    for c in range(len(common.EXPECTED_CLASSES)):
        m = y == c
        if m.sum():
            rec.append(float((pred[m] == c).mean()))
    return {"policy": str(policy), "acc": round(acc, 4),
            "mean_tokens": round(float(kept.mean()), 1),
            "min_tokens": int(kept.min()), "max_tokens": int(kept.max()),
            "worst_class_recall": round(min(rec), 4)}


@torch.no_grad()
def latency_bs1(model, X, n=150, repeats=5):
    model.eval()
    model.dynamic_budget = True
    for i in range(min(n, X.shape[0])):
        model(X[i:i + 1])  # warmup
    torch.cuda.synchronize()
    ts = []
    for r in range(repeats):
        t0 = time.time()
        for i in range(min(n, X.shape[0])):
            model(X[i:i + 1])
        torch.cuda.synchronize()
        ts.append((time.time() - t0) / min(n, X.shape[0]) * 1000)
    return round(float(np.mean(ts)), 3), round(float(np.std(ts)), 3)


def main():
    common.set_seed(42)
    model, ckpt = build()
    X, y = RE.load_split_tensors(DATA, "test", DEVICE)
    y = y.cpu().numpy() if torch.is_tensor(y) else np.asarray(y)
    print(f"probe ckpt: model_type={ckpt.get('model_type')} "
          f"best_val={ckpt.get('val_accuracy')} epoch={ckpt.get('epoch')}",
          flush=True)
    print(f"test n={X.shape[0]}", flush=True)
    rows = []
    for k in FIXED_KS:
        rows.append(eval_policy(model, X, y, ("fixed", k)))
        print(rows[-1], flush=True)
    rows.append(eval_policy(model, X, y, ("dynamic",)))
    print(rows[-1], flush=True)
    # latency: dynamic vs full(196)
    model.dynamic_budget = True
    lat_dyn = latency_bs1(model, X)
    model.fixed_eval_k = 196
    model.dynamic_budget = False
    lat_full = latency_bs1(model, X)
    print(f"latency dynamic={lat_dyn} ms  full196={lat_full} ms", flush=True)
    out = {"ckpt": os.path.basename(CKPT), "model_type": ckpt.get("model_type"),
           "probe_best_val": ckpt.get("val_accuracy"),
           "policies": rows,
           "latency_bs1_ms": {"dynamic": lat_dyn, "full196": lat_full}}
    with open(os.path.join(p2_paths.P2_RESULTS, "dtp_v31_probe_diag.json"),
              "w") as f:
        json.dump(out, f, indent=2)
    print("saved dtp_v31_probe_diag.json", flush=True)


if __name__ == "__main__":
    main()