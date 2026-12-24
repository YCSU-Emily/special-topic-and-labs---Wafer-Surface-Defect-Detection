#!/usr/bin/env python
"""
eval_inference_opt.py — Phase 3-C2: inference optimization levers with
REAL wall-clock measurement (user rule: never claim speedup from FLOPs).

Variants per model (ms_nose_rot_caug selected, ms_rot_se_focal E7):
  eager            baseline (clean bs1; cross-checks C3's 0.6477 ms)
  compile_default  torch.compile(mode="default")
  compile_overhead torch.compile(mode="reduce-overhead") (cudagraphs;
                   latency-only variant — accuracy measured on default)
  fp16_eager       model.half() inference
  fp16_compile    half + compile default

Protocol: eval mode, no_grad; bs1 latency = warmup 50 + 200 timed
(perf_counter + cuda synchronize, median) — same as C1/C3 for internal
consistency; test accuracy = single pass over the 702-image test split
(argmax), to verify optimization does not change predictions; compile
wall-time recorded separately. bs8 throughput for compiled default.

Outputs: phase3/results/inference_opt_results.{csv,json} + log.
"""
import csv
import json
import os
import time

import numpy as np
import torch

import p3_paths
import common
import research_eval as RE

DEVICE = common.get_device()
MODELS = ("ms_nose_rot_caug", "ms_rot_se_focal")
WARMUP, N_ITERS = 50, 200


def load_model(name, device):
    for d in (p3_paths.P3_MODELS, p3_paths.P1_MODELS):
        p = os.path.join(d, f"{name}_best.pth")
        if os.path.exists(p):
            ckpt = torch.load(p, map_location=device, weights_only=False)
            return common.build_model_from_ckpt(ckpt, device), p
    raise FileNotFoundError(name)


def lat_bs1(fn, X1, warmup=WARMUP, n=N_ITERS):
    with torch.no_grad():
        for _ in range(warmup):
            fn(X1)
        torch.cuda.synchronize()
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn(X1)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(ts)), float(np.min(ts)), float(np.percentile(ts, 95))


def lat_bs(fn, X, bs):
    reps = (bs + X.shape[0] - 1) // X.shape[0]
    Xb = X.repeat(reps, 1, 1, 1)[:bs]
    with torch.no_grad():
        for _ in range(20):
            fn(Xb)
        torch.cuda.synchronize()
        ts = []
        for _ in range(100):
            t0 = time.perf_counter()
            fn(Xb)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
    med = float(np.median(ts))
    return med, bs / (med / 1000.0)


def test_acc(fn, X, y, bs=64):
    preds = []
    with torch.no_grad():
        for i in range(0, X.shape[0], bs):
            preds.append(fn(X[i:i + bs]).argmax(1).cpu())
    pred = torch.cat(preds).numpy()
    return float((pred == np.asarray(y)).mean())


def main():
    common.set_seed(42)
    X, y = RE.load_split_tensors(common.DEFAULT_DATA_ROOT, "test", DEVICE)
    X1 = X[:1]

    rows = []
    for name in MODELS:
        model, path = load_model(name, DEVICE)
        model.eval()
        base = dict(model=name,
                    checkpoint=os.path.relpath(path,
                                               p3_paths.PROJECT_ROOT))

        # ---- eager ----
        med, mn, p95 = lat_bs1(lambda x: model(x), X1)
        acc = test_acc(lambda x: model(x), X, y)
        bs8_ms, bs8_ips = lat_bs(lambda x: model(x), X, 8)
        rows.append({**base, "variant": "eager", "bs1_ms_median": round(med, 4),
                     "bs1_ms_min": round(mn, 4), "bs1_ms_p95": round(p95, 4),
                     "test_acc": round(acc, 4), "compile_s": None,
                     "bs8_ms": round(bs8_ms, 3),
                     "bs8_img_per_s": round(bs8_ips, 1)})
        print(f"[{name}] eager     bs1={med:.4f}ms acc={acc:.4f} "
              f"bs8={bs8_ips:.0f}img/s", flush=True)
        eager_ms, eager_acc = med, acc

        # ---- compile default ----
        t0 = time.perf_counter()
        try:
            cmodel = torch.compile(model, mode="default")
            with torch.no_grad():
                cmodel(X1)  # trigger compilation
            torch.cuda.synchronize()
            compile_s = time.perf_counter() - t0
            med, mn, p95 = lat_bs1(lambda x: cmodel(x), X1)
            acc = test_acc(lambda x: cmodel(x), X, y)
            bs8_ms, bs8_ips = lat_bs(lambda x: cmodel(x), X, 8)
            rows.append({**base, "variant": "compile_default",
                         "bs1_ms_median": round(med, 4),
                         "bs1_ms_min": round(mn, 4),
                         "bs1_ms_p95": round(p95, 4),
                         "test_acc": round(acc, 4),
                         "compile_s": round(compile_s, 1),
                         "bs8_ms": round(bs8_ms, 3),
                         "bs8_img_per_s": round(bs8_ips, 1),
                         "speedup_vs_eager": round(eager_ms / med, 3)})
            print(f"[{name}] compile_def bs1={med:.4f}ms "
                  f"({eager_ms/med:.2f}x) acc={acc:.4f} compile={compile_s:.0f}s "
                  f"bs8={bs8_ips:.0f}img/s", flush=True)
        except Exception as e:  # honest failure record (rule 8)
            rows.append({**base, "variant": "compile_default",
                         "error": f"{type(e).__name__}: {e}"})
            print(f"[{name}] compile_default FAILED: {e}", flush=True)

        # ---- compile reduce-overhead (latency only) ----
        try:
            omodel = torch.compile(model, mode="reduce-overhead")
            with torch.no_grad():
                omodel(X1)
            torch.cuda.synchronize()
            med, mn, p95 = lat_bs1(lambda x: omodel(x), X1)
            rows.append({**base, "variant": "compile_overhead",
                         "bs1_ms_median": round(med, 4),
                         "bs1_ms_min": round(mn, 4),
                         "bs1_ms_p95": round(p95, 4),
                         "test_acc": None,
                         "note": "latency-only (cudagraphs); accuracy on "
                                 "compile_default",
                         "speedup_vs_eager": round(eager_ms / med, 3)})
            print(f"[{name}] compile_overhead bs1={med:.4f}ms "
                  f"({eager_ms/med:.2f}x)", flush=True)
        except Exception as e:
            rows.append({**base, "variant": "compile_overhead",
                         "error": f"{type(e).__name__}: {e}"})
            print(f"[{name}] compile_overhead FAILED: {e}", flush=True)

        # ---- fp16 eager ----
        hmodel = load_model(name, DEVICE)[0].eval().half()
        X1h, Xh = X1.half(), X.half()
        yh = y  # labels unchanged
        med, mn, p95 = lat_bs1(lambda x: hmodel(x), X1h)
        acc = test_acc(lambda x: hmodel(x), Xh, yh)
        rows.append({**base, "variant": "fp16_eager",
                     "bs1_ms_median": round(med, 4),
                     "bs1_ms_min": round(mn, 4), "bs1_ms_p95": round(p95, 4),
                     "test_acc": round(acc, 4), "compile_s": None,
                     "speedup_vs_eager": round(eager_ms / med, 3)})
        print(f"[{name}] fp16_eager bs1={med:.4f}ms "
              f"({eager_ms/med:.2f}x) acc={acc:.4f}", flush=True)
        del hmodel
        torch.cuda.empty_cache()

        # ---- fp16 + compile ----
        try:
            hmodel2 = load_model(name, DEVICE)[0].eval().half()
            t0 = time.perf_counter()
            hc = torch.compile(hmodel2, mode="default")
            with torch.no_grad():
                hc(X1h)
            torch.cuda.synchronize()
            compile_s = time.perf_counter() - t0
            med, mn, p95 = lat_bs1(lambda x: hc(x), X1h)
            acc = test_acc(lambda x: hc(x), Xh, yh)
            rows.append({**base, "variant": "fp16_compile",
                         "bs1_ms_median": round(med, 4),
                         "bs1_ms_min": round(mn, 4),
                         "bs1_ms_p95": round(p95, 4),
                         "test_acc": round(acc, 4),
                         "compile_s": round(compile_s, 1),
                         "speedup_vs_eager": round(eager_ms / med, 3)})
            print(f"[{name}] fp16_compile bs1={med:.4f}ms "
                  f"({eager_ms/med:.2f}x) acc={acc:.4f} "
                  f"compile={compile_s:.0f}s", flush=True)
            del hc
        except Exception as e:
            rows.append({**base, "variant": "fp16_compile",
                         "error": f"{type(e).__name__}: {e}"})
            print(f"[{name}] fp16_compile FAILED: {e}", flush=True)
        torch.cuda.empty_cache()
        del model
        torch.cuda.empty_cache()

    out_json = os.path.join(p3_paths.P3_RESULTS, "inference_opt_results.json")
    with open(out_json, "w") as f:
        json.dump({"config": {"device": str(DEVICE),
                             "torch": torch.__version__,
                             "protocol": "bs1 warmup50+200 median, "
                             "perf_counter+sync; test acc single pass",
                             "warmup": WARMUP, "iters": N_ITERS},
                   "rows": rows}, f, indent=2)
    out_csv = os.path.join(p3_paths.P3_RESULTS, "inference_opt_results.csv")
    with open(out_csv, "w", newline="") as f:
        keys = ["model", "checkpoint", "variant", "bs1_ms_median",
                "bs1_ms_min", "bs1_ms_p95", "speedup_vs_eager",
                "test_acc", "compile_s", "bs8_ms", "bs8_img_per_s",
                "note", "error"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"saved {out_json} and {out_csv}", flush=True)


if __name__ == "__main__":
    main()