#!/usr/bin/env python
"""
latency_breakdown.py — Phase 3-C1: wall-clock latency breakdown (bs1) +
throughput (bs8/32) + peak memory, for the DTP verdict and acceleration
planning.

Why: Phase 2 DTP v3.1 found token pruning cannot speed up this model
(dynamic budget collapsed to keep-all; forced k=50 -> ~1.0x latency).
This script measures WHERE bs1 time actually goes, stage by stage, with
CUDA-event timing inside one forward pass (no isolated-stage distortion):

  stages hooked: b1, b2, b3, b4, lat2, lat3, pool, se, encoder, head_path
  ("other" = total - sum(stages): proj/pos/cls assembly, norm, head,
   python/launch overhead).

Models: ms_rot_se_focal (E7), ms_nose_rot_caug (Phase 3-A selected),
hybrid (E1 control).

Protocol: same GPU, eval mode, no_grad; warmup 50 + 200 timed bs1 iters;
throughput at bs8/bs32 (200 iters, median per-batch latency); peak GPU
memory via torch.cuda.max_memory_allocated.

Outputs: phase3/results/latency_breakdown.{csv,json}
"""
import csv
import json
import os
import time

import numpy as np
import torch

import p3_paths
import common

DEVICE = common.get_device()
MODELS = ("ms_rot_se_focal", "ms_nose_rot_caug", "hybrid")
WARMUP, N_ITERS = 50, 200


def stages_for(model):
    """Hook targets per architecture.

    NOTE: both HybridMS.forward and HybridCNNTransformer.forward iterate
    ``encoder.layers`` manually, so a hook on the encoder Sequential
    itself never fires — hook EACH layer and sum into one bucket.
    """
    if hasattr(model, "b1"):  # HybridMS (E7 / ms_nose_rot_caug)
        return [("b1", model.b1), ("b2", model.b2), ("b3", model.b3),
                ("b4", model.b4), ("lat2", model.lat2), ("lat3", model.lat3),
                ("pool", model.pool), ("se", model.se),
                ("encoder(3L)", list(model.encoder.layers))]
    # HybridCNNTransformer (E1 hybrid): single cnn Sequential, no SE/laterals
    return [("cnn", model.cnn), ("encoder(3L)", list(model.encoder.layers))]


def load_model(name, device):
    for d in (p3_paths.P3_MODELS, p3_paths.P1_MODELS):
        p = os.path.join(d, f"{name}_best.pth")
        if os.path.exists(p):
            ckpt = torch.load(p, map_location=device, weights_only=False)
            return common.build_model_from_ckpt(ckpt, device), p
    raise FileNotFoundError(name)


def measure(model, X1):
    """bs1 stage breakdown via per-stage CUDA-event pairs over N iters."""
    spec = stages_for(model)
    buckets = {name: [] for name, _ in spec}
    handles = []
    for name, mods in spec:
        if not isinstance(mods, (list, tuple)):
            mods = [mods]
        for mod in mods:
            state = {}

            def mk_pre(st):
                def f(_m, _i):
                    st["s"] = torch.cuda.Event(enable_timing=True)
                    st["s"].record()
                return f

            def mk_post(st, bucket):
                def f(_m, _i, _o):
                    st["e"] = torch.cuda.Event(enable_timing=True)
                    st["e"].record()
                    bucket.append((st["s"], st["e"]))
                return f

            handles.append(mod.register_forward_pre_hook(mk_pre(state)))
            handles.append(
                mod.register_forward_hook(mk_post(state, buckets[name])))

    with torch.no_grad():
        for _ in range(WARMUP):
            model(X1)
        torch.cuda.synchronize()
        t_total = []
        for _ in range(N_ITERS):
            t0 = time.perf_counter()
            model(X1)
            torch.cuda.synchronize()
            t_total.append((time.perf_counter() - t0) * 1000.0)
        torch.cuda.synchronize()
    for h in handles:
        h.remove()

    n_iters_total = WARMUP + N_ITERS
    stage_ms = {}
    for name, mods in spec:
        pairs = buckets[name]
        chunk = max(1, len(pairs) // n_iters_total)  # 3 for encoder(3L)
        per_iter = [sum(a.elapsed_time(b) for a, b in pairs[i:i + chunk])
                   for i in range(0, len(pairs) - chunk + 1, chunk)]
        # drop the first chunk if hooks were mid-warmup (shouldn't happen)
        stage_ms[name] = float(np.median(per_iter)) if per_iter else float("nan")
    total = float(np.median(t_total))
    ssum = sum(stage_ms.values())
    stage_ms["other(unhooked+overhead)"] = total - ssum
    stage_ms["total"] = total
    return stage_ms, float(np.max(t_total))


def measure_throughput(model, X, bs):
    # build a real batch of size bs by tiling the sample pool
    reps = (bs + X.shape[0] - 1) // X.shape[0]
    Xb = X.repeat(reps, 1, 1, 1)[:bs]
    with torch.no_grad():
        for _ in range(20):
            model(Xb)
        torch.cuda.synchronize()
        ts = []
        for _ in range(200):
            t0 = time.perf_counter()
            model(Xb)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
    med = float(np.median(ts))
    return med, bs / (med / 1000.0)


def main():
    common.set_seed(42)
    tf = common.get_transforms(False)
    from torchvision import datasets
    ds = datasets.ImageFolder(os.path.join(common.DEFAULT_DATA_ROOT, "test"),
                             transform=tf)
    X = torch.stack([ds[i][0] for i in range(32)]).to(DEVICE)
    X1 = X[:1]

    rows = []
    for name in MODELS:
        model, path = load_model(name, DEVICE)
        model.eval()
        torch.cuda.reset_peak_memory_stats()
        stages, tmax = measure(model, X1)
        peak_bs1 = torch.cuda.max_memory_allocated() / 1e6
        ms8, ips8 = measure_throughput(model, X, 8)
        ms32, ips32 = measure_throughput(model, X, 32)
        peak_all = torch.cuda.max_memory_allocated() / 1e6
        row = {"model": name, "checkpoint": os.path.relpath(path,
               p3_paths.PROJECT_ROOT), **{f"stage_{k}": round(v, 4)
               for k, v in stages.items()},
               "bs1_tmax_ms": round(tmax, 4),
               "peak_mem_bs1_MB": round(peak_bs1, 1),
               "bs8_ms": round(ms8, 3), "bs8_img_per_s": round(ips8, 1),
               "bs32_ms": round(ms32, 3), "bs32_img_per_s": round(ips32, 1),
               "peak_mem_all_MB": round(peak_all, 1)}
        rows.append(row)
        print(f"\n=== {name} ===", flush=True)
        for k, v in stages.items():
            frac = v / stages["total"] * 100 if stages["total"] else 0
            print(f"  {k:28s} {v:8.4f} ms  ({frac:5.1f}%)", flush=True)
        print(f"  bs8 {ms8:.2f}ms ({ips8:.0f} img/s) | bs32 {ms32:.2f}ms "
              f"({ips32:.0f} img/s) | peak {peak_all:.0f} MB", flush=True)
        del model
        torch.cuda.empty_cache()

    # fraction table
    for r in rows:
        tot = r["stage_total"]
        r["frac_pct"] = {k.replace("stage_", ""):
                         round(r[k] / tot * 100, 1)
                         for k in r if k.startswith("stage_")
                         and k != "stage_total"}

    out_json = os.path.join(p3_paths.P3_RESULTS, "latency_breakdown.json")
    with open(out_json, "w") as f:
        json.dump({"config": {"device": str(DEVICE), "torch": torch.__version__,
                             "warmup": WARMUP, "iters": N_ITERS,
                             "timing": "CUDA events per stage inside one "
                             "forward; 'other' = total - sum(hooked)"},
                   "rows": rows}, f, indent=2)
    out_csv = os.path.join(p3_paths.P3_RESULTS, "latency_breakdown.csv")
    with open(out_csv, "w", newline="") as f:
        stage_keys = []
        for r in rows:
            for k in r:
                if k.startswith("stage_") and k not in stage_keys:
                    stage_keys.append(k)
        keys = (["model", "checkpoint"] + stage_keys +
                ["bs1_tmax_ms", "peak_mem_bs1_MB", "bs8_ms",
                 "bs8_img_per_s", "bs32_ms", "bs32_img_per_s",
                 "peak_mem_all_MB"])
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\nsaved {out_json} and {out_csv}", flush=True)


if __name__ == "__main__":
    main()