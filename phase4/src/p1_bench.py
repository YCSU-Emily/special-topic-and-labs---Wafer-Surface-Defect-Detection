#!/usr/bin/env python
"""
p1_bench.py --session N — Phase 4 P1: latency / throughput / memory
matrix for ms_nose_rot_caug.

Design:
  - modes: eager + 4 torch.compile modes (default, reduce-overhead,
    max-autotune-no-cudagraphs, max-autotune)
  - batch sizes: 1, 8, 16, 32
  - warm-up vs steady-state recorded SEPARATELY:
      zone A = iterations 1-10, zone B = 11-50 (warm-up curve),
      zone C = steady state (bs1: 300 iters; bs8/16: 200; bs32: 150)
  - per-iteration CUDA-event timing, ONE synchronize at zone end
    (no per-iter sync overhead; methodology comparable to Phase 3 C2)
  - first call per (mode, shape) timed separately -> compile_s
  - peak GPU memory (torch.cuda stats) per steady-state zone
  - GPU utilization sampling (nvidia-smi thread) during dedicated
    10s sustained phases (eager bs32, reduce-overhead bs32)
  - GPU clocks/temperature recorded at session start/end (throttle check)
  - per-(mode,bs) try/except: errors recorded, matrix continues

Run as THREE independent processes (--session 1/2/3) for stability.
Inductor cache may make later sessions' compile_s shorter (expected;
latency numbers are cache-independent).

Read-only: phase3 model + data. Writes phase4/results only.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "phase3", "src"))
import p3_paths          # noqa: E402
import common            # noqa: E402
import research_eval as RE  # noqa: E402

DEVICE = common.get_device()
MODES = ["eager", "default", "reduce-overhead",
         "max-autotune-no-cudagraphs", "max-autotune"]
BS_LIST = [1, 8, 16, 32]
STEADY_ITERS = {1: 300, 8: 200, 16: 200, 32: 150}
CKPT = os.path.join(p3_paths.P3_MODELS, "ms_nose_rot_caug_best.pth")


def log(msg):
    print(f"[p1s{SESSION}]", msg, flush=True)


def smi(query):
    try:
        return subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={query}",
             "--format=csv,noheader,nounits"]).decode().strip()
    except Exception as e:      # noqa: BLE001
        return f"ERR {e}"


def gpu_sampler(samples, stop, interval=0.5):
    while not stop.is_set():
        samples.append(smi("utilization.gpu,memory.used,clocks.sm,"
                           "temperature.gpu"))
        time.sleep(interval)


def sustained_phase(fn, x, seconds=10.0):
    """Run fn in a tight loop for `seconds`, sampling nvidia-smi."""
    samples, stop = [], threading.Event()
    th = threading.Thread(target=gpu_sampler, args=(samples, stop))
    th.start()
    t_end, n = time.time() + seconds, 0
    with torch.no_grad():
        while time.time() < t_end:
            fn(x)
            n += 1
    torch.cuda.synchronize()
    stop.set()
    th.join()
    utils, mems = [], []
    for s in samples:
        if s.startswith("ERR"):
            continue
        u, m, c, t = [float(v) for v in s.split(",")]
        utils.append(u)
        mems.append(m)
    return {"iters": n, "n_samples": len(samples),
            "mean_util_pct": round(float(np.mean(utils)), 1) if utils else None,
            "mean_mem_used_mib": round(float(np.mean(mems)), 1) if mems else None,
            "raw_samples": samples}


def timed_zone(fn, x, n):
    """n forward passes, per-iteration CUDA events, one sync at end."""
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(n)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(n)]
    with torch.no_grad():
        for i in range(n):
            starts[i].record()
            fn(x)
            ends[i].record()
    torch.cuda.synchronize()
    return [s.elapsed_time(e) for s, e in zip(starts, ends)]


def stats(times_ms, bs):
    t = np.asarray(times_ms)
    thr = bs / np.maximum(t, 1e-9) * 1000.0     # img/s per iteration
    return {"mean_ms": round(float(t.mean()), 4),
            "median_ms": round(float(np.median(t)), 4),
            "p95_ms": round(float(np.percentile(t, 95)), 4),
            "std_ms": round(float(t.std()), 4),
            "min_ms": round(float(t.min()), 4),
            "throughput_mean_img_s": round(float(thr.mean()), 1),
            "throughput_median_img_s": round(float(bs / np.median(t) * 1000), 1)}


def main():
    global SESSION
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", type=int, required=True)
    args = ap.parse_args()
    SESSION = args.session

    out = {"session": SESSION, "rows": [], "errors": [],
           "utilization": {}, "env": {}}
    out["env"] = {
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "driver": smi("driver_version"),
        "clocks_sm_at_start": smi("clocks.sm"),
        "temp_at_start": smi("temperature.gpu"),
        "mem_used_at_start_mib": smi("memory.used"),
        "python": sys.version.split()[0],
    }
    log(f"env: {out['env']['gpu']} torch {out['env']['torch']} "
        f"cuda {out['env']['cuda']}")

    ck = torch.load(CKPT, map_location=DEVICE, weights_only=False)
    model = common.build_model_from_ckpt(ck, DEVICE)
    model.eval()
    X, _ = RE.load_split_tensors(common.DEFAULT_DATA_ROOT, "test", DEVICE)
    n_test = X.shape[0]

    for mode in MODES:
        fn = model
        compiled = None
        if mode != "eager":
            compiled = torch.compile(model, mode=mode)
            fn = compiled
        for bs in BS_LIST:
            key = f"{mode}_bs{bs}"
            try:
                idx = torch.arange(bs) % n_test
                x = X[idx].contiguous()
                # first call (includes compile / shape specialization)
                t0 = time.perf_counter()
                with torch.no_grad():
                    fn(x)
                torch.cuda.synchronize()
                compile_s = round(time.perf_counter() - t0, 2)
                # warm-up zones A (1-10) and B (11-50)
                za = timed_zone(fn, x, 10)
                zb = timed_zone(fn, x, 40)
                # steady state zone C
                torch.cuda.reset_peak_memory_stats()
                zc = timed_zone(fn, x, STEADY_ITERS[bs])
                row = {"mode": mode, "bs": bs, "compile_s": compile_s,
                       "warmup_a_mean_ms": round(float(np.mean(za)), 4),
                       "warmup_b_mean_ms": round(float(np.mean(zb)), 4),
                       "warmup_last5_mean_ms": round(float(np.mean(za[-5:])), 4),
                       "peak_alloc_mib": round(
                           torch.cuda.max_memory_allocated() / 2**20, 1),
                       "peak_reserved_mib": round(
                           torch.cuda.max_memory_reserved() / 2**20, 1)}
                row.update(stats(zc, bs))
                out["rows"].append(row)
                log(f"{key}: steady median={row['median_ms']}ms "
                    f"p95={row['p95_ms']}ms thr={row['throughput_mean_img_s']}img/s "
                    f"compile={compile_s}s peak={row['peak_alloc_mib']}MiB")
            except Exception as e:      # noqa: BLE001
                import traceback
                out["errors"].append({"key": key, "error": repr(e),
                                      "traceback": traceback.format_exc()})
                log(f"{key}: ERROR {e!r}")
        if mode != "eager":
            torch._dynamo.reset()
            torch.cuda.empty_cache()
        out["env"][f"clocks_sm_after_{mode}"] = smi("clocks.sm")

    # ---- dedicated utilization phases (sustained 10s each) ----
    log("utilization phase: eager bs32 ...")
    x32 = X[torch.arange(32) % n_test].contiguous()
    out["utilization"]["eager_bs32"] = sustained_phase(model, x32, 10.0)
    log(f"  mean util={out['utilization']['eager_bs32']['mean_util_pct']}%")
    log("utilization phase: reduce-overhead bs32 ...")
    comp_ro = torch.compile(model, mode="reduce-overhead")
    _ = comp_ro(x32)
    torch.cuda.synchronize()
    out["utilization"]["reduce_overhead_bs32"] = sustained_phase(
        comp_ro, x32, 10.0)
    log(f"  mean util={out['utilization']['reduce_overhead_bs32']['mean_util_pct']}%")
    torch._dynamo.reset()

    out["env"]["clocks_sm_at_end"] = smi("clocks.sm")
    out["env"]["temp_at_end"] = smi("temperature.gpu")
    out_path = os.path.join(HERE, "..", "results",
                            f"p1_session{SESSION}_latency.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    log(f"saved {os.path.abspath(out_path)} "
        f"({len(out['rows'])} rows, {len(out['errors'])} errors)")


if __name__ == "__main__":
    SESSION = 0
    main()