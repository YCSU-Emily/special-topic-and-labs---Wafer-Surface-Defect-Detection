#!/usr/bin/env python
"""p3_benchmark.py — Stage 8c: latency / throughput / memory benchmark.

P1 protocol replica (phase4/src/p1_bench.py, READ-ONLY reference):
  - batch sizes 1/8/16/32; steady iters {1:300, 8:200, 16:200, 32:150}
  - warm-up zones A (1-10) / B (11-50) recorded separately from zone C
  - GPU: per-iteration CUDA events, ONE synchronize at zone end
  - first call per (variant, shape) timed separately -> compile_s
    (compile cold start is NEVER counted as per-inference latency)
  - peak GPU memory per steady zone (reset_peak_memory_stats)
  - clocks/temp recorded at session start/end (throttle check)
  - CPU: wall-clock per-iteration timing (synchronous by nature),
    one subprocess PER variant so ru_maxrss peak RSS is isolated;
    a __baseline subprocess (torch import only) gives the runtime RSS
    baseline for delta accounting.
  - Session CV: gpu_eager and cpu run as 2 independent sessions.

P3-specific conditions (recorded, apples-to-apples WITHIN P3):
  - MHA fastpath DISABLED globally (E2a requirement; P1 ran with it ON,
    so P1 FP32 numbers are cited as external reference, not the P3
    baseline row — the P3 FP32 eager row is re-measured here).
  - Benchmark inputs: seeded randn tensors (timing is content-
    independent; zero additional dataset/test access).
  - GPU INT8: NOT SUPPORTED in this environment (E2c evidence:
    results/compression/p3_quant_probe.json) -> no GPU-INT8 rows.

Targets:
  --target gpu_eager --session N    eager matrix, 7 GPU variants
  --target gpu_compile --session N  torch.compile default/reduce-overhead
                                    for the 3 GPU deployment candidates
  --target cpu --session N          orchestrates 7 CPU variants (subprocess)
  --cpu-variant NAME --session N   internal single-CPU-variant run
  --target aggregate                merge -> results/benchmark/
                                    p3_benchmark_results.json
"""
import argparse
import json
import os
import resource
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_lib as L                                    # noqa: E402

SCRIPT = "phase4/p3/scripts/p3_benchmark.py"
BENCH = L.DIRS["res_bench"]
L.ensure_dirs()
L.disable_mha_fastpath()

BS_LIST = [1, 8, 16, 32]
STEADY_ITERS = {1: 300, 8: 200, 16: 200, 32: 150}
WARM_A, WARM_B = 10, 40
COMPILE_MODES = ["default", "reduce-overhead"]
COMPILE_CANDIDATES = ["fp32_baseline", "e3_pruned_conv_10pct_ft",
                     "e4a_pruned_fp16"]
DIMS = {"c1": 29, "c2": 58, "c3": 86}          # conv_10pct (E3 selection)
CK = os.path.join(L.ROOT, "phase4", "p3", "checkpoints")


def smi(query):
    try:
        return subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={query}",
             "--format=csv,noheader,nounits"]).decode().strip()
    except Exception as e:                        # noqa: BLE001
        return f"ERR {e}"


# ------------------------------------------------------- variant builders ---
# Mirrors of the FROZEN recipes in p3_classification_eval.py (that module
# is not import-safe here: it opens its log in write mode at import).
def rb_fp32(device):
    m, _ = L.build_original(L.CKPT_ORIG["cls_model"], device)
    return m


def rb_cast(dtype_key, device):
    dt = {"fp16": torch.float16, "bf16": torch.bfloat16}[dtype_key]
    m, _ = L.build_original(L.CKPT_ORIG["cls_model"], device)
    sd = torch.load(os.path.join(CK, dtype_key,
                                 f"ms_nose_rot_caug_{dtype_key}.pth"),
                    map_location=device, weights_only=False)["state_dict"]
    m.load_state_dict({k: v.to(device) for k, v in sd.items()})
    return m.to(dt)


def rb_dynamic(ckpt_rel, device):
    base = rb_fp32(device)
    dq = L.make_dynamic_int8(base)        # deepcopy + cpu + quantize
    sd = torch.load(os.path.join(L.ROOT, ckpt_rel), map_location="cpu",
                   weights_only=False)["state_dict"]
    dq.load_state_dict(sd)
    return dq

def rb_pruned_dynamic(ckpt_rel, device="cpu"):
    """E4b analogue: pruned architecture + dynamic INT8 (CPU).
    rb_dynamic builds the FULL original architecture, which cannot load a
    pruned state_dict — the pruned dims must be rebuilt first."""
    base = rb_pruned("phase4/p3/checkpoints/pruning/"
                      "ms_pruned_conv_10pct_ft.pth", "cpu")
    dq = L.make_dynamic_int8(base)
    sd = torch.load(os.path.join(L.ROOT, ckpt_rel), map_location="cpu",
                   weights_only=False)["state_dict"]
    dq.load_state_dict(sd)
    return dq


def rb_fx(ckpt_rel, mode):
    base = rb_fp32("cpu")
    calib = L.calib_loader_from_manifest(L.CLASSES, bs=64, num_workers=0)
    fx = L.make_static_int8_fx(base, calib, mode=mode)
    sd = torch.load(os.path.join(L.ROOT, ckpt_rel), map_location="cpu",
                   weights_only=False)["state_dict"]
    fx.load_state_dict(sd)
    return fx


def rb_pruned(ckpt_rel, device, dtype=None):
    import p3_e3_pruning as E3
    pm = E3.PrunedHybridMS(
        num_classes=9, d_model=128, nhead=4, num_encoder_layers=3,
        dim_feedforward=256, grid=14, dropout=0.1, use_se=False,
        c1=DIMS["c1"], c2=DIMS["c2"], c3=DIMS["c3"])
    sd = torch.load(os.path.join(L.ROOT, ckpt_rel), map_location="cpu",
                   weights_only=False)["state_dict"]
    pm.load_state_dict(sd, strict=True)
    pm.eval()
    if dtype is not None:
        pm = pm.to(dtype)
    return pm.to(device)


def rb_pruned_fx(fx_ckpt_rel):
    import p3_e3_pruning as E3
    pm = E3.PrunedHybridMS(
        num_classes=9, d_model=128, nhead=4, num_encoder_layers=3,
        dim_feedforward=256, grid=14, dropout=0.1, use_se=False,
        c1=DIMS["c1"], c2=DIMS["c2"], c3=DIMS["c3"])
    sd_ft = torch.load(os.path.join(
        CK, "pruning", "ms_pruned_conv_10pct_ft.pth"),
        map_location="cpu", weights_only=False)["state_dict"]
    pm.load_state_dict(sd_ft, strict=True)
    pm.eval()
    calib = L.calib_loader_from_manifest(L.CLASSES, bs=64, num_workers=0)
    fx = L.make_static_int8_fx(pm, calib, mode="full")
    sd_fx = torch.load(os.path.join(L.ROOT, fx_ckpt_rel),
                       map_location="cpu", weights_only=False)["state_dict"]
    fx.load_state_dict(sd_fx)
    return fx


# name -> (builder, x_dtype or None for autocast, autocast_dtype or None)
GPU_EAGER = {
    "fp32_baseline": (lambda: rb_fp32(L.GPU), torch.float32, None),
    "e1a_fp16_cast": (lambda: rb_cast("fp16", L.GPU), torch.float16, None),
    "e1b_bf16_cast": (lambda: rb_cast("bf16", L.GPU), torch.bfloat16, None),
    "e1a_fp16_autocast": (lambda: rb_fp32(L.GPU), torch.float32,
                           torch.float16),
    "e1b_bf16_autocast": (lambda: rb_fp32(L.GPU), torch.float32,
                           torch.bfloat16),
    "e3_pruned_conv_10pct_ft":
        (lambda: rb_pruned(os.path.join(
            CK, "pruning", "ms_pruned_conv_10pct_ft.pth"), L.GPU),
         torch.float32, None),
    "e4a_pruned_fp16":
        (lambda: rb_pruned(os.path.join(
            CK, "combined", "ms_pruned_conv_10pct_fp16.pth"), L.GPU,
            torch.float16), torch.float16, None),
}

CPU_VARIANTS = {
    "cpu_fp32": lambda: rb_fp32("cpu"),
    "cpu_dyn_int8": lambda: rb_dynamic(
        "phase4/p3/checkpoints/int8/ms_nose_rot_caug_dynint8.pth", "cpu"),
    "cpu_fx_full": lambda: rb_fx(
        "phase4/p3/checkpoints/int8/"
        "ms_nose_rot_caug_e2b_static_int8_fx_full.pth", "full"),
    "cpu_fx_conv_only": lambda: rb_fx(
        "phase4/p3/checkpoints/int8/"
        "ms_nose_rot_caug_e2b_static_int8_fx_conv_only.pth", "conv_only"),
    "cpu_pruned_fp32": lambda: rb_pruned(os.path.join(
        CK, "pruning", "ms_pruned_conv_10pct_ft.pth"), "cpu"),
    "cpu_pruned_dynint8": lambda: rb_pruned_dynamic(
        "phase4/p3/checkpoints/combined/ms_pruned_conv_10pct_dynint8.pth"),
    "cpu_pruned_fxstatic": lambda: rb_pruned_fx(os.path.join(
        CK, "combined", "ms_pruned_conv_10pct_fxstatic.pth")),
}


# ---------------------------------------------------------------- timing ----
def stats(times_ms, bs):
    t = np.asarray(times_ms)
    thr = bs / np.maximum(t, 1e-9) * 1000.0
    return {"mean_ms": round(float(t.mean()), 4),
            "median_ms": round(float(np.median(t)), 4),
            "p95_ms": round(float(np.percentile(t, 95)), 4),
            "std_ms": round(float(t.std()), 4),
            "min_ms": round(float(t.min()), 4),
            "throughput_mean_img_s": round(float(thr.mean()), 1),
            "throughput_median_img_s":
                round(float(bs / np.median(t) * 1000), 1)}


def make_fn(model, autocast_dtype):
    if autocast_dtype is None:
        return model
    def fn(x):
        with torch.autocast("cuda", dtype=autocast_dtype):
            return model(x)
    return fn


def gpu_matrix(variants, session, compile_modes=None):
    """P1-protocol GPU matrix. compile_modes=None -> eager only."""
    out = {"target": "gpu_eager" if compile_modes is None else "gpu_compile",
           "session": session, "rows": [], "errors": [], "env": {}}
    out["env"] = {
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0), "driver": smi("driver_version"),
        "clocks_sm_at_start": smi("clocks.sm"),
        "temp_at_start": smi("temperature.gpu"),
        "mha_fastpath_enabled": bool(
            torch.backends.mha.get_fastpath_enabled()),
        "input": "seeded randn (content-independent timing)",
        "note": "MHA fastpath disabled globally in P3 (E2a requirement); "
                "P1 numbers cited separately as external reference",
    }
    torch.manual_seed(42)
    names = (list(variants) if compile_modes is None
             else [n for n in COMPILE_CANDIDATES if n in variants])
    modes = [None] if compile_modes is None else compile_modes
    for name in names:
        builder, xdt, acdt = GPU_EAGER[name]
        for mode in modes:
            model = builder()
            fn = make_fn(model, acdt)
            if mode is not None:
                fn = torch.compile(fn, mode=mode)
            for bs in BS_LIST:
                key = f"{name}{'_' + mode if mode else ''}_bs{bs}"
                try:
                    x = torch.randn(bs, 3, 224, 224,
                                     device=L.GPU, dtype=xdt).contiguous()
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        fn(x)
                    torch.cuda.synchronize()
                    compile_s = round(time.perf_counter() - t0, 2)
                    with torch.no_grad():
                        za = L.cuda_time_zone(lambda: fn(x), WARM_A)
                        zb = L.cuda_time_zone(lambda: fn(x), WARM_B)
                        torch.cuda.reset_peak_memory_stats()
                        zc = L.cuda_time_zone(lambda: fn(x), STEADY_ITERS[bs])
                    row = {"variant": name, "mode": mode or "eager", "bs": bs,
                           "compile_s": compile_s,
                           "warmup_a_mean_ms": round(float(za.mean()), 4),
                           "warmup_b_mean_ms": round(float(zb.mean()), 4),
                           "peak_alloc_mib": round(
                               torch.cuda.max_memory_allocated() / 2**20, 1),
                           "peak_reserved_mib": round(
                               torch.cuda.max_memory_reserved() / 2**20, 1)}
                    row.update(stats(zc, bs))
                    out["rows"].append(row)
                    L.log(f"{key}: median={row['median_ms']}ms "
                          f"p95={row['p95_ms']}ms "
                          f"thr={row['throughput_mean_img_s']}img/s "
                          f"compile={compile_s}s "
                          f"peak={row['peak_alloc_mib']}MiB")
                except Exception as e:            # noqa: BLE001
                    import traceback
                    out["errors"].append({"key": key, "error": repr(e),
                                          "traceback": traceback.format_exc()
                                          [-800:]})
                    L.log(f"{key}: ERROR {e!r}")
            if mode is not None:
                torch._dynamo.reset()
                torch.cuda.empty_cache()
            del model
            fn = None
        out["env"][f"clocks_sm_after_{name}"] = smi("clocks.sm")
    out["env"]["clocks_sm_at_end"] = smi("clocks.sm")
    out["env"]["temp_at_end"] = smi("temperature.gpu")
    tag = "compile" if compile_modes else "eager"
    path = os.path.join(BENCH, f"p3_bench_gpu_{tag}_session{session}.json")
    L.json_dump(out, path)
    L.log(f"saved {path} ({len(out['rows'])} rows, {len(out['errors'])} err)")
    return out


def cpu_variant_run(name, session):
    """One CPU variant in THIS process; peak RSS isolated per subprocess."""
    out = {"target": "cpu", "session": session, "variant": name,
           "rows": [], "env": {}}
    if name == "__baseline":
        out["env"] = {"torch": torch.__version__,
                      "threads": torch.get_num_threads()}
        out["peak_rss_mib"] = round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
        L.log(f"cpu baseline RSS={out['peak_rss_mib']}MiB "
              f"(threads={out['env']['threads']})")
        path = os.path.join(BENCH, f"p3_bench_cpu_session{session}"
                                   "_baseline.json")
        L.json_dump(out, path)
        return out
    torch.manual_seed(42)
    model = CPU_VARIANTS[name]()
    model.eval()
    out["env"] = {"torch": torch.__version__,
                  "threads": torch.get_num_threads(),
                  "cpu_count": os.cpu_count()}
    acct = L.variant_accounting(model)
    out["accounting"] = {"quantized_modules": len(acct["quantized_modules"]),
                         "total_parameters": acct["total_parameters"]}
    for bs in BS_LIST:
        x = torch.randn(bs, 3, 224, 224)
        fn = make_fn(model, None)
        t0 = time.perf_counter()
        with torch.no_grad():
            fn(x)
        first_s = round(time.perf_counter() - t0, 3)
        with torch.no_grad():
            for _ in range(WARM_A + WARM_B):
                fn(x)
        times = []
        t_start = time.perf_counter()
        with torch.no_grad():
            for _ in range(STEADY_ITERS[bs]):
                t1 = time.perf_counter()
                fn(x)
                times.append((time.perf_counter() - t1) * 1000.0)
        zone_s = round(time.perf_counter() - t_start, 1)
        row = {"variant": name, "bs": bs, "first_call_s": first_s,
               "zone_seconds": zone_s}
        row.update(stats(times, bs))
        out["rows"].append(row)
        L.log(f"cpu {name}/bs{bs}: median={row['median_ms']}ms "
              f"thr={row['throughput_mean_img_s']}img/s ({zone_s}s)")
    out["peak_rss_mib"] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    path = os.path.join(BENCH, f"p3_bench_cpu_session{session}_{name}.json")
    L.json_dump(out, path)
    L.log(f"saved {path} (peak_rss={out['peak_rss_mib']}MiB)")
    return out


def cpu_session(session):
    """Orchestrate: baseline subprocess + one subprocess per variant."""
    py = sys.executable
    here = os.path.abspath(__file__)
    names = ["__baseline"] + list(CPU_VARIANTS)
    for name in names:
        cmd = [py, here, "--target", "cpu_variant", "--cpu-variant", name,
               "--session", str(session)]
        L.log(f"launching cpu subprocess: {name}")
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        if r.returncode != 0:
            L.log(f"  {name}: FAILED rc={r.returncode}\n{r.stderr[-1200:]}")
        else:
            tail = [l for l in r.stdout.splitlines() if l.strip()][-3:]
            for l in tail:
                L.log(f"  {name}| {l}")
    # merge session
    merged = {"target": "cpu", "session": session, "variants": {}}
    for name in names:
        p = os.path.join(BENCH, f"p3_bench_cpu_session{session}"
                                f"_{'baseline' if name == '__baseline' else name}.json")
        if os.path.exists(p):
            merged["variants"][name] = json.load(open(p))
    out_path = os.path.join(BENCH, f"p3_bench_cpu_session{session}.json")
    L.json_dump(merged, out_path)
    L.log(f"CPU session {session} merged -> {out_path}")


# ------------------------------------------------------------- aggregate ----
def p1_reference():
    """Cite P1 FP32 eager steady medians (external reference; P1 ran with
    MHA fastpath ON — recorded, not merged into the P3 table)."""
    ref = {}
    try:
        for s in (1, 2, 3):
            p = os.path.join(L.ROOT, "phase4", "results",
                            f"p1_session{s}_latency.json")
            if not os.path.exists(p):
                continue
            d = json.load(open(p))
            for row in d.get("rows", []):
                if row.get("mode") != "eager":
                    continue
                ref.setdefault(row["bs"], []).append(row["median_ms"])
        return {bs: round(float(np.median(v)), 4) for bs, v in ref.items()}
    except Exception:                            # noqa: BLE001
        return ref


def aggregate():
    fm = L.require_frozen(SCRIPT)
    max_pct = fm["preregistered_thresholds"]["latency_degradation_max_pct"]
    results = {"stage": "p3_benchmark", "script": SCRIPT,
               "protocol": "P1 replica (zones A/B/C, CUDA events + one sync, "
                           "compile_s separate, seeded randn inputs, MHA "
                           "fastpath OFF); CPU: wall-clock + per-subprocess "
                           "peak RSS",
               "latency_degradation_max_pct": max_pct,
               "gpu_int8": "NOT SUPPORTED (E2c: results/compression/"
                           "p3_quant_probe.json)",
               "p1_reference_eager_median_ms": p1_reference(),
               "gpu_eager": {}, "gpu_compile": {}, "cpu": {}}

    def load_rows(pattern_dir, tag):
        rows = []
        for fn in sorted(os.listdir(pattern_dir)):
            if fn.startswith(f"p3_bench_gpu_{tag}_session") and fn.endswith(
                    ".json"):
                rows += json.load(open(os.path.join(pattern_dir, fn)))["rows"]
        return rows

    # ---- GPU eager: sessions -> CV + speedup + verdict ----
    rows = load_rows(BENCH, "eager")
    cells = {}
    for r in rows:
        cells.setdefault((r["variant"], r["bs"]), []).append(r)
    fp32_med = {(v, bs): np.median([r["median_ms"] for r in rc])
                for (v, bs), rc in cells.items() if v == "fp32_baseline"}
    for (v, bs), rc in sorted(cells.items()):
        meds = [r["median_ms"] for r in rc]
        cell = {"n_sessions": len(rc),
                "median_ms_mean": round(float(np.mean(meds)), 4),
                "session_cv": round(float(np.std(meds) / np.mean(meds)), 4)
                              if len(meds) > 1 else None,
                "mean_ms": round(float(np.mean([r["mean_ms"] for r in rc])), 4),
                "p95_ms": round(float(np.mean([r["p95_ms"] for r in rc])), 4),
                "throughput_img_s": round(float(np.mean(
                    [r["throughput_mean_img_s"] for r in rc])), 1),
                "peak_alloc_mib": round(float(np.mean(
                    [r["peak_alloc_mib"] for r in rc])), 1),
                "compile_s_first": round(float(rc[0]["compile_s"]), 2)}
        if v != "fp32_baseline" and ("fp32_baseline", bs) in fp32_med:
            ratio = cell["median_ms_mean"] / fp32_med[("fp32_baseline", bs)]
            cell["latency_ratio_vs_fp32"] = round(float(ratio), 4)
            cell["speedup_vs_fp32"] = round(1.0 / ratio, 4)
            cell["latency_verdict"] = ("PASS" if ratio <= 1 + max_pct / 100
                                       else "FAIL")
        else:
            cell["latency_verdict"] = "baseline"
        results["gpu_eager"].setdefault(v, {})[bs] = cell

    # ---- GPU compile ----
    crows = load_rows(BENCH, "compile")
    for r in crows:
        key = f"{r['variant']}_{r['mode']}"
        cell = {"bs": r["bs"], "compile_s": r["compile_s"],
                "median_ms": r["median_ms"],
                "p95_ms": r["p95_ms"],
                "throughput_img_s": r["throughput_mean_img_s"],
                "peak_alloc_mib": r["peak_alloc_mib"]}
        base = results["gpu_eager"].get(r["variant"], {}).get(r["bs"])
        if base and r["mode"] == "default":
            ratio = r["median_ms"] / base["median_ms_mean"]
            cell["vs_eager_ratio"] = round(float(ratio), 4)
        results["gpu_compile"].setdefault(key, {})[r["bs"]] = cell

    # ---- CPU: sessions -> CV; RSS delta vs baseline ----
    for s in (1, 2):
        p = os.path.join(BENCH, f"p3_bench_cpu_session{s}.json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        base_rss = d["variants"].get("__baseline", {}).get("peak_rss_mib")
        for vname, vd in d["variants"].items():
            if vname == "__baseline":
                continue
            results["cpu"].setdefault(vname, {"sessions": [], "bs": {}})
            results["cpu"][vname]["sessions"].append(
                {"session": s, "peak_rss_mib": vd["peak_rss_mib"],
                 "model_rss_mib": (round(vd["peak_rss_mib"] - base_rss, 1)
                                   if base_rss else None)})
            for r in vd["rows"]:
                results["cpu"][vname]["bs"].setdefault(r["bs"], []).append(r)
    cpu_fp32_med = {}
    for vname, vd in results["cpu"].items():
        for bs, rows in vd["bs"].items():
            cpu_fp32_med.setdefault(bs, {})
            if vname == "cpu_fp32":
                cpu_fp32_med[bs] = float(np.median(
                    [r["median_ms"] for r in rows]))
    for vname, vd in results["cpu"].items():
        for bs, rows in vd["bs"].items():
            meds = [r["median_ms"] for r in rows]
            cell = {"n_sessions": len(rows),
                    "median_ms_mean": round(float(np.mean(meds)), 4),
                    "session_cv": round(float(np.std(meds) / np.mean(meds)), 4)
                                  if len(meds) > 1 else None,
                    "p95_ms": round(float(np.mean(
                        [r["p95_ms"] for r in rows])), 4),
                    "throughput_img_s": round(float(np.mean(
                        [r["throughput_mean_img_s"] for r in rows])), 1)}
            if vname != "cpu_fp32" and cpu_fp32_med.get(bs):
                ratio = cell["median_ms_mean"] / cpu_fp32_med[bs]
                cell["latency_ratio_vs_cpu_fp32"] = round(float(ratio), 4)
                cell["speedup_vs_cpu_fp32"] = round(1.0 / ratio, 4)
                cell["latency_verdict"] = ("PASS" if ratio <= 1
                                           + max_pct / 100 else "FAIL")
            else:
                cell["latency_verdict"] = "baseline"
            vd["bs"][bs] = cell
        rss = [s["model_rss_mib"] for s in vd["sessions"]
               if s["model_rss_mib"] is not None]
        vd["model_rss_mib_mean"] = round(float(np.mean(rss)), 1) if rss \
            else None

    path = os.path.join(BENCH, "p3_benchmark_results.json")
    L.json_dump(results, path)
    L.log(f"benchmark aggregate -> {path}")
    return results


# ----------------------------------------------------------------- main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--session", type=int, default=1)
    ap.add_argument("--cpu-variant", default=None)
    args = ap.parse_args()
    if args.target == "gpu_eager":
        gpu_matrix(GPU_EAGER, args.session)
    elif args.target == "gpu_compile":
        gpu_matrix(GPU_EAGER, args.session, compile_modes=COMPILE_MODES)
    elif args.target == "cpu":
        cpu_session(args.session)
    elif args.target == "cpu_variant":
        cpu_variant_run(args.cpu_variant, args.session)
    elif args.target == "aggregate":
        aggregate()
    else:
        raise ValueError(args.target)


if __name__ == "__main__":
    main()