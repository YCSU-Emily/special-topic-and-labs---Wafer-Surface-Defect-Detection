#!/usr/bin/env python
"""
p1_aggregate.py — Phase 4 P1 aggregation: merge 3 bench sessions +
consistency + input-sizes results into the final validation artifacts.

Inputs (phase4/results/):
  p1_session{1,2,3}_latency.json, p1_consistency.json,
  p1_input_sizes.json
Outputs:
  p1_inference_validation.json  (full merged record + verdicts)
  p1_inference_validation.csv   (flat mode x bs table)

Verdicts:
  - ~2x speedup target (best compiled mode bs1 vs eager, mean of
    session medians; PASS if >= 1.8x i.e. 2x within -10%)
  - cross-session stability (CV of median latency < 5%)
  - consistency/lossless gate (accuracy + macro-F1 identical to eager,
    flips == 0, per mode — logit error metrics reported, never claimed
    "bitwise identical")
"""
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
MODES = ["eager", "default", "reduce-overhead",
         "max-autotune-no-cudagraphs", "max-autotune"]
BS_LIST = [1, 8, 16, 32]


def load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def main():
    sessions = [load(f"p1_session{i}_latency.json") for i in (1, 2, 3)]
    sessions = [s for s in sessions if s is not None]
    cons = load("p1_consistency.json")
    sizes = load("p1_input_sizes.json")
    if not sessions:
        raise SystemExit("no session files found — run p1_bench first")

    out = {"n_sessions": len(sessions), "modes": {}, "verdicts": {},
           "errors_all_sessions": []}
    csv_rows = []

    # ---- per (mode, bs) cross-session aggregation ----
    for mode in MODES:
        for bs in BS_LIST:
            meds, means, p95s, thrs, comps, mems = [], [], [], [], [], []
            wa_ms, wb_ms = [], []
            for s in sessions:
                row = next((r for r in s["rows"]
                            if r["mode"] == mode and r["bs"] == bs), None)
                if row is None:
                    continue
                meds.append(row["median_ms"])
                means.append(row["mean_ms"])
                p95s.append(row["p95_ms"])
                thrs.append(row["throughput_mean_img_s"])
                comps.append(row["compile_s"])
                mems.append(row["peak_alloc_mib"])
                wa_ms.append(row["warmup_a_mean_ms"])
                wb_ms.append(row["warmup_b_mean_ms"])
            if not meds:
                continue
            key = f"{mode}_bs{bs}"
            med_mean, med_std = float(np.mean(meds)), float(np.std(meds))
            cv = med_std / med_mean * 100 if med_mean else 0.0
            entry = {
                "median_ms_mean": round(med_mean, 4),
                "median_ms_std": round(med_std, 4),
                "median_ms_per_session": meds,
                "cv_pct": round(cv, 2),
                "mean_ms_mean": round(float(np.mean(means)), 4),
                "mean_ms_per_session": [round(m, 4) for m in means],
                "p95_ms_mean": round(float(np.mean(p95s)), 4),
                "p95_ms_per_session": [round(p, 4) for p in p95s],
                "throughput_img_s_mean": round(float(np.mean(thrs)), 1),
                "throughput_per_session": [round(t, 1) for t in thrs],
                "compile_s_per_session": comps,
                # item 5: cold (session 1, first process for this shape)
                # vs warm (sessions 2-3, inductor/autotune cache hits)
                "compile_cold_s": comps[0] if comps else None,
                "compile_warm_s_median_s23": (
                    round(float(np.median(comps[1:])), 2)
                    if len(comps) > 1 else None),
                # item 1: compile / warm-up / steady-state kept separate
                "warmup_a_mean_ms_per_session": [round(w, 4) for w in wa_ms],
                "warmup_b_mean_ms_per_session": [round(w, 4) for w in wb_ms],
                "peak_alloc_mib": round(float(np.mean(mems)), 1),
                "stable_cv_lt5pct": bool(cv < 5.0),
            }
            out["modes"].setdefault(mode, {})[f"bs{bs}"] = entry
            csv_rows.append({"mode": mode, "bs": bs, **{
                k: entry[k] for k in ("median_ms_mean", "median_ms_std",
                                      "mean_ms_mean", "p95_ms_mean",
                                      "throughput_img_s_mean",
                                      "peak_alloc_mib", "cv_pct",
                                      "stable_cv_lt5pct",
                                      "compile_cold_s",
                                      "compile_warm_s_median_s23")}})
        for s in sessions:
            out["errors_all_sessions"].extend(
                [{"session": s["session"], **e} for e in s.get("errors", [])])

    # ---- verdicts ----
    eager1 = out["modes"].get("eager", {}).get("bs1", {}).get("median_ms_mean")
    best = None
    for mode in MODES[1:]:
        m1 = out["modes"].get(mode, {}).get("bs1", {}).get("median_ms_mean")
        if m1 and (best is None or m1 < best[1]):
            best = (mode, m1)
    speedup = round(eager1 / best[1], 3) if (eager1 and best) else None
    out["verdicts"]["speedup_2x_target"] = {
        "eager_bs1_median_ms": eager1,
        "best_mode": best[0] if best else None,
        "best_bs1_median_ms": best[1] if best else None,
        "speedup": speedup,
        "pass_ge_1.8x": bool(speedup and speedup >= 1.8),
    }
    # ---- item 2: best compiled mode PER batch size (do NOT assume
    #      reduce-overhead wins everywhere; measured, not assumed) ----
    best_per_bs = {}
    for bs in BS_LIST:
        cands = [(mode, out["modes"][mode][f"bs{bs}"]["median_ms_mean"])
                 for mode in MODES[1:]
                 if f"bs{bs}" in out["modes"].get(mode, {})]
        if not cands:
            continue
        cands.sort(key=lambda t: t[1])
        eager_e = out["modes"].get("eager", {}).get(f"bs{bs}")
        best_per_bs[f"bs{bs}"] = {
            "best_mode": cands[0][0],
            "best_median_ms": cands[0][1],
            "runner_up_mode": cands[1][0] if len(cands) > 1 else None,
            "speedup_vs_eager": (
                round(eager_e["median_ms_mean"] / cands[0][1], 3)
                if eager_e else None),
            "all_mode_median_ms": {m: out["modes"][m][f"bs{bs}"]
                                  ["median_ms_mean"]
                                  for m in MODES
                                  if f"bs{bs}" in out["modes"].get(m, {})},
        }
    out["verdicts"]["best_mode_per_bs"] = best_per_bs
    # ---- item 5: compile-time cold vs warm documentation ----
    cold_ref = None
    if cons and "max-autotune-no-cudagraphs" in cons.get("modes", {}):
        cold_ref = {
            "mode": "max-autotune-no-cudagraphs", "bs": 1,
            "cold_compile_s_first_ever":
                cons["modes"]["max-autotune-no-cudagraphs"]["compile_s"],
            "source": "p1_consistency.json — first process to compile "
                     "this shape in a fresh process (true cold number)",
        }
    out["verdicts"]["compile_time_cold_vs_warm"] = {
        "note": "session 1 = cold compile for bs>1 shapes (first process); "
                "sessions 2-3 = warm inductor/autotune cache. bs1 shapes "
                "were pre-warmed by p1_consistency.py (separate process) "
                "before session 1, so session-1 bs1 compile_s is already "
                "warm — see cold_bs1_reference for the true cold number.",
        "cold_bs1_reference": cold_ref,
    }
    unst = [f"{m}_bs{b}" for m, d in out["modes"].items()
            for b, e in d.items() if not e["stable_cv_lt5pct"]]
    out["verdicts"]["stability"] = {
        "criterion": "cross-session CV of median < 5%",
        "all_stable": not unst, "unstable_cells": unst}
    if cons:
        lossless = {}
        for mode, e in cons["modes"].items():
            lossless[mode] = {
                "accuracy_lossless": e["accuracy_lossless"],
                "macro_f1_lossless": e["macro_f1_lossless"],
                "flips": e["n_flips"],
                "argmax_agreement": e["argmax_agreement"],
                "logits_max_abs_err": e["logits_max_abs_err"],
                "logits_mae": e["logits_mae"],
                "mean_rel_err": e["mean_rel_err_elementwise"],
                "p99_rel_err": e["p99_rel_err_elementwise"],
                "normalized_rel_err": e["normalized_rel_err"],
                "compiled_accuracy": e["compiled"]["accuracy"],
                "compiled_macro_f1": e["compiled"]["macro_f1"],
            }
        out["verdicts"]["consistency"] = {
            "eager_reference": cons["eager"],
            "per_mode": lossless,
            "all_modes_decision_lossless": all(
                v["accuracy_lossless"] and v["macro_f1_lossless"]
                and v["flips"] == 0 for v in lossless.values()),
            "note": "logits NOT bitwise identical (float reduction-order "
                    "differences, max|d|~6.3e-3); decisions identical "
                    "(0 flips, acc/F1 unchanged) — claimed accordingly",
        }
    if sizes:
        out["input_sizes"] = sizes
    if sessions:
        out["utilization"] = {k: {kk: vv for kk, vv in
                                  s.get("utilization", {}).get(k, {}).items()
                                  if kk != "raw_samples"}
                              for s in sessions for k in
                              ("eager_bs32", "reduce_overhead_bs32")}
        out["env_per_session"] = [
            {k: v for k, v in s["env"].items()
             if k in ("torch", "cuda", "gpu", "driver",
                      "clocks_sm_at_start", "clocks_sm_at_end",
                      "temp_at_start", "temp_at_end")} for s in sessions]

    with open(os.path.join(RES, "p1_inference_validation.json"), "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    with open(os.path.join(RES, "p1_inference_validation.csv"), "w",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    v = out["verdicts"]
    print(f"sessions={out['n_sessions']} "
          f"speedup={v.get('speedup_2x_target', {}).get('speedup')} "
          f"pass2x={v.get('speedup_2x_target', {}).get('pass_ge_1.8x')} "
          f"stable={v.get('stability', {}).get('all_stable')} "
          f"lossless={v.get('consistency', {}).get('all_modes_decision_lossless')}")
    print("saved p1_inference_validation.{json,csv}")


if __name__ == "__main__":
    main()