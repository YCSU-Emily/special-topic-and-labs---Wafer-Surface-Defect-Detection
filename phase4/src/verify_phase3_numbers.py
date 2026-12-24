#!/usr/bin/env python
"""
verify_phase3_numbers.py — Phase 4 Step 1 (audit): re-verify the six
Phase-3 headline numbers cited in the Phase-4 brief AGAINST the actual
stored result files / checkpoints. Nothing is re-trained; read-only.

Cited (user brief) vs source of truth:
  1. Validation Accuracy 0.9900 +- 0.0026
     -> phase3/results/multi_seed_valid_selection.json
        (A6 selection score = mean VALID acc over {clean, x0.7, x0.5},
         5 seeds — verify exact definition + values)
  2. Parameters 646,953
     -> load phase3/models/ms_nose_rot_caug_best.pth, count params
  3. Compiled latency 0.347 ms
     -> phase3/results/inference_opt_results.csv (compile_overhead, bs1)
  4. Mahalanobis mean AUROC 0.8798
     -> phase3/results/openset_loco_v3.json (mean_auroc.maha, 9 folds)
  5. Contrast x0.7 0.9875 +- 0.0015
     -> phase3/results/seed_stats_contrast_aug.csv (ms_nose_rot_caug,
        TEST x0.7_acc, 5 seeds — recompute mean/std)
  6. Rotation 135deg 0.9883 +- 0.0040
     -> phase3/results/rot135_seeds_ms_nose_rot_caug.json (summary)

Also checks: data split counts, checkpoint loadability + forward sanity,
checkpoint file sizes (baseline for P3 model-size comparisons).
"""
import csv
import json
import os
import statistics as st

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
P3 = os.path.join(ROOT, "phase3")
RES = os.path.join(P3, "results")
MODELS = os.path.join(P3, "models")

results = []


def check(name, cited, actual, tol=5e-4, note=""):
    ok = (actual is not None and abs(float(actual) - float(cited)) <= tol)
    results.append((name, cited, actual, "PASS" if ok else "FAIL", note))
    return ok


def jload(p):
    with open(p) as f:
        return json.load(f)


def main():
    # ---- 1. A6 valid selection score ----
    a6 = jload(os.path.join(RES, "multi_seed_valid_selection.json"))
    s = a6["summary"]["ms_nose_rot_caug"]
    check("1 val acc (A6 selection score)", 0.9900, s["score_mean"],
          note=f"std={s['score_std']}; definition per A6 protocol: "
               f"mean VALID acc over clean/x0.7/x0.5, 5 seeds; "
               f"clean_only valid={s.get('clean_mean')}")
    check("1b val std", 0.0026, s["score_std"])

    # ---- 2. parameters from checkpoint ----
    ck_path = os.path.join(MODELS, "ms_nose_rot_caug_best.pth")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    sd = (ck.get("state_dict") or ck.get("model_state_dict") or ck)
    n_params = sum(v.numel() for v in sd.values() if hasattr(v, "numel"))
    check("2 parameters", 646953, n_params, tol=0)
    ck_size_mb = os.path.getsize(ck_path) / 1e6

    # forward sanity + class order
    import sys
    sys.path.insert(0, os.path.join(ROOT, "src"))
    sys.path.insert(0, os.path.join(ROOT, "phase3", "src"))
    import common
    DEVICE = common.get_device()
    model = common.build_model_from_ckpt(ck, DEVICE)
    model.eval()
    with torch.no_grad():
        out = model(torch.rand(2, 3, 224, 224, device=DEVICE))
    fwd_ok = tuple(out.shape) == (2, 9)
    results.append(("2b forward sanity (2,3,224,224)->(2,9)", "-", "-",
                    "PASS" if fwd_ok else "FAIL", f"out.shape={tuple(out.shape)}"))
    del model
    torch.cuda.empty_cache()

    # ---- 3. compiled latency ----
    with open(os.path.join(RES, "inference_opt_results.csv")) as f:
        opt = [r for r in csv.DictReader(f)
               if r["model"] == "ms_nose_rot_caug"]
    co = [r for r in opt if r["variant"] == "compile_overhead"][0]
    check("3 compiled bs1 latency (ms)", 0.347, float(co["bs1_ms_median"]),
          tol=1e-3, note=f"exact={co['bs1_ms_median']}; eager="
                         f"{[r for r in opt if r['variant']=='eager'][0]['bs1_ms_median']}"
                         f"; speedup={co['speedup_vs_eager']}; "
                         f"test_acc={co['test_acc']}")

    # ---- 4. Mahalanobis mean AUROC ----
    loco = jload(os.path.join(RES, "openset_loco_v3.json"))
    check("4 maha mean AUROC", 0.8798, loco["mean_auroc"]["maha"],
          note=f"n_folds={loco['n_folds']}; energy="
               f"{loco['mean_auroc']['energy']}; fpr95="
               f"{loco['mean_fpr95']['maha']}")

    # ---- 5. contrast x0.7 5-seed (TEST) ----
    with open(os.path.join(RES, "seed_stats_contrast_aug.csv")) as f:
        sca = [r for r in csv.DictReader(f)
               if r["model"] == "ms_nose_rot_caug"]
    x07 = [float(r["x0.7_acc"]) for r in sca]
    check("5 test x0.7 mean", 0.9875, st.mean(x07),
          note=f"n={len(x07)}; recomputed std={st.stdev(x07):.4f} "
               f"(cited 0.0015); seeds={sorted(int(r['seed']) for r in sca)}")
    check("5b test x0.7 std", 0.0015, st.stdev(x07), tol=2e-4)

    # ---- 6. rot135 5-seed ----
    rot = jload(os.path.join(RES, "rot135_seeds_ms_nose_rot_caug.json"))
    rs = rot["summary"]
    check("6 rot135 mean", 0.9883, rs["mean"],
          note=f"std={rs['std']}; n={rs['n']}; ci95={rs.get('ci95')}")
    check("6b rot135 std", 0.0040, rs["std"], tol=1e-3)

    # ---- data splits ----
    data_root = common.DEFAULT_DATA_ROOT
    split_counts = {}
    for split in ("train", "valid", "test"):
        d = os.path.join(data_root, split)
        if os.path.isdir(d):
            split_counts[split] = sum(
                len([f for f in files if not f.startswith(".")])
                for _, _, files in os.walk(d))
    results.append(("7 data splits", "5607/702/702",
                    "/".join(str(split_counts.get(s, "?"))
                             for s in ("train", "valid", "test")),
                    "PASS" if split_counts.get("train") == 5607
                    and split_counts.get("valid") == 702
                    and split_counts.get("test") == 702 else "FAIL",
                    f"root={data_root}"))

    # ---- checkpoint inventory (P3 baseline sizes) ----
    cks = sorted(f for f in os.listdir(MODELS) if f.endswith(".pth"))
    total_mb = sum(os.path.getsize(os.path.join(MODELS, f)) for f in cks) / 1e6
    results.append(("8 checkpoints", "-", f"{len(cks)} files, {total_mb:.1f} MB",
                    "PASS", f"selected={ck_size_mb:.2f} MB"))

    # ---- print table ----
    print(f"{'#':<4}{'item':<38}{'cited':>10}{'actual':>12}  status  note")
    n_fail = 0
    for name, cited, actual, status, note in results:
        if status == "FAIL":
            n_fail += 1
        cs = f"{cited}" if not isinstance(cited, float) else f"{cited:.4f}"
        acs = f"{actual}" if not isinstance(actual, float) else f"{actual:.4f}"
        print(f"    {name:<38}{cs:>10}{acs:>12}  {status:<6} {note}")
    print(f"\n{len(results)} checks, {n_fail} FAIL")
    out = os.path.join(RES.replace("phase3" + os.sep + "results",
                                    "phase4" + os.sep + "results"),
                      "verify_phase3_numbers.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump([{"item": n, "cited": c, "actual": a, "status": s,
                    "note": note} for n, c, a, s, note in results],
                  f, indent=2, ensure_ascii=False)
    print(f"saved {out}")


if __name__ == "__main__":
    main()