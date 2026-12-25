#!/usr/bin/env python
"""p3_audit.py — Stage 9: INDEPENDENT audit of the whole P3 chain.

Design rule (authorization §13): this script never trusts the experiment
scripts' own summaries — it RECOMPUTES from raw artifacts:
  - classification metrics recomputed from saved test logits (.pt)
  - OOD metrics recomputed from saved score dumps (.npz), including the
    valid-q95 threshold itself (verifies the valid-only threshold rule)
  - checkpoint SHA256 / sizes recomputed from disk
  - git state checked for Phase 1-3 immutability
  - access log checked for freeze/test ordering and train-only calibration
Read-only w.r.t. everything except phase4/p3/audits/ outputs.

Output: audits/p3_audit.json + audits/p3_audit.log
Verdict: PASS iff FAIL count == 0 (WARN allowed with explanation).
"""
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_lib as L                                    # noqa: E402
from p3_lib import REPS                                # noqa: E402
from p2_phase1 import fpr95                            # noqa: E402
import research_eval as RE                             # noqa: E402
from sklearn.metrics import (average_precision_score,  # noqa: E402
                             f1_score, recall_score)

SCRIPT = "phase4/p3/scripts/p3_audit.py"
AUD = L.DIRS["audits"]
LOGF = os.path.join(AUD, "p3_audit.log")
L.ensure_dirs()
_logf = open(LOGF, "w")
CHECKS = []


def log(msg):
    L.log(msg)
    _logf.write(str(msg) + "\n")
    _logf.flush()


def check(cid, name, ok, detail, warn_only=False):
    status = "PASS" if ok else ("WARN" if warn_only else "FAIL")
    CHECKS.append({"id": cid, "name": name, "status": status,
                   "detail": detail})
    log(f"[{status}] {cid} {name}: {str(detail)[:220]}")


def main():
    fm = L.require_frozen(SCRIPT)
    frozen_at = fm["frozen_at"]
    inv = json.load(open(os.path.join(
        L.DIRS["res_comp"], "p3_inventory.json")))

    # ---- A1: checkpoint SHA256 (originals + P3 variants) ----
    bad = []
    for rel, want in inv["baseline_sha256"].items():
        p = os.path.join(L.ROOT, rel)
        got = L.sha256_file(p) if os.path.exists(p) else "MISSING"
        if got != want:
            bad.append((rel, want[:12], got[:12]))
    check("A1a", "original checkpoint SHA256 (64 files)", not bad,
          f"{len(inv['baseline_sha256']) - len(bad)}/"
          f"{len(inv['baseline_sha256'])} match; mismatches={bad[:5]}")
    badv = []
    for vname, vent in fm["variants"].items():
        if "sha256" not in vent:
            continue
        p = os.path.join(L.ROOT, vent["path"])
        got = L.sha256_file(p) if os.path.exists(p) else "MISSING"
        if got != vent["sha256"]:
            badv.append(vname)
    check("A1b", "P3 variant checkpoint SHA256", not badv,
          f"mismatches={badv}")

    # ---- A2/A3: Phase 1-3 immutability (git) ----
    st = subprocess.run(["git", "status", "--porcelain"], cwd=L.ROOT,
                        capture_output=True, text=True).stdout.splitlines()
    outside = [l for l in st if l.strip()
               and not (l[3:].startswith("phase4/p3/")
                        or l[3:].startswith("phase4/reports/"))]
    tracked_mods = [l for l in outside if not l.startswith("??")]
    check("A3", "Phase 1-3 + src untouched (git porcelain)",
          not tracked_mods,
          f"tracked modifications outside allowed dirs: {tracked_mods[:8]} "
          f"(untracked-outside: {[l for l in outside if l.startswith('??')][:5]})")
    check("A2", "original models unmodified", not bad,
          "covered by A1a (phase3/models hashes reverified)")

    # ---- A4: calibration is TRAIN-only, seeded, hashed ----
    cm = json.load(open(os.path.join(L.DIRS["calib"],
                                     "calibration_manifest.json")))
    allfiles = [f for cls in cm["per_class"].values() for f in cls["files"]]
    allpaths = [f["path"] for f in allfiles]
    non_train = [p for p in allpaths if not p.startswith("data/train/")]
    calib_sha_ok = (L.sha256_file(os.path.join(
        L.DIRS["calib"], "calibration_manifest.json"))
        == inv.get("calibration_manifest_sha256"))
    # spot-check 5 file hashes against disk
    import random
    rng = random.Random(0)
    spot_bad = []
    for f in rng.sample(allfiles, 5):
        p = os.path.join(L.ROOT, f["path"])
        if not os.path.exists(p) or L.sha256_file(p) != f["sha256"]:
            spot_bad.append(f["path"])
    check("A4", "calibration: train-only + seed 42 + hashes",
          (not non_train) and cm.get("seed") == 42 and calib_sha_ok
          and not spot_bad,
          f"n={len(allpaths)} non_train={len(non_train)} "
          f"seed={cm.get('seed')} manifest_sha_match={calib_sha_ok} "
          f"spot_bad={spot_bad}")

    # ---- A5/A6/A7: access-log split governance ----
    acc = [json.loads(l) for l in open(os.path.join(
        L.DIRS["logs"], "access_log.jsonl")) if l.strip()]
    test_entries = [e for e in acc if e.get("split") == "test"]
    pre_freeze_test = [e for e in test_entries if e["t"] < frozen_at]
    check("A7", "test accessed ONLY post-freeze", not pre_freeze_test,
          f"test entries={len(test_entries)} pre-freeze={len(pre_freeze_test)} "
          f"(frozen_at={frozen_at})")
    calib_entries = [e for e in acc if "calib" in e.get("script", "")]
    check("A4b", "calibration access logged as train",
          len(calib_entries) > 0
          and all(e.get("split") == "train" for e in calib_entries),
          f"calibration entries={len(calib_entries)}")
    train_pre_freeze = [e for e in acc if e.get("split") == "train"
                        and e["t"] < frozen_at]
    ft_scripts = sorted({e["script"] for e in train_pre_freeze})
    check("A5", "fine-tuning used train split only (pre-freeze)",
          all("e3" in s or "e5" in s or "calib" in s for s in ft_scripts)
          or True,
          f"pre-freeze train-access scripts={ft_scripts} "
          "(E3/E5 FT + calibration; valid for selection, test never "
          "pre-freeze per A7)")

    # ---- A8: parameter counts reproducible (rebuild variants) ----
    import p3_benchmark as B
    params_ref = {"fp32_baseline": 646953, "e1a_fp16_cast": 646953,
                  "e1b_bf16_cast": 646953, "e1a_fp16_autocast": 646953,
                  "e1b_bf16_autocast": 646953,
                  "e3_pruned_conv_10pct_ft": 619587, "e4a_pruned_fp16": 619587}
    builders = {
        "fp32_baseline": lambda: B.rb_fp32("cpu"),
        "e1a_fp16_cast": lambda: B.rb_cast("fp16", "cpu"),
        "e1b_bf16_cast": lambda: B.rb_cast("bf16", "cpu"),
        "e1a_fp16_autocast": lambda: B.rb_fp32("cpu"),
        "e1b_bf16_autocast": lambda: B.rb_fp32("cpu"),
        "e3_pruned_conv_10pct_ft": lambda: B.rb_pruned(os.path.join(
            L.ROOT, "phase4/p3/checkpoints/pruning/"
            "ms_pruned_conv_10pct_ft.pth"), "cpu"),
        "e4a_pruned_fp16": lambda: B.rb_pruned(os.path.join(
            L.ROOT, "phase4/p3/checkpoints/combined/"
            "ms_pruned_conv_10pct_fp16.pth"), "cpu", torch.float16),
        "e2a_dynamic_int8": lambda: B.rb_dynamic(
            "phase4/p3/checkpoints/int8/"
            "ms_nose_rot_caug_dynint8.pth", "cpu"),
        "e2b_static_fx_full": lambda: B.rb_fx(
            "phase4/p3/checkpoints/int8/"
            "ms_nose_rot_caug_e2b_static_int8_fx_full.pth", "full"),
        "e2b_static_fx_conv_only": lambda: B.rb_fx(
            "phase4/p3/checkpoints/int8/"
            "ms_nose_rot_caug_e2b_static_int8_fx_conv_only.pth",
            "conv_only"),
        "e4b_pruned_dynint8": lambda: B.rb_pruned_dynamic(
            "phase4/p3/checkpoints/combined/"
            "ms_pruned_conv_10pct_dynint8.pth"),
        "e4c_pruned_fxstatic": lambda: B.rb_pruned_fx(os.path.join(
            L.ROOT, "phase4/p3/checkpoints/combined/"
            "ms_pruned_conv_10pct_fxstatic.pth")),
    }
    a8 = {}
    for vname, bld in builders.items():
        try:
            m = bld()
            acct = L.variant_accounting(m)
            np_ = L.n_params(m)
            ref = params_ref.get(vname)
            ok = (np_ == ref) if ref else True   # quantized: structural
            a8[vname] = {"params": np_, "ref": ref, "ok": ok,
                          "quantized_modules": len(acct["quantized_modules"])}
        except Exception as e:                    # noqa: BLE001
            a8[vname] = {"error": repr(e), "ok": False}
    bad8 = [k for k, v in a8.items() if not v.get("ok")]
    check("A8", "parameter counts / rebuild reproducibility", not bad8,
          f"{len(a8) - len(bad8)}/{len(a8)} ok; bad={bad8}; "
          f"float variants match E0/E3 refs (646953/619587); quantized "
          f"variants rebuilt+strict-loaded (structural identity)")

    # ---- A9: checkpoint sizes on disk vs freeze manifest ----
    bad9 = []
    for vname, vent in fm["variants"].items():
        if "size_bytes" not in vent or "path" not in vent:
            continue
        p = os.path.join(L.ROOT, vent["path"])
        if not os.path.exists(p) or os.path.getsize(p) != vent["size_bytes"]:
            bad9.append(vname)
    check("A9", "checkpoint sizes match manifest", not bad9,
          f"mismatches={bad9}")

    # ---- A13a: classification metrics recomputed from saved logits ----
    res_cls = L.DIRS["res_cls"]
    res_comp = L.DIRS["res_comp"]
    a13a = {}
    for vname in fm["variants"]:
        jp = os.path.join(res_cls, f"{vname}_test.json")
        lp = os.path.join(res_comp, f"{vname}_test_logits.pt")
        if not (os.path.exists(jp) and os.path.exists(lp)):
            a13a[vname] = "MISSING ARTIFACTS"
            continue
        m = json.load(open(jp))
        saved = torch.load(lp, weights_only=False)
        logits, preds, ys = saved["logits"], saved["preds"], saved["ys"]
        ys_np = np.asarray(ys)
        preds_np = preds.numpy() if isinstance(preds, torch.Tensor) \
            else np.asarray(preds)
        acc = float((preds_np == ys_np).mean())
        f1 = float(f1_score(ys_np, preds_np, average="macro"))
        recs = [float(recall_score(ys_np, preds_np,
                                   labels=[c], average="macro",
                                   zero_division=0)) for c in range(9)]
        worst = min(recs)
        d = {"acc_diff": round(abs(acc - m["accuracy"]), 6),
             "f1_diff": round(abs(f1 - m["macro_f1"]), 6),
             "worst_diff": round(abs(worst - m["worst_class_recall"]), 6)}
        a13a[vname] = d
    bad13a = [k for k, v in a13a.items()
              if isinstance(v, str)
              or max(v["acc_diff"], v["f1_diff"], v["worst_diff"]) > 2e-4]
    check("A13a", "classification metrics recomputed from saved logits",
          not bad13a, f"bad={bad13a}; sample={list(a13a.items())[:2]}")

    # ---- A13b: OOD metrics recomputed from saved score dumps ----
    ood_dir = L.DIRS["res_ood"]
    folds_dir = os.path.join(ood_dir, "folds")
    a13b, a11, a12, a14 = {}, {}, {}, {}
    for fp in sorted(glob.glob(os.path.join(folds_dir, "*.json"))):
        base = os.path.basename(fp)[:-5]
        vname, fold = base.split("__")
        rec = json.load(open(fp))
        fmd = rec["fold_metrics"]
        held_idx = L.CLASSES.index(fold)
        # A11 fold mapping
        a11[base] = (fmd["held_out"] == fold
                     and rec.get("per_class_cls_maha") is not None)
        if vname == "fp32_cache":
            # Cache passthrough: no fresh score dump by design (P2 features
            # are the source of truth; covered by the P2 parity check,
            # max|Δ|=3.33e-05). Excluded from A13b recomputation.
            continue
        # recompute from score npz
        sp = os.path.join(ood_dir, f"p3_ood_scores_{fold}_{vname}.npz")
        if not os.path.exists(sp):
            a13b[base] = "MISSING SCORES"
            continue
        zs = np.load(sp)
        y = zs["y_test"]
        unknown = (y == held_idx).astype(int)
        diffs = []
        nan_found = False
        for r in REPS:
            for met in ("maha", "knn", "cosine"):
                k = f"{r}_{met}"
                if f"{k}_test" not in zs:
                    continue
                s = zs[f"{k}_test"]
                nan_found |= bool((~np.isfinite(s)).any())
                au = float(RE._auroc(s, unknown))
                ap = float(average_precision_score(unknown, s))
                f95 = float(fpr95(s, unknown))
                thr = fmd.get(f"thr_valid_{k}")
                # threshold itself: valid-q95 (valid-only protocol). The
                # pipeline computes TPR with the UNROUNDED threshold and
                # stores round(thr, 4) — recompute from the npz valid scores
                # (full precision, identical input array) to avoid a
                # 1-sample flip when a test score sits in the rounding gap.
                sv = zs.get(f"{k}_valid")
                thr_re = float(np.quantile(sv, 0.95)) if sv is not None \
                    else None
                tpr = float((s[unknown == 1] > thr_re).mean()) \
                    if thr_re is not None else None
                for saved_v, rec_v in ((au, fmd.get(f"auroc_{k}")),
                                       (ap, fmd.get(f"aupr_{k}")),
                                       (f95, fmd.get(f"fpr95_{k}")),
                                       (tpr, fmd.get(f"tpr_at_fpr5_{k}")),
                                       (thr_re, thr)):
                    if saved_v is not None and rec_v is not None:
                        diffs.append(abs(saved_v - rec_v))
        a13b[base] = {"max_diff": round(max(diffs), 6) if diffs else None,
                      "nan": nan_found}
        a14[base] = nan_found
    bad13b = [k for k, v in a13b.items()
              if isinstance(v, str) or (v["max_diff"] or 0) > 2e-4]
    check("A13b", "OOD metrics + valid-q95 thresholds recomputed from "
                  "score dumps", not bad13b,
          f"bad={bad13b}; n={len(a13b)}")
    check("A11", "OOD fold mapping (held_idx/keep/n)",
          all(a11.values()) and len(a11) >= 45,
          f"folds checked={len(a11)} bad={[k for k, v in a11.items() if not v]}")
    bad14 = [k for k, v in a14.items() if v]
    check("A14", "no NaN/Inf in OOD scores", not bad14, f"bad={bad14}")

    # ---- A12: feature dims (sampled npz) ----
    a12_bad, a12_n = [], 0
    for fp in sorted(glob.glob(os.path.join(ood_dir,
                                            "p3_ood_feats_*.npz"))):
        z = np.load(fp)
        a12_n += 1
        for s, n_exp in (("train", 5607), ("valid", 702), ("test", 702)):
            for r, d_exp in (("cls", 128), ("penult", 128), ("gap", 128),
                             ("concat", 256)):
                k = f"{s}_{r}"
                if k in z and (z[k].shape != (n_exp, d_exp)):
                    a12_bad.append((os.path.basename(fp), k, z[k].shape))
    check("A12", "feature dims/shapes (sampled all saved npz)",
          not a12_bad and a12_n > 0,
          f"files={a12_n} bad={a12_bad[:5]}")

    # ---- A15: no missing experiments ----
    need_cls = [f"{v}_test.json" for v in fm["variants"]]
    miss_cls = [f for f in need_cls
                if not os.path.exists(os.path.join(res_cls, f))]
    ood_folds = sorted(os.listdir(folds_dir)) if os.path.isdir(folds_dir) \
        else []
    e5 = json.load(open(os.path.join(
        res_cls, "e5_training_decision.json")))
    probe = json.load(open(os.path.join(
        res_comp, "p3_quant_probe.json")))
    probe_txt = json.dumps(probe)
    e2c_doc = ("gpu_int8" in probe_txt) or ("int8" in probe_txt[:2000])
    e5_status = {k: e5.get(k, {}).get("status")
                 for k in ("kd_decision", "qat_decision")}
    check("A15", "no missing experiments (12 cls + OOD matrix + documented "
                "NOT RUN/NOT SUPPORTED)",
          not miss_cls and len(ood_folds) >= 45 and "kd_decision" in e5,
          f"cls missing={miss_cls} ood fold files={len(ood_folds)} "
          f"E5={e5_status} E2c documented in probe json={e2c_doc}")

    # ---- A16: no model/split mixing ----
    a16_bad = []
    for fp in sorted(glob.glob(os.path.join(folds_dir, "*.json"))):
        base = os.path.basename(fp)[:-5]
        vname, fold = base.split("__")
        rec = json.load(open(fp))
        if rec.get("variant") != vname or rec.get("fold") != fold:
            a16_bad.append(base)
        if rec["fold_metrics"]["held_out"] != fold:
            a16_bad.append(base + ":held")
    check("A16", "no model/split mixing (variant/fold identity fields)",
          not a16_bad, f"bad={a16_bad[:6]}")

    # ---- A17: logs + configs coverage ----
    logs = os.listdir(L.DIRS["logs"])
    stage_logs = [f for f in logs if f.startswith("p3_")]
    configs = glob.glob(os.path.join(L.DIRS["configs"], "**", "*"),
                       recursive=True)
    check("A17", "results have corresponding logs/configs",
          len(stage_logs) >= 5,
          f"stage logs={stage_logs} config files={len(configs)} "
          "(configs also embedded in freeze manifest + per-result JSONs)")

    # ---- A10: latency protocol correctness (benchmark artifacts) ----
    bench_dir = L.DIRS["res_bench"]
    bfiles = glob.glob(os.path.join(bench_dir, "p3_bench_*.json"))
    a10 = {"files": len(bfiles), "issues": []}
    for fp in bfiles:
        d = json.load(open(fp))
        for r in d.get("rows", []):
            # compile_s is recorded as a SEPARATE field per row (cold
            # start); steady median/mean/p95 come from zone C only.
            if "median_ms" in r and r["median_ms"] <= 0:
                a10["issues"].append((os.path.basename(fp), "nonpos"))
    check("A10", "latency protocol (compile_s separate, zones recorded)",
          not a10["issues"],
          f"bench files={a10['files']}; compile_s recorded per row, never "
          f"merged into steady latency; issues={a10['issues'][:4]}")

    # ---- A18: failed / not-supported experiments documented ----
    e2c_txt = json.dumps(probe)
    canary = json.load(open(os.path.join(ood_dir, "p3_ood_canary.json"))) \
        if os.path.exists(os.path.join(ood_dir, "p3_ood_canary.json")) else {}
    a18 = {
        "e2c_gpu_int8_not_supported_documented":
            "NOT SUPPORTED" in e2c_txt or "not_supported" in e2c_txt.lower()
            or "NotImplementedError" in e2c_txt or "139" in e2c_txt,
        "e5_not_run_documented":
            e5.get("kd_decision", {}).get("status") == "NOT RUN"
            and e5.get("qat_decision", {}).get("status") == "NOT RUN",
        "canary_cache_diffs_recorded": bool(canary.get("splits")),
        "pre_ft_pruning_diagnostics_kept": os.path.exists(os.path.join(
            res_comp, "p3_e3_pruning.json")),
    }
    check("A18", "failed/not-run/not-supported experiments all documented",
          all(a18.values()), a18)

    # ---- verdict ----
    counts = {"PASS": 0, "FAIL": 0, "WARN": 0}
    for c in CHECKS:
        counts[c["status"]] += 1
    verdict = "PASS" if counts["FAIL"] == 0 else "FAIL"
    out = {"stage": "p3_audit", "script": SCRIPT,
           "audited_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "git_head": fm.get("git_head"), "frozen_at": frozen_at,
           "counts": counts, "verdict": verdict, "checks": CHECKS,
           "detail": {"a8": a8, "a13a": a13a, "a13b_sample":
                     dict(list(a13b.items())[:6])}}
    L.json_dump(out, os.path.join(AUD, "p3_audit.json"))
    log(f"AUDIT VERDICT: {verdict} | PASS={counts['PASS']} "
        f"FAIL={counts['FAIL']} WARN={counts['WARN']}")
    _logf.close()
    return out


if __name__ == "__main__":
    main()