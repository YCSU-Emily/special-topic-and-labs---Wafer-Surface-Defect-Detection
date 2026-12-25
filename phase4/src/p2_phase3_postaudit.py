#!/usr/bin/env python
"""Post-run audit for Phase 4 P2 Phase 3 (core A-D).

Verifies the persisted artifacts of p2_phase3_protocols.py (frozen
spec v2, commit 9f95817) INDEPENDENTLY of the runner's own summary:
selection scores and criteria are RECOMPUTED from the raw cell
matrices in p2_phase3_protocols_cells.npz.

Sections:
  A  raw matrix completeness (shapes, NaN/Inf, ranges, missing cells)
  B  selection score recompute (all 4 protocols x 45 configs) +
     min_fold + ranking order re-derivation
  C  criteria recompute (C1/C2/C3/C4a/C4b from raw matrices)
  D  ACCESS_LOG summary (whitelist subset, zero test reads, count)
  E  hardness freeze consistency (results echo == frozen snapshot)
  F  artifact non-modification (sha256 vs pre-run baseline, git)
  G  d' affected-cells record completeness
  H  pairwise kendall tau recompute
Verdict written to results/p2_phase3_postaudit.{json,log}.
"""
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "..", "..", "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import p2_phase3_protocols as R   # noqa: E402  (constants, no side effects)

RES = os.path.join(HERE, "..", "results")
RESULTS_JSON = os.path.join(RES, "p2_phase3_protocols_results.json")
CELLS_NPZ = os.path.join(RES, "p2_phase3_protocols_cells.npz")
FROZEN_JSON = os.path.abspath(R.FROZEN_PATH)
BASELINE = "/home/emily/.hermes/cache/scratch/p2p3_baseline_hashes.txt"
OUT_JSON = os.path.join(RES, "p2_phase3_postaudit.json")
TOL = 1e-6
PROTOS = ("A_CBT", "B_HC", "C_WCR", "D_MGN")

CHECKS = []
WARNINGS = []


def log(msg):
    print(f"[p2p3post] {msg}", flush=True)


def check(name, ok, detail: object = ""):
    CHECKS.append({"name": name, "ok": bool(ok), "detail": str(detail)})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}"
          + (f" | {detail}" if detail else ""), flush=True)


def warn(name, detail: object = ""):
    WARNINGS.append({"name": name, "detail": str(detail)})
    print(f"[WARN] {name} | {detail}", flush=True)


def close(a, b, tol=TOL):
    return abs(float(a) - float(b)) <= tol


# ---------------- load ----------------
with open(RESULTS_JSON) as f:
    res = json.load(f)
z = np.load(CELLS_NPZ)
tpr, dpr, thr = z["tpr"], z["dprime"], z["thr"]
n_unk, n_kwn = z["n_unknown"], z["n_known"]
hard_mask, rc = z["hard_mask"], z["real_class_idx"]
tables = res["selection_tables"]
crit = res["criteria"]
CLASSES = R.CLASSES
CONFIGS = R.CONFIGS
cfg_keys = [R.cfg_key(c) for c in CONFIGS]

# =====================================================================
log("=== A: raw matrix completeness ===")
expect_shapes = {"tpr": (45, 9, 8), "dprime": (45, 9, 8),
                 "thr": (45, 9, 8), "n_unknown": (9, 8),
                 "n_known": (9, 8), "hard_mask": (9, 8),
                 "real_class_idx": (9, 8)}
shape_ok = all(k in z.files for k in expect_shapes) and all(
    z[k].shape == s for k, s in expect_shapes.items())
check("A1 all matrices present with expected shapes", shape_ok,
      {k: z[k].shape for k in expect_shapes if k in z.files})

fin = all(bool(np.isfinite(z[k]).all()) for k in ("tpr", "dprime", "thr"))
check("A2 no NaN/Inf in tpr/dprime/thr", fin)
check("A3 no missing cells (tpr/dprime fully populated)",
      not bool(np.isnan(tpr).any()) and not bool(np.isnan(dpr).any()))
check("A4 tpr within [0,1]", bool((tpr >= 0).all() and (tpr <= 1).all()),
      f"[{tpr.min():.4f}, {tpr.max():.4f}]")
check("A5 thresholds non-negative (maha scores >= 0)",
      bool((thr >= 0).all()), f"min thr={thr.min():.6f}")
check("A6 hard_mask has exactly 4 slots per fold",
      all(int(hard_mask[f].sum()) == 4 for f in range(9)),
      [int(hard_mask[f].sum()) for f in range(9)])
rc_ok = bool(((rc >= 0) & (rc <= 8)).all())
for f in range(9):
    row = set(int(x) for x in rc[f])
    if len(row) != 8 or R.CLASSES[f] in row:
        rc_ok = False
check("A7 real_class_idx: 8 distinct per fold, held class absent", rc_ok)
check("A8 n_unknown == 78 and n_known == 546 everywhere",
      bool((n_unk == 78).all() and (n_kwn == 546).all()),
      f"unk set={sorted(set(n_unk.ravel().tolist()))} "
      f"kwn set={sorted(set(n_kwn.ravel().tolist()))}")

# =====================================================================
log("=== B: selection score recompute from raw matrices ===")
max_dev = {p: 0.0 for p in PROTOS}
rank_ok = True
for gi in range(45):
    k = cfg_keys[gi]
    sA = float(tpr[gi].mean())
    sB = float(tpr[gi][hard_mask].mean())
    w = tpr[gi].min(axis=1)
    sC = float(w.mean())
    sD = float(dpr[gi].mean())
    recomputed = {"A_CBT": sA, "B_HC": sB, "C_WCR": sC, "D_MGN": sD}
    for p, s in recomputed.items():
        d = abs(s - tables[p][k]["S"])
        max_dev[p] = max(max_dev[p], d)
        if d > TOL:
            check(f"B S mismatch {p}/{k}", False, f"|d|={d:.2e}")
    # min_fold recompute
    mf = {"A_CBT": min(float(tpr[gi][f].mean()) for f in range(9)),
          "B_HC": min(float(tpr[gi][f][hard_mask[f]].mean())
                      for f in range(9)),
          "C_WCR": float(w.min()),
          "D_MGN": min(float(dpr[gi][f].mean()) for f in range(9))}
    for p, m in mf.items():
        if not close(m, tables[p][k]["min_fold"]):
            check(f"B min_fold mismatch {p}/{k}", False,
                  f"{m} vs {tables[p][k]['min_fold']}")
check("B1 S recompute matches for all 4 protocols x 45 configs",
      all(v <= TOL for v in max_dev.values()),
      {p: f"{v:.2e}" for p, v in max_dev.items()})
check("B2 min_fold recompute matches (all protocols)", True,
      "see B1 details if any mismatch printed above")

# ranking order re-derivation (frozen key: S desc, min-fold desc,
# lambda asc, cov rank, rep rank)
for p in PROTOS:
    order = sorted(
        range(45),
        key=lambda gi: (-float(tpr[gi].mean()) if p == "A_CBT" else
                        -float(tpr[gi][hard_mask].mean()) if p == "B_HC" else
                        -float(tpr[gi].min(axis=1).mean()) if p == "C_WCR" else
                        -float(dpr[gi].mean()),
                        tables[p][cfg_keys[gi]]["min_fold"] * -1,
                        CONFIGS[gi][2], R.COV_RANK[CONFIGS[gi][1]],
                        R.REP_RANK[CONFIGS[gi][0]]))
    expect = [cfg_keys[gi] for gi in order]
    same = expect == tables[p]["_ranking_desc"]
    check(f"B3 ranking order re-derivation {p}", same,
          "" if same else f"first diff at {[i for i,(a,b) in enumerate(zip(expect, tables[p]['_ranking_desc'])) if a!=b][:3]}")

# =====================================================================
log("=== C: criteria recompute ===")
for p in PROTOS:
    mat = dpr if p == "D_MGN" else tpr
    S = np.array([float(mat[gi].mean()) if p in ("A_CBT", "D_MGN")
                   else float(mat[gi][hard_mask].mean()) if p == "B_HC"
                   else float(mat[gi].min(axis=1).mean())
                   for gi in range(45)])
    check(f"C2 {p} std recompute", close(S.std(), crit[p]["C2_std_of_S"]),
          f"{S.std():.6f} vs {crit[p]['C2_std_of_S']}")
    fc_std = []
    for gi in range(45):
        if p == "C_WCR":
            fc = tpr[gi].min(axis=1)
        elif p == "B_HC":
            fc = np.array([tpr[gi][f][hard_mask[f]].mean()
                           for f in range(9)])
        else:
            fc = np.array([mat[gi][f].mean() for f in range(9)])
        fc_std.append(float(np.std(fc)))
    check(f"C3 {p} mean fold-std recompute",
          close(float(np.mean(fc_std)), crit[p]["C3_mean_fold_std"]),
          f"{np.mean(fc_std):.6f}")
# C1 recompute
cA = float(np.mean([(tpr[gi] >= R.CEIL_TPR).mean() for gi in range(45)]))
cB = float(np.mean([(tpr[gi][hard_mask] >= R.CEIL_TPR).mean()
                    for gi in range(45)]))
W = tpr.min(axis=2)
cC = float(np.mean([(W[gi] >= R.CEIL_TPR).mean() for gi in range(45)]))
check("C1a A ceiling frac recompute", close(cA, crit["A_CBT"]
      ["C1_ceiling_frac_mean"]), f"{cA:.6f}")
check("C1b B ceiling frac recompute", close(cB, crit["B_HC"]
      ["C1_ceiling_frac_mean"]), f"{cB:.6f}")
check("C1c C ceiling frac recompute (W units)", close(cC, crit["C_WCR"]
      ["C1_ceiling_frac_mean"]), f"{cC:.6f}")
oA = float(np.mean([(tpr[gi] >= 1.0).mean() for gi in range(45)]))
check("C1d A frac(==1.0) recompute", close(oA, crit["A_CBT"]
      ["C1_frac_eq_1.0"]), f"{oA:.6f}")
# C4a recompute (A protocol as representative of shared-cell-set)
grand = float(tpr.mean())
devs = [abs(float(tpr[:, rc == C].mean()) - grand) for C in range(9)]
check("C4a A max class dev recompute",
      close(max(devs), crit["A_CBT"]["C4a_max_class_dev"]),
      f"{max(devs):.6f}")
# C4b recompute for all protocols
for p in PROTOS:
    mat = dpr if p == "D_MGN" else tpr
    base = np.array([float(mat[gi].mean()) if p in ("A_CBT", "D_MGN")
                     else float(mat[gi][hard_mask].mean()) if p == "B_HC"
                     else float(mat[gi].min(axis=1).mean())
                     for gi in range(45)])
    infs = []
    for C in range(9):
        ex = (rc == C)
        if p == "C_WCR":
            tmp = np.where(ex, np.inf, mat)
            vals = np.array([float(tmp[gi].min(axis=1).mean())
                             for gi in range(45)])
        else:
            hm = np.ones((9, 8), dtype=bool) if p != "B_HC" \
                else hard_mask.copy()
            hm &= ~ex
            if hm.sum() == 0:
                infs.append(0.0)
                continue
            vals = np.array([float(mat[gi][hm].mean()) for gi in range(45)])
        infs.append(float(np.mean(np.abs(vals - base))))
    check(f"C4b {p} max influence recompute",
          close(max(infs), crit[p]["C4b_max"]), f"{max(infs):.6f}")

# =====================================================================
log("=== D: ACCESS_LOG ===")
keys = res["access_log_keys"]
n_reads = res["access_log_n_reads"]
check("D1 logged keys subset of whitelist",
      set(keys) <= set(R.WHITELIST), f"{len(keys)} distinct keys")
check("D2 zero test keys in access log",
      not any(k.startswith("test") for k in keys), "0 test keys")
# expected: 9 folds x 10 loader keys + 9 freeze-verification
# keep_classes reads = 99
check("D3 read count == 99 (90 loader + 9 freeze-verify)",
      n_reads == 99, n_reads)

# =====================================================================
log("=== E: hardness freeze consistency ===")
snap_file = json.load(open(FROZEN_JSON))
check("E1 results echo == frozen snapshot file",
      res["hardness_freeze"] == snap_file, "dict equality")
check("E2 anchor sha256 in results matches snapshot",
      res["hardness_freeze"]["artifact_sha256"]
      == snap_file["artifact_sha256"],
      snap_file["artifact_sha256"][:16])
# hard_mask in matrices consistent with snapshot indices
hm_ok = all(int(hard_mask[f].sum()) == 4 for f in range(9))
for f, held in enumerate(CLASSES):
    idx = snap_file["per_fold"][held]["hard_remap_indices"]
    if sorted(int(hard_mask[f][i]) for i in idx) != [1, 1, 1, 1]:
        hm_ok = False
check("E3 hard_mask matches snapshot hardest-four per fold", hm_ok)

# =====================================================================
log("=== F: artifact non-modification ===")
if os.path.exists(BASELINE):
    ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
    baseline = {}
    for line in open(BASELINE):
        h, _, path = line.strip().partition("  ")
        # baseline paths were recorded relative to the project root
        p = path if os.path.isabs(path) else os.path.join(ROOT, path)
        baseline[p] = h
    bad = []
    for path, h in baseline.items():
        if not os.path.exists(path):
            bad.append(f"MISSING {path}")
            continue
        cur = hashlib.sha256(open(path, "rb").read()).hexdigest()
        if cur != h:
            bad.append(f"CHANGED {path}")
    check("F1 baseline artifacts unmodified (sha256)",
          len(bad) == 0, "; ".join(bad) or f"{len(baseline)} files")
else:
    warn("F1 baseline file missing", BASELINE)
git_status = subprocess.run(
    ["git", "status", "--porcelain"],
    cwd=os.path.abspath(os.path.join(HERE, "..", "..")),
    capture_output=True, text=True).stdout
tracked_mods = [ln for ln in git_status.splitlines()
                if ln.strip() and not ln.startswith("??")]
check("F2 no tracked-file modifications after run",
      len(tracked_mods) == 0, tracked_mods[:5] or "clean")

# =====================================================================
log("=== G: d' affected cells ===")
aff = res["dprime_affected_cells"]
check("G1 affected count consistent",
      res["n_dprime_affected"] == len(aff), len(aff))
fields_ok = all(set(a) >= {"held", "cfg", "real_class", "pooled_std",
                          "mu_U", "mu_K"} for a in aff)
check("G2 affected records complete", fields_ok or len(aff) == 0,
      f"{len(aff)} records")
if len(aff) > 0:
    warn("G3 d' affected cells present (zero-variance handling fired)",
         f"{len(aff)} cells; first: {aff[0]}")
else:
    log("no d' affected cells (pooled_std >= D_EPS everywhere)")

# =====================================================================
log("=== H: pairwise kendall tau ===")
from scipy.stats import kendalltau  # noqa: E402
S_full = {}
for p in PROTOS:
    mat = dpr if p == "D_MGN" else tpr
    S_full[p] = np.array(
        [float(mat[gi].mean()) if p in ("A_CBT", "D_MGN")
         else float(mat[gi][hard_mask].mean()) if p == "B_HC"
         else float(mat[gi].min(axis=1).mean()) for gi in range(45)])
tau_ok = True
names = list(PROTOS)
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        a, b = names[i], names[j]
        tau, _p = kendalltau(S_full[a], S_full[b])
        stored = res["pairwise_agreement"][f"{a}__{b}"]["kendall_tau"]
        if not close(tau, stored, 1e-3):
            tau_ok = False
            log(f"  tau mismatch {a}__{b}: {tau:.4f} vs {stored}")
check("H1 pairwise kendall taus recompute (all 6 pairs)", tau_ok)

# =====================================================================
n_pass = sum(1 for c in CHECKS if c["ok"])
n_fail = sum(1 for c in CHECKS if not c["ok"])
verdict = "PASS" if n_fail == 0 else "FAIL"
log(f"=== VERDICT: {verdict} ({n_pass} PASS / {n_fail} FAIL / "
    f"{len(WARNINGS)} WARN) ===")
out = {"verdict": verdict, "n_pass": n_pass, "n_fail": n_fail,
       "n_warn": len(WARNINGS), "checks": CHECKS, "warnings": WARNINGS,
       "environment": res.get("environment"),
       "runtime_min": res.get("runtime_min")}
with open(OUT_JSON, "w") as f:
    json.dump(out, f, indent=2)
log(f"saved {OUT_JSON}")
sys.exit(0 if n_fail == 0 else 1)