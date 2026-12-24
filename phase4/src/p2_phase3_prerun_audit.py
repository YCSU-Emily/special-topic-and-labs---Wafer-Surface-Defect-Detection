#!/usr/bin/env python
"""Pre-run audit for Phase 4 P2 Phase 3 (frozen spec v2 §9.7).

Runs BEFORE the experiment. The experiment must NOT run until this
audit passes AND the user confirms. Sections:

  V  frozen constants (spec v2 values present and correct)
  U  synthetic unit-checks: threshold/TPR strict->, d' formula +
     epsilon handling, hardest-four tie-break, agg_S/agg_C, C1 gate
     (PASS and FAIL paths), C4a/C4b hand-computed scenarios,
     ranking sort key (S primary, min-fold tie-break)
  S  source scan (AST): no .files enumeration, no test_* string
     constants outside docstrings, npz access only through the
     whitelist guard, exactly 2 np.load sites, no model-loading
     calls, no research_eval/research_models import, only the four
     approved protocols registered, no BND
  D  data-access dry-run: 9 folds through the whitelist loader;
     ACCESS_LOG subset of whitelist, zero test_* reads, shapes,
     NaN/Inf checks
  F  hardness freeze verification: snapshot exists, sha256 matches
     anchor artifact, per-fold tables complete, re-derivation
     idempotent

Outputs results/p2_phase3_prerun_audit.{json,log}.
"""
import ast
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "..", "..", "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import p2_phase3_protocols as R   # noqa: E402  (module import, inert)

OUT_JSON = os.path.join(HERE, "..", "results",
                        "p2_phase3_prerun_audit.json")
CHECKS = []


def log(msg):
    print(f"[p2p3pre] {msg}", flush=True)


def check(name, ok, detail: object = ""):
    CHECKS.append({"name": name, "ok": bool(ok), "detail": str(detail)})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}"
          + (f" | {detail}" if detail else ""), flush=True)


TOL = 1e-6


def close(a, b, tol=TOL):
    return abs(float(a) - float(b)) <= tol


# =====================================================================
# V — frozen constants
# =====================================================================
log("=== V: frozen constants (spec v2) ===")
check("V1 CEIL_TPR == 0.999", R.CEIL_TPR == 0.999, R.CEIL_TPR)
check("V2 D_EPS == 1e-8", R.D_EPS == 1e-8, R.D_EPS)
check("V3 Q_VALID == 0.95", R.Q_VALID == 0.95, R.Q_VALID)
check("V4 C1_GATE == 0.50", R.C1_GATE == 0.50, R.C1_GATE)
check("V5 N_HARD == 4", R.N_HARD == 4, R.N_HARD)
check("V6 anchor == cls|shared|0.0", R.ANCHOR_KEY == "cls|shared|0.0",
      R.ANCHOR_KEY)
check("V7 whitelist has no test keys",
      not any(k.startswith("test") for k in R.WHITELIST),
      f"{len(R.WHITELIST)} keys")
expected_wl = {"train_cls", "train_penult", "train_concat", "train_y9",
               "valid_cls", "valid_penult", "valid_concat", "valid_y9",
               "keep_classes", "held_idx"}
check("V8 whitelist exactly as specified",
      set(R.WHITELIST) == expected_wl,
      f"diff={set(R.WHITELIST) ^ expected_wl}")
check("V9 grid == 45 configs", len(R.CONFIGS) == 45, len(R.CONFIGS))

# =====================================================================
# U — synthetic unit-checks
# =====================================================================
log("=== U: synthetic unit-checks ===")

# U1 threshold convention: np.quantile linear interpolation, matches
# Phase-1/2 (np.quantile(..., 0.95))
q = float(np.quantile(np.arange(100.0), 0.95))
check("U1 quantile convention (arange(100), q95 == 94.05)",
      close(q, 94.05), q)
p1 = open(os.path.join(HERE, "p2_phase1.py")).read()
p2 = open(os.path.join(HERE, "p2_phase2.py")).read()
check("U1b Phase-1/2 use np.quantile(..., 0.95)",
      "np.quantile" in p1 and "np.quantile" in p2
      and "0.95" in p1 and "0.95" in p2, "convention match")

# U2 TPR strict-> semantics
t = 10.0
s_u = np.array([t - 1.0, t, t + 1.0, t + 2.0])
check("U2 TPR strict > (boundary excluded)", close(R.tpr_value(s_u, t), 0.5),
      R.tpr_value(s_u, t))
check("U2b TPR all-above == 1.0",
      close(R.tpr_value(np.array([t + 1, t + 2]), t), 1.0))
check("U2c TPR all-below == 0.0",
      close(R.tpr_value(np.array([t - 1, t - 2]), t), 0.0))

# U3 d' hand-computed cases
s_u = np.array([3.0, 4.0, 5.0])
s_k = np.array([0.0, 1.0, 2.0])
expected = 3.0 / np.sqrt(2.0 / 3.0)          # var=2/3 each, pooled
val, rec = R.dprime(s_u, s_k)
check("U3 d' symmetric-var case", close(val, expected, 1e-9) and rec is None,
      f"{val:.9f} vs {expected:.9f}")
s_u = np.array([0.0, 0.0, 6.0])              # mu=2, var=8/3
s_k = np.array([0.0, 0.0, 0.0])              # mu=0, var=0
val, rec = R.dprime(s_u, s_k)
check("U3b d' asymmetric-var case (pooled=2, d'=1)",
      close(val, 1.0, 1e-9) and rec is None, val)
# U3c epsilon handling: zero variance -> 0.0 + affected record
s_u = np.array([2.0, 2.0, 2.0, 2.0])
s_k = np.array([0.0, 0.0, 0.0, 0.0])
val, rec = R.dprime(s_u, s_k)
ok = (val == 0.0 and rec is not None and close(rec["pooled_std"], 0.0)
      and close(rec["mu_U"], 2.0) and close(rec["mu_K"], 0.0))
check("U3c d' zero-variance -> 0.0 + affected record", ok,
      f"val={val} rec={rec}")
s_u = np.array([1.0, 1.0])
s_k = np.array([1.0, 1.0])
val, rec = R.dprime(s_u, s_k)
check("U3d d' identical-constant -> 0.0 + record",
      val == 0.0 and rec is not None,
      f"pooled={rec['pooled_std'] if rec is not None else None}")

# U4 hardest-four tie-break
per_c = [0.99, 0.98, 0.995, 0.97, 0.992, 0.999, 0.985, 0.999]
hard, boundary, tie = R.hardest_four(per_c)
check("U4 hardest-four selection (ascending, no tie)",
      hard == [3, 1, 6, 0] and close(boundary, 0.99) and not tie,
      f"{hard} boundary={boundary} tie={tie}")
per_c = [0.5, 0.6, 0.7, 0.8, 0.8, 0.9, 0.95, 0.99]
hard, boundary, tie = R.hardest_four(per_c)
check("U4b hardest-four tie at boundary -> smaller index wins, tie=True",
      hard == [0, 1, 2, 3] and close(boundary, 0.8) and tie,
      f"{hard} boundary={boundary} tie={tie}")

# U5 agg_C hand-computed
mat = np.ones((45, 9, 8))
mat[0, 0, :] = [0.9, 0.5, 0.7, 0.6, 0.8, 0.4, 0.95, 0.85]
tabC = R.agg_C(mat)
check("U5 agg_C: W=per-fold min, S=mean_f W",
      close(tabC[0]["S"], (0.4 + 8.0) / 9.0)
      and close(tabC[0]["fold_contribs"][0], 0.4),
      f"S={tabC[0]['S']:.6f}")

# ---- scenario C4: all configs = M ((0,0)=0.0, rest 1.0); dpr=ones;
# ---- hard_mask = column 0. Hand-computed expectations:
tpr_s = np.ones((45, 9, 8))
tpr_s[:, 0, 0] = 0.0                  # every config: (fold0,slot0)=0
dpr_s = np.ones((45, 9, 8))
hard_s = np.zeros((9, 8), dtype=bool)
hard_s[:, 0] = True                  # column 0 hard in every fold
keep_synth = [[c for c in R.CLASSES if c != R.CLASSES[f]]
              for f in range(9)]
rc_s = R.real_class_matrix(keep_synth)
prot_s, tables_s = R.rank_protocols(tpr_s, dpr_s, hard_s)
crit_s = R.criteria(prot_s, tpr_s, dpr_s, hard_s, rc_s)
# class of (fold0,slot0): rc_s[0,0] -> keep_synth[0][0] = Donut = idx 1
anom_class = int(rc_s[0, 0])
check("U6 anomaly cell real class == Donut(idx1)", anom_class == 1,
      anom_class)
# A: S = 71/72; C4a = |0.875 - 71/72| = 0.111111; C4b max = 1/72
sA = prot_s["A_CBT"][0]["S"]
check("U6a agg_S(all) == 71/72", close(sA, 71 / 72), sA)
c4a_A = crit_s["A_CBT"]["C4a_max_class_dev"]
c4b_A = crit_s["A_CBT"]["C4b_max"]
check("U6b A C4a == 0.111111 (descriptive)", close(c4a_A, 1 / 9),
      c4a_A)
check("U6c A C4b max == 1/72 (drop anomalous class)",
      close(c4b_A, 1 / 72), c4b_A)
# C: S = 8/9; C4b max = 1/9 (min-operator concentration)
sC = prot_s["C_WCR"][0]["S"]
c4b_C = crit_s["C_WCR"]["C4b_max"]
check("U6d C WCR S == 8/9", close(sC, 8 / 9), sC)
check("U6e C C4b max == 1/9 (min concentration)", close(c4b_C, 1 / 9),
      c4b_C)
# B: S = 8/9 (column-0 cells: 8x1.0 + 1x0.0 over 9 folds).
# C4b: dropping class 0 (owns the 8 hard cells (f>=1,slot0)) leaves
# only the anomalous cell (0,0)=0.0 -> vals=0.0, influence = 8/9.
# Dropping class 1 (owns (0,0)) leaves 8 hard cells of 1.0 -> 1/9.
# Max = 8/9: B's score is extremely class-concentrated here (by
# design: it selects a 4-class subset). Code correct; expectation
# derived from the mechanism.
sB = prot_s["B_HC"][0]["S"]
c4b_B = crit_s["B_HC"]["C4b_max"]
check("U6f B S == 8/9", close(sB, 8 / 9), sB)
check("U6g B C4b max == 8/9 (drop class 0 -> lone anomalous cell)",
      close(c4b_B, 8 / 9), c4b_B)
# C4a identical across A/B/C (degenerate by construction — documented)
check("U6h C4a degenerate across A/B/C (same cell set)",
      close(c4a_A, crit_s["B_HC"]["C4a_max_class_dev"])
      and close(c4a_A, crit_s["C_WCR"]["C4a_max_class_dev"]),
      f"A={c4a_A}")
# D: no anomalies -> C4a 0, C4b 0
check("U6i D flat matrix -> C4a 0, C4b 0",
      crit_s["D_MGN"]["C4a_max_class_dev"] == 0.0
      and crit_s["D_MGN"]["C4b_max"] == 0.0)
# C1 gates on scenario C4: A: 71/72 FAIL; B: 8/9 FAIL; C: 8/9 FAIL
gA = crit_s["A_CBT"]["C1_ceiling_frac_mean"]
gB = crit_s["B_HC"]["C1_ceiling_frac_mean"]
gC = crit_s["C_WCR"]["C1_ceiling_frac_mean"]
check("U6j C1 A == 71/72 FAIL_saturated",
      close(gA, 71 / 72) and crit_s["A_CBT"]["C1_gate"] == "FAIL_saturated",
      gA)
check("U6k C1 B == 8/9 FAIL_saturated",
      close(gB, 8 / 9) and crit_s["B_HC"]["C1_gate"] == "FAIL_saturated",
      gB)
check("U6l C1 C == 8/9 FAIL_saturated",
      close(gC, 8 / 9) and crit_s["C_WCR"]["C1_gate"] == "FAIL_saturated",
      gC)
check("U6m C1 D auto_pass_no_ceiling",
      crit_s["D_MGN"]["C1_gate"] == "auto_pass_no_ceiling")
# frac == 1.0 reported separately: A: 71 cells == 1.0 (0.0 cell excluded)
f1_A = crit_s["A_CBT"]["C1_frac_eq_1.0"]
check("U6n A frac(==1.0) == 71/72", close(f1_A, 71 / 72), f1_A)

# ---- scenario RANK: S-primary vs min-fold tie-break ----
# cfg0 (cls|shared|0.0): fold0 block 0.7, rest 1.0 -> S=0.966667,
#   min-fold=0.7 ; cfg1 (cls|shared|0.1): uniform 0.96 -> S=0.96,
#   min-fold=0.96 ; rest uniform 0.90. Winner must be cfg0 (higher S)
#   DESPITE lower min-fold -> proves S is the primary key.
tpr_r = np.full((45, 9, 8), 0.90)
tpr_r[0, 0, :] = 0.7
tpr_r[0, 1:, :] = 1.0
tpr_r[1] = 0.96
dpr_r = np.ones((45, 9, 8))
prot_r, tables_r = R.rank_protocols(tpr_r, dpr_r, hard_s)
crit_r = R.criteria(prot_r, tpr_r, dpr_r, hard_s, rc_s)
check("U7 ranking: S primary beats min-fold (winner cls|shared|0.0)",
      tables_r["A_CBT"]["_ranking_desc"][0] == "cls|shared|0.0",
      tables_r["A_CBT"]["_ranking_desc"][0])
check("U7b S values as hand-computed",
      close(prot_r["A_CBT"][0]["S"], (64 + 8 * 0.7) / 72)
      and close(prot_r["A_CBT"][1]["S"], 0.96),
      f"{prot_r['A_CBT'][0]['S']:.6f}/{prot_r['A_CBT'][1]['S']:.6f}")
# C1 PASS path: A ceiling frac = 64/72/45 = 0.019753 < 0.5
gA_r = crit_r["A_CBT"]["C1_ceiling_frac_mean"]
check("U7c C1 PASS path (0.019753 < 0.5)",
      close(gA_r, (64 / 72) / 45) and crit_r["A_CBT"]["C1_gate"] == "pass",
      gA_r)

# U8 real-class mapping sanity (keep_synth mirrors real structure)
rc_expect = np.array([[R.CLASSES.index(k) for k in kf]
                      for kf in keep_synth])
check("U8 real_class_matrix matches construction",
      bool((rc_s == rc_expect).all()), "9x8")

# =====================================================================
# S — source scan (AST)
# =====================================================================
log("=== S: source scan (AST) ===")
src_path = os.path.abspath(R.__file__)
src = open(src_path).read()
tree = ast.parse(src)

# docstring node ids (excluded from string-constant scan)
doc_ids = set()
for node in ast.walk(tree):
    if isinstance(node, (ast.Module, ast.ClassDef,
                         ast.FunctionDef, ast.AsyncFunctionDef)):
        body = getattr(node, "body", None)
        if body and isinstance(body[0], ast.Expr) \
                and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            doc_ids.add(id(body[0].value))
str_consts = [n.value for n in ast.walk(tree)
              if isinstance(n, ast.Constant) and isinstance(n.value, str)
              and id(n) not in doc_ids]

# S1 no .files enumeration
files_attrs = [n for n in ast.walk(tree)
               if isinstance(n, ast.Attribute) and n.attr == "files"]
check("S1 no NpzFile .files enumeration", len(files_attrs) == 0,
      len(files_attrs))

# S2 no test DATA key names outside docstrings (provenance fields
# like "test_used" are legitimate; only npz test-array names are not)
import re  # noqa: E402
test_key_re = re.compile(r"test_(cls|penult|concat|y9|label|score|feat)")
bad = [s for s in str_consts if test_key_re.search(s)]
check("S2 no test data-key string constants outside docstrings",
      len(bad) == 0, bad[:3])

# S3 exactly two np.load call sites (loader + guarded keep reader)
np_loads = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute) and n.func.attr == "load"
            and isinstance(n.func.value, ast.Name) and n.func.value.id == "np"]
check("S3 exactly 2 np.load sites", len(np_loads) == 2, len(np_loads))

# S4 string-literal subscripts on np.load results are whitelisted
npz_vars = set()
for n in ast.walk(tree):
    if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) \
            and isinstance(n.value.func, ast.Attribute) \
            and n.value.func.attr == "load" \
            and isinstance(n.value.func.value, ast.Name) \
            and n.value.func.value.id == "np":
        for t in n.targets:
            if isinstance(t, ast.Name):
                npz_vars.add(t.id)
bad_sub = []
for n in ast.walk(tree):
    if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) \
            and n.value.id in npz_vars \
            and isinstance(n.slice, ast.Constant) \
            and isinstance(n.slice.value, str):
        if n.slice.value not in R.WHITELIST:
            bad_sub.append(n.slice.value)
check("S4 npz literal-key subscripts all whitelisted",
      len(bad_sub) == 0, f"npz vars={npz_vars} bad={bad_sub}")

# S5 no model-loading / Phase-2 loader calls; .load allowed only on
# np (feature cache) and json (frozen snapshot / valid artifacts)
banned_attrs = {"build_model_from_ckpt", "load_fold", "load_state_dict"}
safe_load_mods = {"np", "json"}
bad_calls = []
for n in ast.walk(tree):
    if isinstance(n, ast.Call):
        f = n.func
        if isinstance(f, ast.Attribute):
            if f.attr in banned_attrs:
                bad_calls.append(f.attr)
            if f.attr == "load" and not (
                    isinstance(f.value, ast.Name)
                    and f.value.id in safe_load_mods):
                bad_calls.append("*.load")
check("S5 no model-loading or Phase-2 load_fold calls "
      "(.load restricted to np/json)",
      len(bad_calls) == 0, bad_calls)

# S6 imports: no research_models / research_eval direct import
bad_imports = []
for n in ast.walk(tree):
    if isinstance(n, ast.Import):
        bad_imports += [a.name for a in n.names
                       if "research_models" in a.name
                       or "research_eval" in a.name]
    if isinstance(n, ast.ImportFrom) and n.module \
            and ("research_models" in n.module or "research_eval" in n.module):
        bad_imports.append(n.module)
check("S6 no direct research_models/research_eval import",
      len(bad_imports) == 0, bad_imports)

# S7 only the four approved protocols; no BND
prot_names = {"A_CBT", "B_HC", "C_WCR", "D_MGN"}
present = prot_names & set(str_consts)
check("S7 four approved protocols present in code", present == prot_names,
      sorted(present))
check("S7b no BND/E protocol string in code",
      not any("BND" in s for s in str_consts), "E excluded")

# S8 frozen constants literal in source (cross-check V section)
check("S8 spec constants in source",
      "CEIL_TPR = 0.999" in src and "D_EPS = 1e-8" in src
      and "Q_VALID = 0.95" in src and "C1_GATE = 0.50" in src
      and "N_HARD = 4" in src, "literal scan")

# =====================================================================
# D — data-access dry-run (9 folds through the whitelist loader)
# =====================================================================
log("=== D: data-access dry-run ===")
R.ACCESS_LOG.clear()
dry = {}
load_err = ""
try:
    for held in R.CLASSES:
        dry[held] = R.load_fold_whitelisted(held)
except Exception as e:                      # noqa: BLE001
    load_err = f"{type(e).__name__}: {e}"
check("D1 all 9 folds load through guard", load_err == ""
      and len(dry) == 9, load_err or "9 folds")

keys_logged = [k for _h, k in R.ACCESS_LOG]
check("D2 ACCESS_LOG subset of whitelist",
      set(keys_logged) <= set(R.WHITELIST),
      f"{len(set(keys_logged))} distinct keys")
check("D3 zero test_* reads logged",
      not any(k.startswith("test") for k in keys_logged), "0 test reads")
check("D4 read count == 90 (10 keys x 9 folds)",
      len(R.ACCESS_LOG) == 90, len(R.ACCESS_LOG))

shape_ok, nan_ok, label_ok = True, True, True
detail = []


def torch_isfinite(arr):
    return bool(np.isfinite(arr.numpy()).all())


for held in R.CLASSES:
    fd = dry.get(held)
    if fd is None:
        shape_ok = nan_ok = label_ok = False
        continue
    keep = fd["keep"]
    if len(keep) != 8 or R.CLASSES[fd["held_idx"]] in keep:
        shape_ok = False
        detail.append(f"{held}: keep/held inconsistent")
    if len(fd["va_y"]) != 624:
        shape_ok = False
        detail.append(f"{held}: valid known n={len(fd['va_y'])} != 624")
    n_tr = len(fd["tr_y"])
    if not (4000 < n_tr < 5300):
        shape_ok = False
        detail.append(f"{held}: train known n={n_tr} out of range")
    for r in R.REPS2:
        for split, expect_d in (("train", R.DIM[r]), ("valid", R.DIM[r])):
            arr = fd["feats"][f"{split}_{r}"]
            if arr.shape[1] != expect_d:
                shape_ok = False
                detail.append(f"{held}/{split}/{r}: dim {arr.shape[1]}")
            if not torch_isfinite(arr):
                nan_ok = False
                detail.append(f"{held}/{split}/{r}: non-finite")
    for y in (fd["tr_y"], fd["va_y"]):
        if not ((y >= 0) & (y <= 7)).all():
            label_ok = False
            detail.append(f"{held}: label out of 0..7")
check("D5 shapes/keep/labels consistent", shape_ok and label_ok,
      "; ".join(detail) or "valid=624, train 4000-5300, dims ok")
check("D6 no NaN/Inf in loaded features", nan_ok)

# =====================================================================
# F — hardness freeze verification
# =====================================================================
log("=== F: hardness freeze verification ===")
frozen_path = os.path.abspath(R.FROZEN_PATH)
check("F1 snapshot exists (run --freeze-only first)",
      os.path.exists(frozen_path), frozen_path)
if os.path.exists(frozen_path):
    snap = json.load(open(frozen_path))
    art = os.path.abspath(R.ANCHOR_ARTIFACT)
    sha = hashlib.sha256(open(art, "rb").read()).hexdigest()
    check("F2 artifact sha256 matches snapshot",
          snap["artifact_sha256"] == sha, sha[:16])
    ok_table = True
    for held in R.CLASSES:
        t = snap["per_fold"].get(held)
        if t is None or len(t["per_c_by_remap"]) != 8 \
                or len(t["hard_remap_indices"]) != 4 \
                or len(set(t["hard_remap_indices"])) != 4 \
                or not set(t["hard_classes"]) <= set(t["keep_classes"]) \
                or "tie_at_boundary" not in t:
            ok_table = False
    check("F3 per-fold tables complete (9 x 8 per_c, 4 hard)", ok_table)
    re_snap = R.derive_hardness()
    same = re_snap["artifact_sha256"] == snap["artifact_sha256"] and all(
        re_snap["per_fold"][h]["hard_remap_indices"]
        == snap["per_fold"][h]["hard_remap_indices"] for h in R.CLASSES)
    check("F4 re-derivation idempotent", same, "hardness stable")
    log("frozen hardest-four per fold:")
    for held in R.CLASSES:
        t = snap["per_fold"][held]
        log(f"  [{held}] {t['hard_classes']} boundary={t['boundary_value']}"
            f" tie={t['tie_at_boundary']}")

# =====================================================================
# verdict
# =====================================================================
n_pass = sum(1 for c in CHECKS if c["ok"])
n_fail = sum(1 for c in CHECKS if not c["ok"])
verdict = "PASS" if n_fail == 0 else "FAIL"
log(f"=== VERDICT: {verdict} ({n_pass} PASS / {n_fail} FAIL) ===")
log("experiment must NOT run until this verdict is PASS and the user "
    "confirms")

out = {"verdict": verdict, "n_pass": n_pass, "n_fail": n_fail,
       "checks": CHECKS,
       "note": "pre-run audit; experiment execution requires user "
               "confirmation after this report"}
with open(OUT_JSON, "w") as f:
    json.dump(out, f, indent=2)
log(f"saved {OUT_JSON}")
sys.exit(0 if n_fail == 0 else 1)