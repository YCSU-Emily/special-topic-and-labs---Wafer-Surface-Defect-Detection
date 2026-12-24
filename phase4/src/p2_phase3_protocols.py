#!/usr/bin/env python
"""Phase 4 P2 Phase 3: OOD Selection Protocol Validation (core A-D).

FROZEN SPEC v2 (approved 2026-12-24; do not modify after run start).
Design document: phase4/reports/p2_phase3_protocol_design_zh_TW.md §2-§3
+ §9 revision v2. This docstring is the operative specification.

SCOPE (approved): A CBT, B HC, C WCR, D MGN over the existing 45-config
grid. E (BND) is EXCLUDED this round and must not be added.

PROTOCOLS (per fold f, config g=(rep,cov,lambda), pseudo-task (f,c):
bank = known train minus class c (7 classes); fit via the Phase-2 code
path imported verbatim; threshold tau = q95 of KNOWN valid scores of
the same task; unknown = valid samples of class c):

  base quantities (computed once per (g,f,c), shared by A/B/C):
    TPR_{f,c}(g)  = mean( s_unknown > tau )            [frozen]
    d'_{f,c}(g)   = (mu_U - mu_K) / sqrt((var_U+var_K)/2)
                    variances population (ddof=0) [frozen];
                    if pooled_std < D_EPS: d' := 0.0 AND the cell is
                    recorded in the affected-cells list with
                    (fold, config, class, pooled_std, mu_U, mu_K)
                    [frozen spec item 2]
  A CBT : S_A(g) = mean of all 72 TPR cells (8 pseudo-class slots x
          9 folds, equal weight per slot by construction)
  B HC  : H_f = 4 hardest pseudo-slots per fold, frozen BEFORE the
          run from anchor cls|shared|0.0 valid artifact (see below);
          S_B(g) = mean of the 36 TPR cells with slot in H_f
  C WCR : W(g,f) = min_c TPR_{f,c}(g); S_C(g) = mean_f W(g,f);
          the FULL fold x pseudo-class TPR matrix is persisted raw
          [frozen spec item 3]
  D MGN : S_D(g) = mean of all 72 d' cells

RANKING (per protocol): primary key = S_P(g) descending; tie-breakers
  (canonical, in order): min-fold contribution (higher first) — A:
  fold-mean TPR, B: fold-mean hard TPR, C: min_f W(g,f), D: fold-
  mean d'; then lambda ascending, then shared > class_wise >
  global, then cls > penult > concat. Rankings are protocol-internal
  diagnostics, NOT deployment selections.

HARDNESS FREEZE (B) [frozen spec item 4]: anchor = cls|shared|0.0;
source artifact = results/p2_phase2_selection.json (valid-only,
read-only); ranking basis = detail_per_fold[held]["cls|shared|0.0"]
["per_c"] (8 pseudo-class AUROCs, indexed by keep_classes order);
hardest four = 4 lowest per_c, ties broken by smaller remapped index.
Snapshot results/p2_phase3_frozen_hardness.json records anchor,
artifact sha256, per-fold ranking table, selected names, tie notes.
The runner re-derives and asserts equality with the snapshot
(idempotent); mismatch aborts.

COMPARISON CRITERIA (predefined, lexicographic; NOT config selection):
  C1 saturation gate — measured on each protocol's OWN decision-
     relevant units: ceiling-cell := TPR >= CEIL_TPR (0.999, frozen
     spec item 1). A: fraction of its 72 cells; B: fraction of its
     36 hard cells; C: fraction of its 9 W values; each averaged
     over 45 configs; mean > 0.50 -> "FAIL_saturated", excluded from
     recommendation (still reported). TPR == 1.0 fraction reported
     separately [frozen]. D has no ceiling -> gate auto-pass, d'
     distribution reported instead.
  C2 discrimination (primary): std of S_P(g) over 45 configs
     (population std, ddof=0) -- higher better.
  C3 fold stability: per-config std (ddof=0) of the 9 fold
     contributions, averaged over configs -- lower better.
     Fold contributions: A fold-mean TPR, B fold-mean hard TPR,
     C W(g,f), D fold-mean d'.
  C4 class balance (revision v2 operational definition, by REAL
     class: pseudo slot c of fold f maps to real class keep_f[c]):
     C4a descriptive: max over real classes |m_C - m_bar|, m_C =
     mean cell value over all (configs, folds, slots) with real
     class C, m_bar = grand mean. NOTE: degenerate for protocols
     sharing the same cell set (A/C/D identical); reported
     descriptively only.
     C4b discriminating (used in ranking): drop-class sensitivity.
     For each real class C*: exclude every cell whose real class
     is C* (for B: only hard cells of C*), recompute S_P for all
     45 configs; influence_C* = mean over configs |S_P^excl(g) -
     S_P(g)|; C4b = max over real classes -- lower better. For C
     the exclusion removes C* from the per-fold min.
  Recommendation: among protocols passing C1, rank by C2 desc,
  then C3 asc, then C4b asc.

ISOLATION (structural):
  - Key-whitelist loader: only {train_*, valid_*, train_y9,
    valid_y9, keep_classes, held_idx} may be read from p2_feats npz;
    no z.files enumeration; every read logged to ACCESS_LOG and
    persisted. test_* keys are NEVER loaded or accessed.
  - No test scoring path exists in this file (source-scanned by the
    pre-run audit).
  - Existing artifacts (Phase 1-3, Phase 2 results) read-only.
  - Established test numbers appear nowhere in computation.
  - No deployment config selection; no new test evaluation.
  - Protocol scores are NOT to be interpreted as evidence of true
    OOD generalization (frozen caveat).

Outputs: results/p2_phase3_protocols_results.json (selection tables,
frozen hardness echo, C1-C4, comparison, pairwise kendall, affected
d' cells, provenance) and results/p2_phase3_protocols_cells.npz
(raw per-cell matrices: tpr/dprime/thr (45,9,8), known/unknown
counts, hard_mask). Runtime < 5 min (feature-cache reuse, no
training).
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "..", "..", "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import common          # noqa: E402
import p2_phase2 as P2  # noqa: E402  (formula code path, verbatim)
from p2_select import remap_excluding  # noqa: E402

# ---------------- frozen constants (spec v2) ----------------
CLASSES = list(P2.CLASSES)          # 9 real classes
CONFIGS = list(P2.CONFIGS)          # 45 configs (rep, cov, lambda)
REPS2 = P2.REPS2
VARIANTS = P2.VARIANTS
LAMS = P2.LAMS
DIM = P2.DIM
COV_RANK = P2.COV_RANK
REP_RANK = P2.REP_RANK
CEIL_TPR = 0.999        # frozen: ceiling-cell := TPR >= 0.999
D_EPS = 1e-8            # frozen: pooled-std floor for d'
Q_VALID = 0.95          # threshold quantile (Phase-1/2 convention)
ANCHOR_KEY = "cls|shared|0.0"
ANCHOR_ARTIFACT = os.path.join(HERE, "..", "results",
                               "p2_phase2_selection.json")
FROZEN_PATH = os.path.join(HERE, "..", "results",
                           "p2_phase3_frozen_hardness.json")
RESULTS_PATH = os.path.join(HERE, "..", "results",
                            "p2_phase3_protocols_results.json")
CELLS_PATH = os.path.join(HERE, "..", "results",
                          "p2_phase3_protocols_cells.npz")
N_HARD = 4
C1_GATE = 0.50

WHITELIST = {"train_cls", "train_penult", "train_concat",
             "train_y9", "valid_cls", "valid_penult", "valid_concat",
             "valid_y9", "keep_classes", "held_idx"}
ACCESS_LOG = []          # (held, key) — persisted for audit


def log(msg):
    print(f"[p2p3] {msg}", flush=True)


def cfg_key(cfg):
    return f"{cfg[0]}|{cfg[1]}|{cfg[2]}"


# ---------------- data access (whitelist only) ----------------
def _npz_path(held):
    return os.path.join(HERE, "..", "results", f"p2_feats_{held}.npz")


def load_fold_whitelisted(held):
    """Load ONE fold through the key-whitelist guard.

    Never enumerates z.files; never touches test_* keys. Every read
    is logged. Known-class masks reproduce the Phase-2 protocol
    exactly (train: y9 != held; valid: y9 != held).
    """
    z = np.load(_npz_path(held))

    def get(k):
        assert k in WHITELIST, f"non-whitelisted key: {k}"
        assert not k.startswith("test"), f"test key access blocked: {k}"
        ACCESS_LOG.append((held, k))
        return z[k]

    keep = [str(s) for s in get("keep_classes")]
    held_idx = int(get("held_idx"))
    tr_y9 = get("train_y9")
    va_y9 = get("valid_y9")
    tr_mask = tr_y9 != held_idx
    va_mask = va_y9 != held_idx
    tr_y = np.array([keep.index(CLASSES[i]) for i in tr_y9[tr_mask]])
    va_y = np.array([keep.index(CLASSES[i]) for i in va_y9[va_mask]])
    feats = {}
    for split, mask in (("train", tr_mask), ("valid", va_mask)):
        for r in REPS2:
            arr = torch.as_tensor(get(f"{split}_{r}"),
                                  dtype=torch.float32)
            feats[f"{split}_{r}"] = arr[mask]
    return {"keep": keep, "held_idx": held_idx, "tr_y": tr_y,
            "va_y": va_y, "feats": feats}


def guarded_keep_classes(held):
    """Read ONLY keep_classes through the same guard (used by the
    hardness freeze; logged like every other npz read)."""
    z = np.load(_npz_path(held))
    ACCESS_LOG.append((held, "keep_classes"))
    return [str(s) for s in z["keep_classes"]]


# ---------------- base quantities ----------------
def tpr_value(s_u, thr):
    """TPR@FPR5 cell: fraction of unknown scores STRICTLY above tau
    (threshold semantics identical to Phase-1/2: tau = q95 of known
    valid scores; unknown flagged when score > tau)."""
    return float((s_u > thr).mean())


def dprime(s_u, s_k):
    """d' cell with frozen epsilon handling.

    d' = (mu_U - mu_K) / pooled_std, pooled_std = sqrt((var_U +
    var_K)/2), variances population (ddof=0). If pooled_std <
    D_EPS: value 0.0 (conservative zero separation) and an affected
    record (pooled_std, mu_U, mu_K) is returned for the log
    [frozen spec item 2].
    """
    mu_u, mu_k = float(s_u.mean()), float(s_k.mean())
    var_u = float(s_u.var())
    var_k = float(s_k.var())
    pooled = float(np.sqrt((var_u + var_k) / 2.0))
    if pooled < D_EPS:
        rec: dict = {"pooled_std": pooled, "mu_U": mu_u, "mu_K": mu_k}
        return 0.0, rec
    return (mu_u - mu_k) / pooled, None


def hardest_four(per_c):
    """Hardest-N-HARD pseudo-slot selection: ascending per_c, ties
    broken by smaller remapped index. Returns (indices, boundary,
    tie_at_boundary)."""
    order = sorted(range(len(per_c)), key=lambda i: (per_c[i], i))
    hard = order[:N_HARD]
    boundary = per_c[order[N_HARD - 1]]
    tie = any(per_c[i] == boundary for i in order[N_HARD:])
    return hard, float(boundary), tie


def compute_fold_cells(fd):
    """All (config, pseudo-slot) TPR / d' / threshold cells for one
    fold. Returns (tpr (45,8), dprime (45,8), thr (45,8),
    n_unk (8,), n_kwn (8,), affected list)."""
    keep = fd["keep"]
    ytr, va_y = fd["tr_y"], fd["va_y"]
    tpr = np.full((len(CONFIGS), 8), np.nan)
    dpr = np.full((len(CONFIGS), 8), np.nan)
    thr = np.full((len(CONFIGS), 8), np.nan)
    affected = []
    n_unk = np.array([int((va_y == c).sum()) for c in range(8)])
    n_kwn = np.array([int((va_y != c).sum()) for c in range(8)])
    for ri, r in enumerate(REPS2):
        Xtr = fd["feats"][f"train_{r}"]
        Xva = fd["feats"][f"valid_{r}"]
        D = DIM[r]
        for vi, v in enumerate(VARIANTS):
            # base fits per pseudo-held class (7-class banks) —
            # Phase-2 pass-1 call pattern, verbatim
            bases = []
            for c in range(8):
                bmask = ytr != c
                bases.append(P2.fit_cov_base(
                    Xtr[bmask], remap_excluding(ytr[bmask], c), 7, v))
            for li, lam in enumerate(LAMS):
                gi = ri * len(VARIANTS) * len(LAMS) \
                    + vi * len(LAMS) + li
                assert cfg_key(CONFIGS[gi]) == f"{r}|{v}|{lam}"
                for c in range(8):
                    means, Sigs = bases[c]
                    Pinv, _st, _Sl = P2.shrink_inv_stats(Sigs, lam, D)
                    s = P2.maha_scores_v(Xva, means, Pinv).numpy()
                    unk = va_y == c
                    s_u, s_k = s[unk], s[~unk]
                    t = float(np.quantile(s_k, Q_VALID))
                    thr[gi, c] = t
                    tpr[gi, c] = tpr_value(s_u, t)
                    d_val, aff_rec = dprime(s_u, s_k)
                    dpr[gi, c] = d_val
                    if aff_rec is not None:
                        aff_rec["held"] = None
                        aff_rec["cfg"] = cfg_key(CONFIGS[gi])
                        aff_rec["real_class"] = keep[c]
                        affected.append(aff_rec)
    assert not np.isnan(tpr).any() and not np.isnan(dpr).any()
    return tpr, dpr, thr, n_unk, n_kwn, affected


# ---------------- hardness freeze (B) ----------------
def derive_hardness():
    """Derive H_f from the anchor valid artifact (read-only).

    Ranking basis: per_c AUROC ascending; ties -> smaller remapped
    index. Every npz read here is logged (guarded_keep_classes).
    """
    with open(ANCHOR_ARTIFACT) as f:
        raw = f.read()
    sel = json.loads(raw)
    sha = hashlib.sha256(raw.encode()).hexdigest()
    detail = sel["detail_per_fold"]
    table = {}
    for held in CLASSES:
        per_c = [float(x) for x in detail[held][ANCHOR_KEY]["per_c"]]
        keep = guarded_keep_classes(held)
        hard, boundary, tie = hardest_four(per_c)
        table[held] = {
            "per_c_by_remap": [round(x, 6) for x in per_c],
            "keep_classes": keep,
            "ranking_basis": "per_c AUROC ascending, ties by smaller "
                             "remapped index",
            "hard_remap_indices": hard,
            "hard_classes": [keep[i] for i in hard],
            "boundary_value": round(float(boundary), 6),
            "tie_at_boundary": tie,
        }
    return {
        "anchor_config": ANCHOR_KEY,
        "artifact": os.path.normpath(ANCHOR_ARTIFACT),
        "artifact_sha256": sha,
        "n_hard_per_fold": N_HARD,
        "frozen": True,
        "per_fold": table,
    }


def freeze_hardness():
    snap = derive_hardness()
    with open(FROZEN_PATH, "w") as f:
        json.dump(snap, f, indent=2)
    log(f"frozen hardness snapshot -> {FROZEN_PATH}")
    for held in CLASSES:
        t = snap["per_fold"][held]
        log(f"  [{held}] hard={t['hard_classes']} "
            f"boundary={t['boundary_value']} tie={t['tie_at_boundary']}")
    return snap


def assert_hardness_matches_snapshot():
    snap = derive_hardness()
    with open(FROZEN_PATH) as f:
        old = json.load(f)
    assert old["artifact_sha256"] == snap["artifact_sha256"], \
        "anchor artifact changed since freeze"
    for held in CLASSES:
        assert old["per_fold"][held]["hard_remap_indices"] == \
            snap["per_fold"][held]["hard_remap_indices"], \
            f"hardness drift at {held}"
    log("hardness freeze verified (re-derived == snapshot)")


# ---------------- aggregation ----------------
def agg_S(mat, hard_mask):
    """S_P per config. mat (45,9,8) cell values; hard_mask (9,8)
    bool or None. Returns {gi: (S, fold_contribs)}."""
    out = {}
    for gi in range(len(CONFIGS)):
        cells = mat[gi]                              # (9,8)
        if hard_mask is None:
            s = float(cells.mean())
            fc = [float(cells[f].mean()) for f in range(9)]
        else:
            s = float(cells[hard_mask].mean())
            fc = [float(cells[f][hard_mask[f]].mean()) for f in range(9)]
        out[gi] = {"S": s, "fold_contribs": fc}
    return out


def agg_C(mat):
    """WCR: W(g,f)=min_c TPR; S=mean_f W."""
    out = {}
    for gi in range(len(CONFIGS)):
        w = mat[gi].min(axis=1)                     # (9,)
        out[gi] = {"S": float(w.mean()),
                   "fold_contribs": [float(x) for x in w]}
    return out


def rank_protocols(tpr, dpr, hard_mask):
    """Per-protocol selection tables + tie-broken rankings."""
    prot = {"A_CBT": agg_S(tpr, None),
            "B_HC": agg_S(tpr, hard_mask),
            "C_WCR": agg_C(tpr),
            "D_MGN": agg_S(dpr, None)}
    tables = {}
    for name, tab in prot.items():
        # ranking: primary = S_P descending; tie-breakers (canonical,
        # in order): min-fold contribution (higher first), lambda
        # ascending, shared > class_wise > global, cls > penult >
        # concat. (NOT a deployment selection — protocol-internal.)
        order = sorted(
            range(len(CONFIGS)),
            key=lambda gi: (-tab[gi]["S"],
                            -min(tab[gi]["fold_contribs"]),
                            CONFIGS[gi][2], COV_RANK[CONFIGS[gi][1]],
                            REP_RANK[CONFIGS[gi][0]]))
        tables[name] = {
            cfg_key(CONFIGS[gi]): {
                "S": round(tab[gi]["S"], 6),
                "fold_contribs": [round(x, 6)
                                  for x in tab[gi]["fold_contribs"]],
                "min_fold": round(min(tab[gi]["fold_contribs"]), 6),
            } for gi in range(len(CONFIGS))}
        tables[name]["_ranking_desc"] = [
            cfg_key(CONFIGS[gi]) for gi in order]
    return prot, tables


# ---------------- comparison criteria ----------------
def real_class_matrix(keep_all):
    """rc[f, c] = real-class index (0..8) of pseudo slot c in fold f."""
    return np.array([[CLASSES.index(k) for k in kf] for kf in keep_all])


def criteria(prot, tpr, dpr, hard_mask, rc):
    out = {}
    n_cfg = len(CONFIGS)
    for name in ("A_CBT", "B_HC", "C_WCR", "D_MGN"):
        tab = prot[name]
        S = np.array([tab[gi]["S"] for gi in range(n_cfg)])
        fc_std = np.array([float(np.std(tab[gi]["fold_contribs"]))
                           for gi in range(n_cfg)])
        e: dict = {"C2_std_of_S": round(float(S.std()), 6),
                   "C3_mean_fold_std": round(float(fc_std.mean()), 6)}
        # ---- C1 on the protocol's own decision-relevant units ----
        if name == "D_MGN":
            e["C1_gate"] = "auto_pass_no_ceiling"
            e["C1_note"] = ("d' has no ceiling; distribution reported "
                            "instead of ceiling fraction")
            e["dprime_distribution"] = {
                "min": round(float(dpr.min()), 4),
                "median": round(float(np.median(dpr)), 4),
                "max": round(float(dpr.max()), 4)}
        else:
            if name == "A_CBT":
                units = [(tpr[gi] >= CEIL_TPR).mean()
                         for gi in range(n_cfg)]
                ones = [(tpr[gi] >= 1.0).mean() for gi in range(n_cfg)]
            elif name == "B_HC":
                units = [float((tpr[gi][hard_mask] >= CEIL_TPR).mean())
                         for gi in range(n_cfg)]
                ones = [float((tpr[gi][hard_mask] >= 1.0).mean())
                        for gi in range(n_cfg)]
            else:  # C_WCR: W values are the units
                W = tpr.min(axis=2)                 # (45,9)
                units = [(W[gi] >= CEIL_TPR).mean() for gi in range(n_cfg)]
                ones = [(W[gi] >= 1.0).mean() for gi in range(n_cfg)]
            ceil_frac = float(np.mean(units))
            e["C1_ceiling_frac_mean"] = round(ceil_frac, 6)
            e["C1_frac_eq_1.0"] = round(float(np.mean(ones)), 6)
            e["C1_gate"] = ("FAIL_saturated" if ceil_frac > C1_GATE
                            else "pass")
        # ---- C4a descriptive: real-class mean deviation ----
        mat = dpr if name == "D_MGN" else tpr
        grand = float(mat.mean())
        devs = []
        for C in range(9):
            m = mat[:, rc == C]
            devs.append(abs(float(m.mean()) - grand))
        e["C4a_max_class_dev"] = round(float(max(devs)), 6)
        out[name] = e
    # ---- C4b drop-class sensitivity (by REAL class) ----
    for name in ("A_CBT", "B_HC", "C_WCR", "D_MGN"):
        mat = dpr if name == "D_MGN" else tpr
        base_S = np.array([prot[name][gi]["S"]
                           for gi in range(n_cfg)])
        infs = []
        for C in range(9):
            ex = (rc == C)                           # (9,8) cells of C
            if name == "C_WCR":
                tmp = np.where(ex, np.inf, mat)      # remove C from min
                vals = np.array([float(tmp[gi].min(axis=1).mean())
                                for gi in range(n_cfg)])
            else:
                hm = np.ones((9, 8), dtype=bool) if name != "B_HC" \
                    else hard_mask.copy()
                hm &= ~ex
                if hm.sum() == 0:
                    infs.append({"real_class": CLASSES[C],
                                 "influence": 0.0, "n_cells": 0,
                                 "note": "no cells for this class"})
                    continue
                vals = np.array([float(mat[gi][hm].mean())
                                 for gi in range(n_cfg)])
            infl = float(np.mean(np.abs(vals - base_S)))
            infs.append({"real_class": CLASSES[C],
                         "influence": round(infl, 6)})
        out[name]["C4b_drop_class"] = sorted(
            infs, key=lambda d: -d["influence"])
        out[name]["C4b_max"] = max(d["influence"] for d in infs)
    return out


# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze-only", action="store_true",
                    help="derive + write hardness snapshot, exit")
    args = ap.parse_args()
    if args.freeze_only:
        freeze_hardness()
        return
    common.set_seed(42)
    log(f"env: torch={torch.__version__} cuda={torch.version.cuda} "
        f"gpu={torch.cuda.get_device_name(0)} seed=42 "
        f"scoring=CPU float32 (Phase-1/2 path)")
    assert len(CONFIGS) == 45
    assert_hardness_matches_snapshot()
    t0 = time.time()

    # ---- pass: base quantities over 9 folds ----
    tpr_all = np.full((45, 9, 8), np.nan)
    dpr_all = np.full((45, 9, 8), np.nan)
    thr_all = np.full((45, 9, 8), np.nan)
    n_unk_all, n_kwn_all, keep_all = [], [], []
    affected_all = []
    for fi, held in enumerate(CLASSES):
        t1 = time.time()
        fd = load_fold_whitelisted(held)
        keep_all.append(fd["keep"])
        tpr, dpr, thr, n_unk, n_kwn, aff = compute_fold_cells(fd)
        for a in aff:
            a["held"] = held
        affected_all.extend(aff)
        tpr_all[:, fi, :], dpr_all[:, fi, :], thr_all[:, fi, :] = \
            tpr, dpr, thr
        n_unk_all.append(n_unk)
        n_kwn_all.append(n_kwn)
        log(f"[{held}] cells done ({(time.time()-t1)/60:.1f} min) | "
            f"TPR mean={tpr.mean():.4f} d' mean={dpr.mean():.3f}")

    # ---- hardness mask (9,8): True = slot enters B ----
    with open(FROZEN_PATH) as f:
        snap = json.load(f)
    hard_mask = np.zeros((9, 8), dtype=bool)
    for fi, held in enumerate(CLASSES):
        for i in snap["per_fold"][held]["hard_remap_indices"]:
            hard_mask[fi, i] = True

    rc = real_class_matrix(keep_all)
    prot, tables = rank_protocols(tpr_all, dpr_all, hard_mask)
    crit = criteria(prot, tpr_all, dpr_all, hard_mask, rc)

    # ---- recommendation (lexicographic; NOT config selection) ----
    passing = [n for n in ("A_CBT", "B_HC", "C_WCR", "D_MGN")
               if not str(crit[n]["C1_gate"]).startswith("FAIL")]
    rec_order = sorted(
        passing,
        key=lambda n: (-crit[n]["C2_std_of_S"],
                       crit[n]["C3_mean_fold_std"],
                       crit[n]["C4b_max"]))
    log("C1 gates: " + ", ".join(
        f"{n}={crit[n]['C1_gate']}" for n in crit))
    log("recommendation order (most credible first): "
        + " > ".join(rec_order))

    # ---- pairwise agreement (kendall tau of S across configs) ----
    from scipy.stats import kendalltau
    names = ("A_CBT", "B_HC", "C_WCR", "D_MGN")
    S = {n: np.array([prot[n][gi]["S"] for gi in range(45)])
         for n in names}
    pairwise = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            tau, p = kendalltau(S[a], S[b])
            pairwise[f"{a}__{b}"] = {"kendall_tau": round(float(tau), 4),
                                     "p": round(float(p), 4)}

    # ---- persist raw matrices (frozen spec item 3) ----
    np.savez(CELLS_PATH, tpr=tpr_all, dprime=dpr_all, thr=thr_all,
             n_unknown=np.array(n_unk_all),
             n_known=np.array(n_kwn_all), hard_mask=hard_mask,
             real_class_idx=rc)
    log(f"raw matrices saved -> {CELLS_PATH}")

    env = {"torch": torch.__version__, "cuda": torch.version.cuda,
           "gpu": torch.cuda.get_device_name(0), "seed": 42,
           "python": sys.version.split()[0]}
    result = {
        "spec": "frozen v2 (approved 2026-12-24); E excluded",
        "frozen_constants": {
            "CEIL_TPR": CEIL_TPR, "D_EPS": D_EPS, "Q_VALID": Q_VALID,
            "C1_GATE": C1_GATE, "N_HARD": N_HARD,
            "variance_convention": "population ddof=0"},
        "hardness_freeze": snap,
        "access_log_keys": sorted({k for _h, k in ACCESS_LOG}),
        "access_log_n_reads": len(ACCESS_LOG),
        "selection_tables": tables,
        "criteria": crit,
        "recommendation_order_not_deployment": rec_order,
        "pairwise_agreement": pairwise,
        "dprime_affected_cells": affected_all,
        "n_dprime_affected": len(affected_all),
        "environment": env,
        "runtime_min": round((time.time() - t0) / 60, 2),
        "caveat": "valid-only protocol scores are NOT evidence of "
                  "true OOD generalization (frozen)",
        "test_used": False,
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(result, f, indent=2)
    log(f"results saved -> {RESULTS_PATH}")
    log(f"total {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()