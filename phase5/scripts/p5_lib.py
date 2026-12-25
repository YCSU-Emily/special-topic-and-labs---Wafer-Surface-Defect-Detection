#!/usr/bin/env python
"""p5_lib.py — Phase 5 shared infrastructure (FINAL RESEARCH VALIDATION).

Evidence discipline (per read-only-asset-audit skill, evidence-package
variant):
  - every number is either recomputed from a raw artifact by a script or
    quoted from a NAMED source file; hand-typed numbers are forbidden;
  - every cited path is FULL tree-relative (repo-root relative);
  - evidence-status vocabulary: MEASURED / DERIVED / QUOTED /
    NOT_VERIFIED / NOT_AVAILABLE / NOT_EXECUTED / NOT_SUPPORTED;
  - P1–P3 artifacts are READ-ONLY; P5 writes only under phase5/.
"""
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone, timedelta

ROOT = "/home/emily/Wafer_Defect_Project/project"
P5 = os.path.join(ROOT, "phase5")
DIRS = {
    "scripts": os.path.join(P5, "scripts"),
    "results": os.path.join(P5, "results"),
    "tables": os.path.join(P5, "results", "final_tables"),
    "figs": os.path.join(P5, "results", "figures"),
    "reports": os.path.join(P5, "reports"),
    "audits": os.path.join(P5, "audits"),
    "logs": os.path.join(P5, "logs"),
}
CST = timezone(timedelta(hours=8))

CLASSES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Local",
           "Near-Full", "Normal", "Random", "Scratch"]
FOLDS = CLASSES  # LOCO: one held-out class per fold

# ---------------------------------------------------------------- git -------
def git(*args):
    return subprocess.check_output(["git", "-C", ROOT, *args],
                                   text=True).strip()


def git_state():
    tracked_mod = [l for l in git("status", "--porcelain").splitlines()
                   if l and not l.startswith("??")]
    untracked = [l for l in git("status", "--porcelain").splitlines()
                 if l.startswith("??")]
    return {
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "head": git("rev-parse", "HEAD"),
        "head_short": git("rev-parse", "--short", "HEAD"),
        "tracked_modifications": tracked_mod,
        "n_tracked_modifications": len(tracked_mod),
        "n_untracked": len(untracked),
        "log5": git("log", "--oneline", "-5").splitlines(),
    }


# ------------------------------------------------------------- hashing ------
def sha256_file(rel_or_abs):
    p = rel_or_abs if os.path.isabs(rel_or_abs) else os.path.join(
        ROOT, rel_or_abs)
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path):
    """Full tree-relative path for citations."""
    return os.path.relpath(path, ROOT)


# ------------------------------------------------------------- artifacts ----
def load_json(rel_path):
    return json.load(open(os.path.join(ROOT, rel_path)))


def p1_dir():
    return "phase4/results"


def p1_consistency():
    return load_json("phase4/results/p1_consistency.json")


def p2_phase1_results():
    return load_json("phase4/results/p2_phase1_results.json")


def p3_freeze():
    return load_json("phase4/p3/results/freeze_manifest.json")


def p3_inventory():
    return load_json("phase4/p3/results/compression/p3_inventory.json")


def p3_test_eval():
    return load_json("phase4/p3/results/classification/"
                     "p3_test_evaluation.json")


def p3_ood_main():
    return load_json("phase4/p3/results/ood/p3_ood_results.json")


def p3_ood_pruned():
    return load_json("phase4/p3/results/ood/p3_ood_results_pruned.json")


def p3_ood_combo():
    return load_json("phase4/p3/results/ood/p3_ood_results_pruned_combo.json")


def p3_bench():
    return load_json("phase4/p3/results/benchmark/p3_benchmark_results.json")


def p3_audit():
    return load_json("phase4/p3/audits/p3_audit.json")


def p3_e0():
    return load_json("phase4/p3/results/compression/p3_e0_baseline.json")


def p3_e3():
    return load_json("phase4/p3/results/compression/p3_e3_pruning.json")


# ------------------------------------------------------------- misc --------
def now_cst():
    return datetime.now(CST).isoformat(timespec="seconds") + " (CST, UTC+8)"


def ensure_dirs():
    for d in DIRS.values():
        os.makedirs(d, exist_ok=True)


def json_dump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def log(msg, log_path):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    line = f"[p5 {now_cst()}] {msg}"
    with open(log_path, "a") as f:
        f.write(line + "\n")
    print(line)


def md_table(headers, rows):
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


# dataset split counts (read-only walk)
def dataset_counts():
    out = {}
    for split in ("train", "valid", "test"):
        base = os.path.join(ROOT, "data", split)
        per_class = {}
        for cls in sorted(os.listdir(base)):
            d = os.path.join(base, cls)
            if os.path.isdir(d):
                per_class[cls] = sum(
                    1 for f in os.listdir(d)
                    if os.path.isfile(os.path.join(d, f)))
        out[split] = {"per_class": per_class,
                      "total": sum(per_class.values()),
                      "n_classes": len(per_class)}
    return out
