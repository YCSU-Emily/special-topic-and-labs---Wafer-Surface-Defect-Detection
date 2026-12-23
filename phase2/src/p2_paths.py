"""
p2_paths.py — Phase-2 path setup.

Phase 2 is strictly ADDITIVE: it reads Phase-1 code/data (read-only) and
writes everything new under phase2/. Nothing in Phase 1 is modified.
"""
import os
import sys

# .../project  (p2_paths.py lives in .../project/phase2/src/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
PHASE1 = PROJECT_ROOT
P1_SRC = os.path.join(PHASE1, "src")
P2 = os.path.join(PHASE1, "phase2")
P2_SRC = os.path.join(P2, "src")
P2_RESULTS = os.path.join(P2, "results")
P2_MODELS = os.path.join(P2, "models")
P2_PLOTS = os.path.join(P2, "plots")
P2_REPORTS = os.path.join(P2, "reports")

# Phase-1 code is importable (read-only reuse of models/trainers/protocol).
if P1_SRC not in sys.path:
    sys.path.insert(0, P1_SRC)

for d in (P2_RESULTS, P2_MODELS, P2_PLOTS, P2_REPORTS):
    os.makedirs(d, exist_ok=True)

if __name__ == "__main__":
    print("PROJECT_ROOT:", PROJECT_ROOT)
    print("P1_SRC:", P1_SRC, os.path.isdir(P1_SRC))
    print("P2:", P2, os.path.isdir(P2))