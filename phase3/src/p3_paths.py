"""p3_paths.py — Phase 3 path setup.

Phase 1 and Phase 2 are strictly READ-ONLY for Phase 3. Every new artifact
(config, checkpoint, metric, plot, report) goes under phase3/.

Phase 1 code (src/) and Phase 2 code (phase2/src/) are importable: their
module filenames do not collide, so both directories are added to sys.path.
Phase 2 model checkpoints live in phase2/models/ (loaded via explicit path,
not via common.MODELS_DIR).
"""
import os
import sys

# .../project  (p3_paths.py lives in .../project/phase3/src/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))

# Phase 1 / Phase 2 (read-only reuse)
P1_SRC = os.path.join(PROJECT_ROOT, "src")
P1_MODELS = os.path.join(PROJECT_ROOT, "models")
P1_RESULTS = os.path.join(PROJECT_ROOT, "results")
P2 = os.path.join(PROJECT_ROOT, "phase2")
P2_SRC = os.path.join(P2, "src")
P2_RESULTS = os.path.join(P2, "results")
P2_MODELS = os.path.join(P2, "models")

# Phase 3 (all new writes)
P3 = os.path.join(PROJECT_ROOT, "phase3")
P3_SRC = os.path.join(P3, "src")
P3_RESULTS = os.path.join(P3, "results")
P3_MODELS = os.path.join(P3, "models")
P3_PLOTS = os.path.join(P3, "plots")
P3_REPORTS = os.path.join(P3, "reports")

for _d in (P1_SRC, P2_SRC):
    if _d not in sys.path:
        sys.path.insert(0, _d)

for d in (P3_RESULTS, P3_MODELS, P3_PLOTS, P3_REPORTS):
    os.makedirs(d, exist_ok=True)

if __name__ == "__main__":
    print("PROJECT_ROOT:", PROJECT_ROOT)
    for k, v in (("P1_SRC", P1_SRC), ("P2_SRC", P2_SRC), ("P3", P3)):
        print(k, v, os.path.isdir(v))