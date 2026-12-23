# Phase 1 — Location Note

Phase 1 artifacts live at the **repository root**, not inside this folder.
This is deliberate: Phase 1 code resolves all paths relative to the project
root, so physically moving Phase 1 into `phase1/` would break reproducibility
of every Phase 1 script.

Evidence (path dependencies):

- `src/common.py`: `PROJECT_ROOT = dirname(dirname(abspath(__file__)))` →
  `MODELS_DIR/RESULTS_DIR/PLOTS_DIR = PROJECT_ROOT/{models,results,plots}`
- `phase2/src/p2_paths.py`: Phase 2 imports Phase 1 code read-only from
  `PROJECT_ROOT/src` and reads Phase 1 results from `PROJECT_ROOT/results`.

## Phase 1 artifact map

| Phase 1 artifact | Location |
|---|---|
| Code (models, trainers, evaluation, benchmarks) | `../src/` |
| Results (CSV / JSON / logs, 102 files) | `../results/` |
| Checkpoints (.pth) | `../models/` |
| Plots (39 PNG: comparisons, confusion matrices, rotation) | `../plots/` |
| Reports (English + 繁體中文) | `../reports/` |

Phase 2 is fully isolated under `../phase2/{src,results,models,plots,reports}/`.

See the root `README.md` for the complete project documentation.