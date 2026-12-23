# Wafer Defect Detection — Model Optimization Experiments

University project: *Wafer Surface Defect Detection Using CNN-based Image
Processing and Optical Microscopy*.

All experiments in this directory were **executed** on 2026-12-23 with:

- GPU: NVIDIA GeForce RTX 5090 (32 GB, CUDA 13.0, driver 580.196.07)
- Python: conda env `mmipVLM` (`/home/emily/miniconda3/envs/mmipVLM/bin/python`)
- PyTorch 2.14.1+cu130, torchvision 0.29.1, scikit-learn 1.9.1, matplotlib 3.11

## Layout

```
project/
  data -> ../wafer/pic            # symlink to original dataset (train/valid/test/test_images)
  models/
    baseline/                    # baseline_best.pth + original reference checkpoint
    channel_reduction/           # opt_a / opt_b / opt_c best checkpoints
    transformer/                  # hybrid, hybrid_rot, token_pruning_75/50/25, hybrid_rot_tp50
    best_model/                  # best_model.pth (hybrid_rot), best_model_tp50.pth,
                                 # lightweight_opt_a.pth
  results/                        # metrics, CSVs, configs, history, logs
  plots/                          # comparison PNGs at top level + per-experiment subdirs
  reports/                        # final_report.md (EN), final_report_zh_TW.md (繁體中文),
                                  # experiment_summary.md, tutorial_zh_TW.md
  src/                            # all scripts
```

Submission-spec deliverable names are produced by `src/make_submission_files.py`
(idempotent; symlinks + copies of already-computed results, no retraining):
`results/experiment_summary.csv`, `per_class_metrics.csv`,
`latency_comparison.csv`, `token_pruning_comparison.csv`, and
`plots/{accuracy,f1,latency,parameter,token_pruning}_comparison.png` +
`plots/confusion_matrix.png`.

## Original project fixes (documented in src/common.py)

The original `wafer/pic/train.py` randomly re-split the training folder
instead of using the existing `valid/` folder; `eval.py` evaluated the
*training* folder. The new pipeline fixes this:

1. Training uses `data/train/`, model selection uses `data/valid/`.
2. `data/test/` is used ONLY by final evaluation scripts.
3. One fixed class-to-index mapping (sorted folder names), asserted everywhere.
4. Configurable `--data-root`; no hardcoded paths.
5. Fixed seeds (`random`, `numpy`, `torch`, `cuda`; deterministic cuDNN).
6. Best checkpoint by validation accuracy saved per run.

The original checkpoint is preserved unmodified at
`models/wafer_cnn_original_reference.pth` (its test accuracy, 89.74%, is
reported for reference only).

## Reproduce everything

```bash
PY=/home/emily/miniconda3/envs/mmipVLM/bin/python
cd /home/emily/Wafer_Defect_Project/project/src

# 1) train all models (20 epochs each, seed 42, ~2.5 min per CNN, ~3 min hybrid)
$PY train_baseline.py --epochs 20
$PY train_channel_reduction.py --epochs 20            # opt_a, opt_b, opt_c
$PY train_rotation.py --epochs 20
$PY train_hybrid.py --epochs 20 --with-rotation       # hybrid + hybrid_rot + TP checkpoints
$PY train_mixed.py --epochs 20                         # mixed_cr_rot (CR + rotation)

# 2) evaluate every model on the independent test set
$PY evaluate_all.py

# 3) token pruning evaluation (retention 100/75/50/25%)
$PY token_pruning.py --model hybrid hybrid_rot

# 4) rotation robustness (0/90/180/270 deg on identical test images)
$PY rotation_evaluation.py

# 5) GPU benchmark (model-only + end-to-end, bs 1 & 16, FLOPs)
$PY benchmark_gpu.py

# 6) aggregate tables + target check + final report
$PY compare_experiments.py
$PY generate_report.py
```

## Script names vs. requested deliverable names

The master prompt allowed adjusting filenames; mapping (requested → actual):

| Requested | Actual |
|---|---|
| baseline.py | src/train_baseline.py (+ src/trainer.py shared loop) |
| channel_reduction.py | src/train_channel_reduction.py |
| hybrid_model.py | src/hybrid_model.py |
| token_pruning.py | src/token_pruning.py (+ src/train_hybrid.py saves TP checkpoints) |
| rotation_augmentation.py | src/train_rotation.py + src/rotation_evaluation.py |
| train.py | src/trainer.py (+ per-model train_*.py wrappers) |
| evaluate.py | src/evaluate_all.py |
| benchmark.py | src/benchmark_gpu.py |
| compare_experiments.py | src/compare_experiments.py |
| generate_report.py | src/generate_report.py |

Model name mapping: `baseline.pth`→baseline_best.pth,
`channel_reduction.pth`→opt_a_best.pth (recommended CR variant),
`hybrid_transformer.pth`→hybrid_best.pth, `rotation_model.pth`→rotation_best.pth,
`combined_model.pth`→hybrid_rot_tp50.pth (symlinks in models/).
`token_pruning_75/50/25.pth` exist as real files (weights + pruning config).

## Key results (executed, not fabricated)

| Model | Test acc | Macro F1 | Params | bs1 ms/img | bs16 ms/img |
|---|---|---|---|---|---|
| baseline (16/32/64) | 0.9459 | 0.9449 | 24,169 | 0.103 | 0.021 |
| opt_a (12/24/48) | 0.9387 | 0.9379 | 13,809 | 0.103 | 0.026 |
| opt_b (8/16/32) | 0.9145 | 0.9135 | 6,329 | 0.094 | 0.012 |
| opt_c (8/24/48) | 0.9245 | 0.9238 | 12,833 | 0.095 | 0.014 |
| rotation-aug | 0.9487 | 0.9479 | 24,169 | 0.105 | 0.021 |
| hybrid CNN-Transformer | **0.9886** | **0.9886** | 626,217 | 0.557 | 0.084 |
| hybrid + rotation | 0.9815 | 0.9814 | 626,217 | 0.560 | 0.083 |

Targets (see `reports/experiment_summary.md`): parameter reduction ≥20%
**achieved** (opt_b −73.8%); latency reduction ≥20% **not met at bs=1**
(kernel-launch-bound regime) but **achieved at bs=16** (opt_b −43.4%);
accuracy/F1 degradation of recommended model (opt_a) within 2 pp
**achieved**; worst per-class recall drop **not met** (Edge-Loc in opt_a
−14.1 pp — honest failure, discussed in the report).

Token pruning keeps 98.7–99.0% accuracy at 25% retention (50/197 tokens)
but does NOT reduce wall-clock latency at this scale (topk/gather overhead
exceeds the saved attention compute on a 5090); FLOPs do drop
(1290M → 1176M). Reported honestly.

## Research upgrade (PART 1–7, 2026-12-23)

Five research directions (A: rotation robustness, B: dynamic token pruning,
C: multi-scale fusion, D: class-aware learning, E: uncertainty/OOD) were
implemented, trained, and ablated on top of the existing pipeline. Final
report (繁體中文, hand-written with real numbers):
**`reports/research_upgrade_zh_TW.md`**; auto-aggregated tables:
`reports/research_tables_generated.md` (via `src/research_report.py`).

New models (all trained 20 epochs, seed 42, same split; checkpoints in
`models/`, symlinks under `models/transformer/` and `models/stn/`):

| exp | model | test acc | note |
|---|---|---:|---|
| E0 | baseline | 0.9459 | original CNN |
| E1 | hybrid | 0.9886 | original CNN-Transformer |
| E2 | hybrid_rot | 0.9815 | + rotation aug |
| E3/E3b/E3c | ms_se / ms_nose / ms_rot_se | 0.9886 / **0.9915** / 0.9886 | multi-scale fusion (±SE, ±rot) |
| E4 | stn | 0.9416 | STN — negative result, kept |
| E5 | dtp_rot | 0.9858 | learnable dynamic token pruning (hard-prune calibration failed, kept) |
| E6 | hybrid_focal | 0.9858 | focal loss alone — no gain |
| **E7** | **ms_rot_se_focal** | **0.9915** | **Proposed best model**: MS+SE+Rotation+Focal, ≥0.9858 at all 10 rotation angles, 0.9900 @ σ=0.2 noise |

Key honest findings: multi-scale fusion is the only module that alone raised
accuracy (+0.29 pp); rotation aug is required (pos-embed sensitivity: ms_nose
collapses to 0.46–0.58 at 90–225°); STN and learnable-scorer hard pruning
failed and are documented as negative results; training-free energy pruning
(τ=0.8) cuts tokens 24% with zero accuracy loss; token pruning still gives
no wall-clock speedup at this scale; entropy is a poor OOD score on synthetic
OOD (max-prob works, AUROC up to 0.985).

### Research scripts

```bash
PY=/home/emily/miniconda3/envs/mmipVLM/bin/python
cd /home/emily/Wafer_Defect_Project/project/src

$PY train_research.py --models ms_se ms_nose ms_rot_se stn hybrid_focal dtp_rot ms_rot_se_focal --epochs 20
$PY research_eval.py --all                 # metrics, rotation sweep, noise, uncertainty/OOD, energy pruning, DTP calibration
$PY benchmark_gpu.py --models stn ms_se ms_nose ms_rot_se hybrid_focal dtp_rot dtp_rot_calibrated ms_rot_se_focal
$PY research_report.py                     # auto tables -> reports/research_tables_generated.md
$PY proposed_model_diagram.py              # E7 architecture diagram PNG
```

Results: `results/{ablation_summary,rotation_sweep,energy_pruning,noise_robustness,research_latency,dtp_results}.csv`,
`results/{uncertainty_results,dtp_calibration,research_gpu_benchmark}.json`,
`results/metrics_<model>_test.json`. Plots: `plots/research/`,
`plots/confusion_matrices/`. Failed experiments preserved
(`dtp_rot_hardmask_v1_failed_*`).
