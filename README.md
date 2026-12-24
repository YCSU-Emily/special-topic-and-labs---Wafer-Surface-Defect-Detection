# Wafer Surface Defect Detection

> Research on rotation-robust and computation-efficient deep learning for
> wafer surface defect recognition.

**Master's-level research project** on wafer surface defect classification
from optical microscopy images, spanning two experiment phases:

- **Phase 1** — baseline optimization and an E0–E7 ablation study that
  produced the proposed model **E7 (`ms_rot_se_focal`): 99.15% test
  accuracy, 99.15% macro F1, 651,193 parameters, worst-class recall 0.962**.
- **Phase 2** — research-grade deepening: independent audit of all Phase-1
  claims, 5-seed statistical reliability, group-equivariant CNNs (C2/C4),
  Dynamic Token Pruning repair (v3 → v3.1), Leave-One-Class-Out open-set
  recognition, and proxy domain-shift robustness.

All numbers in this README are executed results traceable to the CSV/JSON
files cited in each section (evidence-column pattern used throughout
`phase2/results/phase2_final_results.csv`). No result is fabricated; failed
experiments are preserved, not deleted.

**Language**: this README is English; the full research reports are in
繁體中文 (see [Reports](#reports)).

---

## Project Overview

| | Phase 1 | Phase 2 |
|---|---|---|
| Focus | Architecture search & ablation (E0–E7) | Audit, statistics, equivariance, pruning repair, generalization |
| Best clean test acc. | 0.9915 (E7, seed 42) | 0.9897 (E7, 5-seed mean) |
| Key artifact | `reports/research_upgrade_zh_TW.md` | `phase2/reports/phase2_final_report_zh_TW.md` |
| Hardware | NVIDIA RTX 5090 32 GB | same |
| Software | PyTorch 2.14.1+cu130, CUDA 13.0, conda env `mmipVLM` | same |

**Repository layout** (Phase 1 at root by design — Phase-1 code resolves
paths relative to the project root; see `phase1/README.md`):

```
project/
├── src/                  # Phase 1 code: models, trainers, evaluation, benchmarks
├── results/              # Phase 1 results (102 files: CSV/JSON/logs)
├── models/               # Phase 1 checkpoints (.pth) + curated symlink folders
├── plots/                # Phase 1 plots (39 PNG: comparisons, confusion matrices)
├── reports/              # Phase 1 reports (EN + 繁體中文)
├── phase1/               # pointer note explaining the root layout
├── phase2/               # Phase 2, fully isolated
│   ├── src/              #   audit, equivariant CNNs, DTP v3/v3.1, open-set, stats
│   ├── results/          #   60 files incl. phase2_final_results.csv (442 rows)
│   ├── models/           #   16 checkpoints (seed runs, equivariant, DTP)
│   ├── plots/            #   5 final figures
│   └── reports/          #   final report, audit, cross-dataset feasibility (zh-TW)
├── data -> <dataset>      # symlink, NOT in git (set up locally, see below)
└── README.md             # this file
```

## Research Motivation

Wafer surface defect detection from optical microscopy images is difficult
because (1) defect patterns appear at **arbitrary orientations** — a detector
that relies on learned positional embeddings can collapse under rotation;
(2) fab deployment constraints demand **computation-efficient** inference;
and (3) real wafers exhibit defect types absent from training data, so a
deployable system must recognize **unknown defects**. This project studies
three responses to these pressures — rotation augmentation vs. rotation
equivariance, dynamic token pruning for efficiency, and open-set recognition —
with an audit-first, statistics-backed methodology: every claim is checked
against re-executed evidence, and negative results are reported honestly.

## Dataset

- **Source**: optical microscopy wafer images, 9 classes —
  `Center, Donut, Edge-Loc, Edge-Ring, Local, Near-Full, Normal, Random, Scratch`.
- **Splits**: train 5,607 / validation 702 / test 702 images (78 per class in
  test). Fixed split used by every model in both phases (audit checks A1–A4,
  `phase2/results/audit_results.json`).
- **Integrity**: 7,011 unique images by MD5 — no duplicates, no leakage
  between splits; augmentation applied to train only.
- **Setup** (dataset is external, not in git):
  ```bash
  ln -s /path/to/wafer/pic data     # expects data/{train,valid,test}/<class>/
  ```
- **Protocol**: 224×224 RGB, seed 42, Adam 1e-3, batch 16, 20 epochs,
  best-checkpoint by **validation** accuracy; test set evaluated once per
  model, never used for selection.
- **Cross-dataset note**: WM-811K (public wafer map dataset) was evaluated
  and found to be a **different modality** (die-level binary maps, different
  label semantics) — true cross-fab generalization is infeasible with the
  local single-source data (`phase2/reports/cross_dataset_feasibility_zh_TW.md`).

## Baseline CNN (E0)

Original 3-block CNN (16/32/64 channels, 24,169 params): **test acc 0.9459,
macro F1 0.9449, worst-class recall 0.7436** (`results/metrics_baseline_test.json`).
The original project's protocol defects were fixed first (random re-split of
training data, test evaluated on train folder) — see
`reports/README_phase1_original.md` and `src/common.py`. The untouched
original checkpoint is preserved at `models/wafer_cnn_original_reference.pth`
(test acc 0.8974, reference only).

Phase-1 channel-reduction variants (kept as honest trade-off data):
opt_a 0.9387 / opt_b 0.9145 / opt_c 0.9245 (`results/metrics_opt_*_test.json`);
opt_b reaches −73.8% parameters at −3.1 pp accuracy.

## CNN-Transformer Hybrid (E1)

Hybrid CNN backbone + ViT-style token encoder (626,217 params): **0.9886 test
acc / 0.9886 macro F1 / worst-class 0.9744** (`results/metrics_hybrid_test.json`).
This is the reference architecture for all later work.

## Multi-Scale Fusion (E3 series)

`HybridMS` fuses features at multiple scales before the transformer
(`src/research_models.py`):

| variant | params | test acc | note |
|---|---|---|---|
| ms_se (E3) | 651,193 | 0.9886 | multi-scale + SE |
| ms_nose (E3b) | 646,953 | **0.9915** | multi-scale, no SE |
| ms_rot_se (E3c) | 651,193 | 0.9886 | + rotation aug |

Multi-scale fusion was the only Phase-1 module that alone raised clean
accuracy (+0.29 pp over E1); SE alone did not help.

## Rotation Augmentation (E2, E7)

Random rotation augmentation (±180°) during training. On its own (E2) it cost
clean accuracy (0.9815 vs 0.9886) but was **essential for robustness**:
without it, `ms_nose` collapses to 0.46–0.58 acc at 90–225° (positional-
embedding sensitivity, `results/rotation_sweep.csv`). The proposed model
**E7 = multi-scale + SE + rotation aug + focal loss** combines all modules:
**0.9915 clean, ≥0.9858 at all 10 rotation angles**
(`results/metrics_ms_rot_se_focal_test.json`, `results/rotation_sweep.csv`).

## Rotation Equivariance (Phase 2)

Group-equivariant CNNs (C2/C4 regular-representation g-convolutions, exact
rot90 flip/transpose frames — no interpolation; `phase2/src/equivariant_models.py`),
trained **without** rotation augmentation so the architecture alone provides
the symmetry (`phase2/results/equivariant_metrics.csv`):

| model | params | test acc | worst class | FLOPs | bs1 ms | bs16 img/s |
|---|---|---|---|---|---|---|
| c2_hybrid | 594,569 | 0.9858 | Random 0.9487 | 768M | 0.813 | 17,065 |
| c4_hybrid | 752,105 | 0.9858 | Edge-Loc 0.9615 | 2,382M | 0.812 | 11,312 |
| c4_plain | 316,361 | 0.9815 | Donut 0.9359 | 2,152M | **0.332** | 16,051 |
| c4_hybrid_ws | 515,801 | 0.9601 | Edge-Loc 0.8718 | 2,382M | 1.030 | 11,099 |
| *E7 (reference)* | *651,193* | ***0.9915*** | *Random 0.9615* | *1,361M* | *0.645* | *—* |

Exact equivariance verified: max |Δlogit| ≈ 2e-6 at group-element rotations.
**Finding**: discrete equivariance is exact but does not beat rotation
augmentation on this data — C4 models hold accuracy at 90° multiples but
degrade at 45/135° (off-group angles); C2 is more uniformly robust
(0.9786–0.9858) yet still below E7. Weight sharing (ws) hurts. Continuous
(steerable) CNNs are future work. Full analysis:
`phase2/reports/phase2_final_report_zh_TW.md` §3.

## Dynamic Token Pruning (E5, Phase 2 v3 → v3.1)

Learnable per-token scorer pruning the transformer sequence (197 tokens):

- **v1 (Phase 1, E5)**: hard STE top-k — diverged in training (best val
  0.5271); preserved as `models/dtp_rot_hardmask_v1_failed_best.pth`.
  Training-free energy-based pruning (τ=0.8) cut tokens 24% at zero accuracy
  loss but was found test-informed in the audit (val re-calibration: τ*=0.7).
- **v3 (Phase 2)**: z-norm + relative soft threshold + budget predictor +
  margin loss — **collapsed** at the annealing phase (val 0.886 → 0.342);
  Gumbel variant collapsed identically → design flaw, preserved.
- **v3.1 (Phase 2)**: soft→hard α-ramp with STE residual + keep-all budget
  init + delayed margin — **fixed the collapse** (best val 0.9886 @ ep13).
  Scorer quality repaired: at k=98 kept tokens, test acc **0.9316** vs
  Phase-1's 0.7607 at the same budget (`phase2/results/dtp_v31_probe_diag.json`).

**Honest outcome**: the accuracy-maximizing dynamic budget **collapses to
keep-all** (P(k=196)=0.9998 on validation), the pre-registered selection rule
therefore chooses **fixed_196 (no pruning)**, formal test acc **0.9843**
(`phase2/results/dtp_v31_test.json`), and measured bs=1 wall-clock speedup is
**≈1.0× at every budget** (CNN backbone dominates latency; bs=1 is
kernel-launch bound). Token reduction is real but does not convert to speedup
at this scale — **listed as a research limitation**, not hidden
(`phase2/results/dtp_v31_latency_tradeoff.json`).

## Experimental Results

### Phase 1 — E0–E7 ablation (seed 42, identical split; `results/ablation_summary.csv`)

| exp | model | test acc | macro F1 | worst-class recall | params |
|---|---|---|---|---|---|
| E0 | baseline | 0.9459 | 0.9449 | 0.7436 | 24,169 |
| E1 | hybrid | 0.9886 | 0.9886 | 0.9744 | 626,217 |
| E2 | hybrid_rot | 0.9815 | 0.9814 | 0.9359 | 626,217 |
| E3 | ms_se | 0.9886 | 0.9886 | 0.9615 | 651,193 |
| E3b | ms_nose | 0.9915 | 0.9915 | 0.9744 | 646,953 |
| E3c | ms_rot_se | 0.9886 | 0.9886 | 0.9615 | 651,193 |
| E4 | stn | 0.9416 | 0.9415 | 0.8590 | 892,873 |
| E5 | dtp_rot | 0.9858 | 0.9857 | 0.9231 | 634,538 |
| E6 | hybrid_focal | 0.9858 | 0.9857 | 0.9359 | 626,217 |
| **E7** | **ms_rot_se_focal** | **0.9915** | **0.9915** | **0.9615** | **651,193** |

E7 efficiency (same source: `results/research_gpu_benchmark.json`):
1,361M FLOPs, 0.645 ms/img @ bs1, 0.092 ms/img @ bs16.
STN (E4) and learnable hard pruning (E5) are **negative results, preserved**.

### Phase 2 — summary (`phase2/results/phase2_final_summary.json`)

- **Audit**: 26 checks → 22 PASS / 4 WARN / 0 FAIL. All Phase-1 headline
  numbers reproduce exactly (baseline 0.9459, hybrid 0.9886, E7 0.9915,
  E7@135° 0.9872). WARNs documented honestly (test-informed energy τ and
  final-model-choice robustness criterion in Phase 1; latency absolute values
  vary with GPU co-tenancy).
- **Open-set (9-fold LOCO, E7 recipe on 8 classes;
  `phase2/results/openset_loco.json`)**: mean AUROC — MSP 0.562 / entropy
  0.576 / **energy 0.597**; mean FPR@95TPR 0.72 / 0.73 / 0.69; known-class
  acc 0.9858. Detection succeeds when the unknown defect lowers model
  confidence (Normal/Scratch/Random/Local: AUROC 0.72–0.99) and fails when
  the model is confidently wrong (Center/Donut/Near-Full). **Confidence
  scores are not a reliable universal unknown-defect detector** — documented
  as a limitation.
- **Proxy domain shift (10 deterministic imaging shifts;
  `phase2/results/proxy_domain_shift.csv`)**: E7 and hybrid are robust to
  blur/noise/brightness (≥0.984) but **contrast reduction is the key
  weakness** (E7 at contrast×0.7: 0.8746, worst-class → 0). These are
  **synthetic proxies, not real cross-fab validation**.

### Phase 3 — Research Improvement & Unmet Goals (`phase3/`)

Four priorities from the Phase-2 gap analysis, each with real training /
evaluation runs, full records, and honest negative results (12-rule
protocol; selection by validation only):

- **P1 Contrast robustness — FIXED.** Root cause: amplitude-distribution
  shift + no contrast variation in training, amplified by SE/rot-aug/focal.
  `ms_nose_rot_caug` (CE, no SE, rot180 + contrast jitter): 5-seed
  contrast×0.7 **0.9875±0.0015** vs E7 0.8983±0.0769 (paired Δ 5/5 seeds
  positive, P(Δ≤0)=0.0); clean unchanged (paired CI spans 0); rotation
  135° preserved (0.9883±0.0040). Selected by rule-6 multi-seed **valid**
  (0.9900±0.0026 > e7_caug 0.9875±0.0042).
- **P2 Open-set/OOD — IMPROVED.** LOCO v3 (same 9-fold protocol,
  self-check 0 mismatch vs v2): **Mahalanobis on cls-token features
  mean AUROC 0.8798** / FPR95 0.3561 / TPR@FPR5 0.5954 vs energy 0.5971 /
  0.6893 / 0.2564. Fixes every v2 failure fold (Center 0.047→0.912,
  Donut 0.271→0.967, Near-Full 0.559→0.947). Honest weaknesses kept
  (Edge-Ring TPR@FPR5 0.026; Normal fold 0.636). T-scaling calibration:
  ECE 0.084→0.011 but detection-orthogonal.
- **P3 Practical acceleration — DIAGNOSED + SOLVED differently.** bs1 is
  **kernel-launch-bound**: Transformer encoder = 43–59% of wall-clock while
  backbone (≈82% of FLOPs) = 18–21% → token pruning structurally
  ineffective (DTP keep-all collapse P(k=196)=0.9998, forced k=50 ≈1.0×;
  negative result preserved with quantified diagnosis). What actually
  works: **torch.compile(reduce-overhead) ≈2× bs1 with identical
  accuracy** (0.347ms); early-exit 2.8–3.1× but −10pp (pre-filter only);
  fp16 alone no effect (1.01–1.02×).
- **P4 Domain robustness — OBJECTIVELY LIMITED (PROXY).** Web search of
  9 public candidates: **no compatible RGB wafer-surface dataset exists**
  (the 9-class taxonomy originates from WM-811K wafer *maps*; photo
  datasets use different physics-based taxonomies) → documented, proxy
  suite continued with explicit labeling. Style-augmentation attempt
  (Fourier low-frequency jitter) **failed 5-seed verification**
  (valid 0.9854±0.0054 < base 0.9900±0.0026; negative result kept).
  All Phase-3 models ≥0.97 worst-domain vs E7 0.52 / hybrid 0.39;
  blur σ=2.0 remains the hardest shift for everyone.

Reports: `phase3/reports/phase3_final_report_zh_TW.md` (+ per-cycle
A/B/C/D reports and research plan). Final tables:
`phase3/results/phase3_final_results.csv`,
`phase3/results/phase3_final_summary.json`.

### Best models (not necessarily the same model)

| role | choice | evidence |
|---|---|---|
| Best classifier | **E7 `ms_rot_se_focal`** | 0.9915 test (seed 42); 0.9897 5-seed mean |
| Best rotation-robust | **E7 / ms_rot_se statistical tie** (10-angle mean 0.9883 vs 0.9898 ≈ 1 image) — E7 recommended overall | `results/rotation_sweep.csv`, `phase2/results/equivariant_rotation.csv` |
| Best lightweight | **c4_plain** (equivariant C4) | 316,361 params, 0.9815, 0.332 ms @ bs1 |
| Best OOD score | **Energy** (nominally best of three; fold-dependent, not deployable alone) | `phase2/results/openset_loco.json` |
| **Phase 3 selected** | **`ms_nose_rot_caug` + compile(reduce-overhead)** | rule-6 valid 0.9900±0.0026; contrast×0.7 0.9875 5-seed; 0.347ms bs1 compiled; OOD via Mahalanobis (AUROC 0.88) |
| **Phase 3 high-accuracy alt** | **`e7_caug`** | test clean 0.9898 / rot135 0.9903 5-seed (valid-lower; not selected per rule 6) |

## Ablation Study

Phase 1 isolated each module against E1 (hybrid): rotation aug alone costs
clean accuracy but is required for robustness; multi-scale fusion alone gives
+0.29 pp; SE alone gives none; focal alone gives none (E6 0.9858); STN hurts
(E4 0.9416). The combination (E7) reaches 0.9915 with flat rotation behavior.
Phase 2 re-examined every claim with re-executed evidence (audit) and added
architecture-level controls: equivariant models trained **without** rotation
augmentation isolate "architecture vs. augmentation" as the robustness
source — augmentation wins on clean accuracy, equivariance wins on exactness
and (for c4_plain) efficiency.

## Statistical Analysis

5-seed reliability study (seeds 42–46; `phase2/results/seed_statistics.json`):

| model | 5-seed mean | seed std | 95% CI (seed) | 95% CI (image bootstrap) |
|---|---|---|---|---|
| E1 hybrid | 0.9869 | 0.0023 | [0.9840, 0.9898] | [0.9798, 0.9929] |
| E7 ms_rot_se_focal | 0.9897 | 0.0040 | [0.9848, 0.9947] | [0.9829, 0.9954] |

**Paired E7−E1**: Δ = +0.0028, 95% CI [−0.0025, +0.0082] (seed-level) /
[−0.0017, +0.0080] (image bootstrap), P(Δ≤0) = 0.119 → **the clean-accuracy
gain is NOT statistically significant on 702 test images** (1 image = 0.14 pp).
The rotation-robustness claim, by contrast, is overwhelmingly significant
(135°: 0.463 → 0.9872). Error voting across seeds: both-correct 674,
E7-only 14, E1-only 9, both-wrong 1 (`error_analysis_e1_e7.csv`).

## Limitations

1. **E7's clean-accuracy advantage over E1 is not statistically significant**
   (5-seed paired bootstrap CI includes zero); its value is rotation
   robustness, not clean accuracy.
2. **Dynamic Token Pruning delivers no wall-clock speedup** at bs=1 (≈1.0× at
   every budget); the accuracy-maximizing dynamic budget collapses to
   keep-all. Sequence reduction is real; latency conversion requires
   backbone-level pruning or larger-batch/edge regimes (future work).
3. **Open-set detection is unreliable** for confidently-misclassified unknown
   classes; confidence-based scores (MSP/entropy/energy) average AUROC
   0.56–0.60 with FPR@95TPR ≈ 0.7 — deployment requires dedicated OOD methods.
4. **E7 is sensitive to contrast reduction** (proxy imaging shift): −11.7 pp
   at contrast×0.7, worst-class recall → 0. Illumination stability matters
   more than sensor noise for this recipe.
5. **No real cross-fab validation**: local data is single-source; WM-811K is a
   different modality. Proxy shifts are labeled as proxies everywhere.
6. **Equivariant models underperform E7** on clean test; continuous steerable
   CNNs not implemented (future work).
7. **702-image test set limits resolution** (±0.3 pp differences need more
   seeds/images); latency absolute values vary with GPU co-tenancy (within-run
   comparisons fair, std ≤ 0.015 ms).
8. Phase-1 audit WARNs: energy-pruning τ was test-informed (val re-calibration
   gives τ*=0.7); the final E7 choice used a test-measured robustness
   criterion (validation sweeps support the same conclusion).

## Reproduction Instructions

**Environment**: NVIDIA RTX 5090 32 GB (any CUDA GPU works), conda env with
PyTorch 2.14.1+cu130 (2.x+cu12x also fine), torchvision, scikit-learn,
matplotlib, numpy. Dataset: see [Dataset](#dataset) setup.

### Phase 1

```bash
cd src
python train_baseline.py --epochs 20          # E0
python train_channel_reduction.py --epochs 20 # opt_a/b/c
python train_rotation.py --epochs 20          # rotation-aug baseline
python train_hybrid.py --epochs 20 --with-rotation   # E1/E2 + TP checkpoints
python train_mixed.py --epochs 20
python evaluate_all.py                        # test-set metrics for all models
python token_pruning.py --model hybrid hybrid_rot
python rotation_evaluation.py                  # 0/90/180/270° robustness
python benchmark_gpu.py                       # latency/FLOPs benchmark

# research upgrade (E3–E7):
python train_research.py --models ms_se ms_nose ms_rot_se stn hybrid_focal dtp_rot ms_rot_se_focal --epochs 20
python research_eval.py --all                  # rotation sweep, noise, OOD, energy pruning, DTP calibration
python benchmark_gpu.py --models stn ms_se ms_nose ms_rot_se hybrid_focal dtp_rot dtp_rot_calibrated ms_rot_se_focal
python research_report.py                      # auto tables -> reports/research_tables_generated.md
```

### Phase 2

```bash
cd phase2/src
python audit.py                                 # 26-check audit of Phase-1 claims
python train_seeds.py --seeds 43 44 45 46       # + seed 42 runs (via run_seed_chain.sh)
python stats_seed_reliability.py                 # CIs, paired bootstrap, error analysis
python train_equivariant.py --models c4_plain c4_hybrid c4_hybrid_ws c2_hybrid --epochs 20
python eval_equivariant.py                       # metrics + invariance + rotation + benchmark
python train_dtp_v3.py --variants dtp_v31 --epochs 20
python calibrate_dtp_v3.py dtp_v31                # val calibration -> single test eval + latency
python dtp_v31_latency_tradeoff.py                 # fixed-k latency sweep
python openset_loco.py                           # 9-fold Leave-One-Class-Out
python proxy_domain_shift.py                     # 10 imaging-condition shifts
python phase2_finalize.py                        # final tables + 5 figures
```

### Phase 3

```bash
cd phase3/src
PY=/home/emily/miniconda3/envs/mmipVLM/bin/python
$PY train_contrast_aug.py                 # A3: selected + e7_caug (contrast aug)
$PY train_seeds_p3.py                    # A5: 5-seed selected model
$PY train_seeds_e7caug.py                 # A5b: 5-seed e7_caug
$PY eval_multi_seed_valid.py             # A6: rule-6 selection (valid only)
$PY eval_rot135_seeds.py                  # rot135 5-seed verification
$PY openset_loco_v3.py                   # B1: 9-fold LOCO v3 (~50 min)
$PY eval_ece_corrected.py                # B2: corrected-ECE recompute
$PY latency_breakdown.py                 # C1: per-stage CUDA-event timing
$PY eval_inference_opt.py                 # C2: compile / fp16 variants
$PY train_early_exit.py                   # C3: frozen-backbone heads
$PY train_style_aug.py                   # D1: style-aug training
$PY train_seeds_styleaug.py              # D: 5-seed verification (negative)
$PY eval_proxy_shift_suite.py            # D0/D2: 11-condition proxy suite
$PY make_plots.py && $PY make_plots_c.py && $PY make_plots_d.py
$PY finalize_p3.py                        # Step 5: final CSV + summary JSON
```

## Reports

**Phase 1** (root `reports/`): `research_upgrade_zh_TW.md` (main research
report, 繁體中文), `final_report.md` / `final_report_zh_TW.md`,
`tutorial_zh_TW.md`, `README_phase1_original.md` (archived original README).

**Phase 2** (`phase2/reports/`, 繁體中文): `phase2_final_report_zh_TW.md`
(final report — audit, statistics, equivariance, DTP, open-set, proxy shift,
conclusions), `research_audit_zh_TW.md` (26-check audit),
`cross_dataset_feasibility_zh_TW.md` (WM-811K / cross-fab feasibility).

**Phase 3** (`phase3/reports/`, 繁體中文): `phase3_final_report_zh_TW.md`
(最終報告 — 四大 priority、Step 4 模型選擇、負面結果索引、限制),
`phase3_research_plan_zh_TW.md` (執行前計畫), 週期報告
`phase3A_contrast_report_zh_TW.md` / `phase3B_openset_report_zh_TW.md` /
`phase3C_acceleration_report_zh_TW.md` / `phase3D_domain_report_zh_TW.md`,
`domain_dataset_search_zh_TW.md` (D0 資料集搜索證據).

**Final evidence tables**: `phase2/results/phase2_final_results.csv` (442
rows, every row carries its evidence file) and
`phase2/results/phase2_final_summary.json`.

## Model Checkpoints

All checkpoints are committed (largest file 3.5 MB; total ≈ 70 MB — within
GitHub's 100 MB/file limit, no LFS required). Failed experiments are
preserved deliberately (`dtp_rot_hardmask_v1_failed_best.pth`,
`phase2/models/dtp_v3*_best.pth` collapse runs) as research evidence.
Phase 2 adds 5-seed replicas (`hybrid_s43–46`, `ms_rot_se_focal_s43–46`),
equivariant models, and DTP v3/v3.1 checkpoints.