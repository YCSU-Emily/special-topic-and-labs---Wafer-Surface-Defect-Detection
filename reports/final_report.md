# Wafer Surface Defect Detection Using CNN-based Image Processing and Optical Microscopy
## Model Optimization Experiment Report

_Generated automatically from executed experiment artifacts. GPU: NVIDIA GeForce RTX 5090 | PyTorch 2.14.1+cu130 | CUDA 13.0_

## 1. Introduction

This project studies model-optimization techniques for CNN-based wafer surface defect classification (9 defect categories from optical microscopy images). Starting from a small baseline CNN, we evaluate: (a) channel reduction, (b) rotation augmentation, (c) a lightweight CNN-Transformer hybrid, (d) genuine token pruning with real sequence-length reduction, and (e) mixed combinations of these techniques. All models are trained on the same data with fixed seeds; the independent test folder is used ONLY for final evaluation.

## 2. Dataset Description

| Split | Total images | Per-class (first 2 shown) |
|---|---|---|
| train | 5607 | Center=623, Donut=623 ... |
| valid | 702 | Center=78, Donut=78 ... |
| test | 702 | Center=78, Donut=78 ... |

All 9 classes are perfectly balanced: every class has 623 training images (5607 total train). Class distribution chart: `plots/class_recall_comparison/class_distribution.png`.

## 3. Baseline CNN Architecture

```
Input 3x224x224
-> Conv2d(3->16, 3x3, pad=1) + ReLU + MaxPool2d(2)   # 112x112
-> Conv2d(16->32, 3x3, pad=1) + ReLU + MaxPool2d(2)  # 56x56
-> Conv2d(32->64, 3x3, pad=1) + ReLU                 # 56x56
-> AdaptiveAvgPool2d(1x1)
-> Linear(64->9)
```
Parameters: 24169. Fixes applied to the original project (documented in `src/common.py`): validation now uses the existing `valid/` folder instead of a random re-split of `train/`; paths are configurable; seeds fixed; best validation checkpoint saved; the test folder is untouched during training/selection. The original checkpoint is preserved at `models/wafer_cnn_original_reference.pth`.

## 4. Baseline Performance

| Metric | Value |
|---|---|
| Test accuracy | 0.9459 |
| Test Macro F1 | 0.9449 |
| Test Weighted F1 | 0.9449 |
| Validation accuracy | 0.9473 |
| Params | 24169 |
| Model size (MB) | 0.097 |

Confusion matrix: `plots/confusion_matrices/cm_baseline_test.png`; classification report: `results/classification_report_baseline.txt`; training curves: `plots/training_curves/training_curves.png`.

## 5. Channel Reduction (Experiment A)

| Model | Params | Param cut | Test acc | Macro F1 | Acc drop (pp) | bs1 ms/img | Latency cut (%) |
|---|---|---|---|---|---|---|---|
| opt_a | 13809 | 42.86 | 0.9387 | 0.9379 | 0.72 | 0.1027 | 0.58 |
| opt_b | 6329 | 73.81 | 0.9145 | 0.9135 | 3.14 | 0.0942 | 8.81 |
| opt_c | 12833 | 46.9 | 0.9245 | 0.9238 | 2.14 | 0.0948 | 8.23 |

Architecture otherwise identical to the baseline (same protocol, same data, seed 42). FLOPs/MACs measured with `torch.utils.flop_counter` (see `results/latency.csv`).

## 6. Rotation Augmentation (Experiment B)

| Metric | Baseline | Rotation model |
|---|---|---|
| Test accuracy | 0.9459 | 0.9487 |
| Macro F1 | 0.9449 | 0.9479 |
| Weighted F1 | 0.9449 | 0.9479 |

Rotation (uniform in [-180°, +180°] per sample) is applied to TRAINING images only; validation/test preprocessing is untouched.

## 7. CNN-Transformer Hybrid Architecture

CNN feature extractor (4 conv blocks + adaptive pooling to 14x14) → 196 spatial tokens → linear projection → learnable positional embeddings → prepended CLS token → 3-layer Transformer encoder (4 heads, FF=256, pre-norm) → classification head on the CLS token.

| Metric | Value |
|---|---|
| Params | 626217 |
| Test accuracy | 0.9886 |
| Macro F1 | 0.9886 |
| Size (MB) | 2.408 |

## 8. Token Pruning (PART 5)

| Model | Retention | Retained tokens/image (measured) | Test acc | Macro F1 | bs1 ms/img | bs16 ms/img |
|---|---|---|---|---|---|---|
| hybrid | 1.0 | [197] | 0.9886 | 0.9886 | 0.5445 | 0.0834 |
| hybrid | 0.75 | [148] | 0.99 | 0.99 | 0.6647 | 0.0856 |
| hybrid | 0.5 | [99] | 0.9886 | 0.9886 | 0.6668 | 0.0815 |
| hybrid | 0.25 | [50] | 0.9872 | 0.9872 | 0.6738 | 0.0798 |
| hybrid_rot | 1.0 | [197] | 0.9815 | 0.9814 | 0.5626 | 0.0836 |
| hybrid_rot | 0.75 | [148] | 0.9815 | 0.9815 | 0.6655 | 0.086 |
| hybrid_rot | 0.5 | [99] | 0.9815 | 0.9815 | 0.676 | 0.0812 |
| hybrid_rot | 0.25 | [50] | 0.9801 | 0.98 | 0.6793 | 0.0803 |

Pruning is GENUINE: after encoder layer 1, spatial tokens are scored by L2 feature magnitude, the CLS token is always kept, and the remaining encoder layers physically run on the shorter sequence (torch.topk selection, deterministic). Retained-token counts are measured from the model, not assumed. Plot: `plots/token_retention_comparison/`.

## 9. GPU Benchmark (PART 8)

Environment: NVIDIA GeForce RTX 5090 (33.7 GB, 170 SMs, CC 12.0), driver/CUDA NVIDIA GeForce RTX 5090, 580.196.07, 50, 41.39 W. Methodology: model-only forward passes under `torch.inference_mode`, 224x224, test set (702 images), warm-up + `torch.cuda.synchronize` around each timed region, 5 repeats; end-to-end latency (disk+preprocess+inference) reported separately.

| Model | Params | FLOPs | bs1 ms/img | bs1 FPS | bs16 ms/img | bs16 FPS | Latency cut % | Speedup | E2E ms/img |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 24169 | 274.6M | 0.1033 | 9677.6 | 0.0205 | 48784.0 | 0.0 | 1.0 | 2.827 |
| opt_a | 13809 | 162.6M | 0.1027 | 9738.1 | 0.0258 | 38780.7 | 0.58 | 1.006 | 2.774 |
| opt_b | 6329 | 79.5M | 0.0942 | 10621.0 | 0.0116 | 85862.9 | 8.81 | 1.097 | 2.526 |
| opt_c | 12833 | 130.1M | 0.0948 | 10550.2 | 0.0144 | 69232.0 | 8.23 | 1.09 | 2.667 |
| rotation | 24169 | 274.6M | 0.1046 | 9561.4 | 0.0205 | 48791.0 | -1.26 | 0.988 | 2.787 |
| hybrid | 626217 | 1290.3M | 0.5573 | 1794.4 | 0.0841 | 11897.0 | -439.5 | 0.185 | 3.165 |
| token_pruning_75 | 626217 | 1247.3M | 0.6687 | 1495.5 | 0.0857 | 11672.8 | -547.34 | 0.154 | 3.645 |
| token_pruning_50 | 626217 | 1209.2M | 0.6703 | 1491.9 | 0.0816 | 12259.3 | -548.89 | 0.154 | 3.43 |
| token_pruning_25 | 626217 | 1176.1M | 0.6816 | 1467.1 | 0.0799 | 12517.2 | -559.83 | 0.152 | 3.466 |
| mixed_cr_rot | 6329 | 79.5M | 0.0999 | 10014.4 | 0.0117 | 85359.7 | 3.29 | 1.034 | 2.547 |
| hybrid_rot | 626217 | 1290.3M | 0.5596 | 1787.0 | 0.0834 | 11989.3 | -441.72 | 0.185 | 5.486 |
| hybrid_rot_tp50 | 626217 | 1209.2M | 0.6913 | 1446.6 | 0.0821 | 12175.0 | -569.22 | 0.149 | 3.557 |

## 10. Recognition Performance Comparison

| Model | Test acc | Macro F1 | Weighted F1 | Valid acc |
|---|---|---|---|---|
| baseline | 0.9459 | 0.9449 | 0.9449 | 0.9473 |
| opt_a | 0.9387 | 0.9379 | 0.9379 | 0.9217 |
| opt_b | 0.9145 | 0.9135 | 0.9135 | 0.9274 |
| opt_c | 0.9245 | 0.9238 | 0.9238 | 0.9274 |
| rotation | 0.9487 | 0.9479 | 0.9479 | 0.9501 |
| hybrid | 0.9886 | 0.9886 | 0.9886 | 0.99 |
| hybrid_rot | 0.9815 | 0.9814 | 0.9814 | 0.9915 |
| mixed_cr_rot | 0.9131 | 0.9117 | 0.9117 | 0.9288 |
| original_reference | 0.8974 | 0.8917 | 0.8917 | 0.9003 |

Per-class recall comparison: `plots/class_recall_comparison/per_class_recall_comparison.png`, table `results/class_recall.csv`, per-class detail (support/correct/missed/FP) `results/per_class_detail.csv`.

## 11. Class Imbalance Analysis (PART 9)

The dataset is exactly balanced (verified counts above), so no class-weighted loss or WeightedRandomSampler was applied — applying balancing methods to a balanced dataset is unnecessary and was explicitly avoided. Macro F1 and per-class recall remain the key metrics because in wafer inspection a missed defect in ANY category can propagate to yield loss; overall accuracy can hide rare-class failures.

## 12. Defect-wise Error Analysis

**baseline** — total test errors: 38. Most frequent misclassifications:
| True | Predicted | Count |
|---|---|---|
| Local | Donut | 14 |
| Donut | Local | 7 |
| Edge-Loc | Edge-Ring | 5 |
| Local | Center | 4 |
| Near-Full | Random | 2 |

**opt_b** — total test errors: 60. Most frequent misclassifications:
| True | Predicted | Count |
|---|---|---|
| Donut | Local | 12 |
| Local | Donut | 8 |
| Edge-Loc | Local | 6 |
| Edge-Ring | Edge-Loc | 6 |
| Local | Center | 6 |

**hybrid** — total test errors: 8. Most frequent misclassifications:
| True | Predicted | Count |
|---|---|---|
| Edge-Ring | Edge-Loc | 2 |
| Local | Scratch | 2 |
| Random | Near-Full | 2 |
| Edge-Loc | Edge-Ring | 1 |
| Near-Full | Random | 1 |

Focus classes (Local, Edge-Loc, Donut, Scratch) per-class numbers are in `results/error_analysis.json` and `results/per_class_detail.csv`.

## 13. Rotation Robustness Evaluation

| Model | Test rotation | Accuracy | Macro F1 |
|---|---|---|---|
| baseline | 0° | 0.9459 | 0.9449 |
| baseline | 90° | 0.9473 | 0.9464 |
| baseline | 180° | 0.9416 | 0.9401 |
| baseline | 270° | 0.9444 | 0.9432 |
| rotation | 0° | 0.9487 | 0.9479 |
| rotation | 90° | 0.953 | 0.9524 |
| rotation | 180° | 0.9516 | 0.9509 |
| rotation | 270° | 0.9573 | 0.9568 |
| hybrid | 0° | 0.9886 | 0.9886 |
| hybrid | 90° | 0.245 | 0.1749 |
| hybrid | 180° | 0.2336 | 0.1505 |
| hybrid | 270° | 0.9658 | 0.965 |
| hybrid_rot | 0° | 0.9815 | 0.9814 |
| hybrid_rot | 90° | 0.9858 | 0.9857 |
| hybrid_rot | 180° | 0.9872 | 0.9871 |
| hybrid_rot | 270° | 0.9886 | 0.9886 |

Both models were evaluated on EXACTLY the same transformed test images (torch.rot90 on identical preprocessed tensors). Example grid: `plots/rotation_comparison/rotation_examples.png`.

## 14. Mixed Optimization (PART 7)

| Model | Params | Test acc | Macro F1 |
|---|---|---|---|
| hybrid_rot | 626217 | 0.9815 | 0.9814 |
| mixed_cr_rot | 6329 | 0.9131 | 0.9117 |

- Experiment A (channel reduction + rotation): `mixed_cr_rot` (8/16/32 channels + rotation augmentation).
- Experiment B (hybrid + token pruning): retention variants of `hybrid` (section 8).
- Experiment C (hybrid + pruning + rotation): `hybrid_rot` + `hybrid_rot_tp*` checkpoints.
- Experiment D (best practical combination): decided from the tables above — see experiment_summary.md notes.

## 15. Limitations

- Single dataset (WM-811K-style wafer maps), 9 classes, 20 epochs per model, single seed per configuration — no error bars over repeated runs.
- Token pruning is inference-time (post-training); pruning-aware training could recover more accuracy at low retention.
- GPU latency measured on one GPU (RTX 5090) with model-only timing; end-to-end latency is dominated by data loading in production.
- The hybrid model has MORE parameters than the baseline CNN; it is an accuracy/robustness trade-off study, not a compression method.

## 16. Conclusion and Target Achievement

# Experiment Summary — targets vs. actual

| Target | Threshold | Best achieved | Status |
|---|---|---|---|
| Parameter reduction (vs baseline) | 20.0 | 42.86 | ACHIEVED |
| Inference latency reduction (bs=1, model-only) | 20.0 | 8.81 | NOT MET |
| Inference latency reduction (bs=16, CNN candidates) | 20.0 | 43.41 | ACHIEVED |
| Accuracy degradation of recommended model (pp) | 2.0 | -0.72 | ACHIEVED |
| Macro-F1 degradation of recommended model (pp) | 2.0 | -0.7 | ACHIEVED |
| Worst per-class Recall degradation (pp) | 3.0 | 14.1 | NOT MET |

Notes:
Best param-reduction candidate: opt_a (42.86%, accuracy drop 0.72 pp)
- Inference latency reduction (bs=1, model-only): target 20.0, actual 8.81
Fastest model (bs=1): opt_b (0.0942 ms/img vs baseline 0.1033 ms/img, 8.8% reduction). At bs=1 these sub-0.1ms models are dominated by kernel-launch overhead, not compute.
Fastest CNN (bs=16): opt_b (0.0116 ms/img vs baseline 0.0205 ms/img, 43.4% reduction)
Recommended optimized model: opt_a
- Worst per-class Recall degradation (pp): target 3.0, actual 14.1
Worst class drop: Edge-Loc in opt_a (14.10 pp)


_All results in this report were produced by the executed scripts in `src/`; reproduce with the commands listed in the project README._
