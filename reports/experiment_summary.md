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
