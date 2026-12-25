# Phase 5 Stage 2 — P1–P3 跨階段數據一致性驗證

- **產生時間**：2026-12-25T18:22:09+08:00 (CST, UTC+8)
- **腳本**：`phase5/scripts/p5_cross_phase_check.py`（唯讀；所有指標自原始 artifacts 重算，不信任摘要）

## 總結：CONSISTENT — 13/14 CONSISTENT，0 REVIEW/INCONSISTENT，1 NOT_AVAILABLE

## 檢查明細

| ID | 檢查 | 狀態 | 關鍵數據 | 證據路徑 |
|---|---|---|---|---|
| X1 | class-to-index mapping identical (P1 vs P3) | CONSISTENT | {"P1_classes": ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Local", "Near-Full", "Normal", "Random", "Scratch"], "P3_classes": ["Center", "Donut", "E | phase4/results/p1_consistency.json; phase5/scripts/p5_lib.py (CLASSES, from P2/P3 frozen records) |
| X2 | test split size identical | CONSISTENT | {"P1_n_test": 702, "P3_n_test": 702} | phase4/results/p1_consistency.json; phase4/p3/results/compression/fp32_baseline_test_logits.pt |
| X3 | test accuracy recomputed from raw logits (P1 vs P3) | CONSISTENT | {"P1_acc_recomputed": 0.985755, "P3_acc_recomputed": 0.985755, "P1_recorded": 0.9857549857549858, "P3_recorded": 0.9858, "P1_recorded_vs_recomputed_di | phase4/results/p1_eager_logits.npy; phase4/p3/results/compression/fp32_baseline_test_logits.pt; phase4/results/p1_consis |
| X4 | macro F1 recomputed (P1 vs P3) | CONSISTENT | {"P1_f1_recomputed": 0.985697, "P3_f1_recomputed": 0.985697, "P1_recorded": 0.9856974137685641, "P3_recorded": 0.9857} | phase4/results/p1_eager_logits.npy; phase4/p3/results/compression/fp32_baseline_test_logits.pt |
| X5 | logit-level diff P1(eager, MHA-fastpath ON) vs P3(E0, fastpath OFF) — backend numerical difference | CONSISTENT_EXPECTED_NUMERICAL_DIFF | {"logit_mae": 0.00014476695673757808, "logit_max_abs_diff": 0.0010726749897003174, "prediction_agreement": 1.0, "note": "P1 ran with MHA fastpath ON;  | phase4/results/p1_eager_logits.npy; phase4/p3/results/compression/fp32_baseline_test_logits.pt; phase4/p3/results/freeze |
| X6 | per-class recall / worst-class (P3 recomputed vs recorded) | CONSISTENT | {"recomputed": [1.0, 1.0, 0.9744, 1.0, 0.9872, 0.9744, 1.0, 0.9359, 1.0], "recorded_keys": "class names", "recorded": {"Center": 1.0, "Donut": 1.0, "E | phase4/p3/results/compression/fp32_baseline_test_logits.pt; phase4/p3/results/classification/fp32_baseline_test.json |
| X7 | P1 per-class recall availability | NOT_AVAILABLE | {"note": "P1 consistency artifact records accuracy/macro-F1 only; per-class recall was not recorded in P1 — NOT fabricated here. P3 E0 records full pe | phase4/results/p1_consistency.json |
| X8 | LOCO 9-fold mapping identical (P2 vs P3 fp32_cache) | CONSISTENT | {"P2_order": ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Local", "Near-Full", "Normal", "Random", "Scratch"], "P3_order": ["Center", "Donut", "Edge- | phase4/results/p2_phase1_results.json; phase4/p3/results/ood/folds/fp32_cache__*.json |
| X9 | known/unknown test counts identical per fold | CONSISTENT | {"mismatched_folds": [], "example_Center": {"known": 624, "unknown": 78}} | phase4/results/p2_phase1_results.json; phase4/p3/results/ood/folds/fp32_cache__Center.json |
| X10 | feature representation dimensions (P2 cache vs P3 re-extract) | CONSISTENT | {"dims": {"cls": {"P2": 128, "P3_fp16": 128}, "gap": {"P2": 128, "P3_fp16": 128}, "penult": {"P2": 128, "P3_fp16": 128}, "concat": {"P2": 256, "P3_fp1 | phase4/results/p2_feats_Center.npz; phase4/p3/results/ood/p3_ood_feats_Center_fp16.npz |
| X11 | P2 internal: metrics recomputed from RAW score dumps vs P2 recorded fold values (rounding-floor check) | CONSISTENT | {"n_comparisons": 540, "max_diff": 4.96582031246362e-05, "beyond_1e-3": [], "expected": "<=5e-5 (P2 fold jsons are round(x,4)); observed differences a | phase4/results/p2_phase1_scores_*.npz; phase4/results/p2_phase1_results.json |
| X12 | P3 fp32_cache recorded vs P2 recorded (parity at recorded precision; P3-reported 3.33e-05 traced to raw data) | CONSISTENT | {"max_metric_diff_P3_vs_P2": 0.0, "max_thr_diff": 0.0, "P3_reported_parity": 3.333333333332966e-05, "n_comparisons": 432, "note": "P3's 3.33e-05 parit | phase4/results/p2_phase1_results.json; phase4/p3/results/ood/folds/fp32_cache__*.json; phase4/p3/results/ood/p3_ood_resu |
| X13 | OOD score direction (higher = more unknown) | CONSISTENT | {"Center_cls_maha_AUROC_recomputed": 0.9124, "note": "AUROC>0.5 on raw dumps confirms direction; P2/P3 share the sign convention (score = distance-lik | phase4/results/p2_phase1_scores_Center.npz |
| X14 | known-class accuracy per fold (P2 vs P3) | CONSISTENT | {"mismatched": []} | phase4/results/p2_phase1_results.json; phase4/p3/results/ood/folds/fp32_cache__*.json |

## 分類一致性重點（P1 vs P3 E0）

- P1 eager logits（MHA fastpath ON）與 P3 E0 logits（fastpath OFF）prediction agreement = 1.0；logit max|Δ| = 1.073e-03 — 環境/backend 造成的數值差異，預測層面無影響。
- P1 未記錄 per-class recall（X7：NOT_AVAILABLE，未補造）；P3 E0 記錄完整 per-class recall 並經重算驗證（X6）。

## OOD parity 重點（P2 vs P3）

- P2 raw dumps 重算 vs P2 記錄值 max diff = 4.97e-05（4 位小數舍入粒度內 → 原始數據與記錄一致）。
- P3 fp32_cache 記錄 vs P2 記錄 max diff = 0.00e+00（≤1e-4）；P3 回報的 3.33e-05 parity 與舍入粒度一致（P3 未儲存未舍入口中間值，精確重現受限於記錄精度 — 如實標記）。
- fold mapping、known/unknown counts、feature dims、score 方向、known-class accuracy 全部欄位級驗證通過。

## 矛盾記錄

- 無未解釋矛盾。所有差異均標註來源與分類（舍入粒度 / backend 數值差異 / NOT_AVAILABLE）。

- 機器可讀結果：`phase5/results/cross_phase_consistency.json`。
