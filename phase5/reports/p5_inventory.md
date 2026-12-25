# Phase 5 Stage 1 — Repository 與研究成果盤點

- **產生時間**：2026-12-25T18:09:19+08:00 (CST, UTC+8)
- **腳本**：`phase5/scripts/p5_inventory.py`（read-only；所有數字重算或引用具名 artifact）

## 1. Git 基線

| 項目 | 值 |
|---|---|
| Branch | main |
| HEAD | d9a5b191ad4b5a5734e7d8184c72de50aca26849 |
| HEAD == d9a5b19 | ✅ |
| Tracked modifications | 0 |
| Untracked entries | 10 |

## 2. Checkpoint SHA256（重算）

- P3 inventory baseline：**64/64** 檔案重算比對，mismatch = **0**（evidence_status: MEASURED）
- P3 freeze manifest 變體 checkpoint：**9** 重算比對，mismatch = **0**

| Checkpoint | SHA256 (前16) | Size (B) |
|---|---|---|
| phase3/models/ms_nose_rot_caug_best.pth | 80560da85838042e | 2610079 |
| phase3/models/e7_caug_best.pth | 1b1a3b511069f08b | 2627833 |
| phase3/models/loco_v3_Center_best.pth | b125efd45a98e4b5 | 2623879 |
| phase3/models/loco_v3_Donut_best.pth | 1f077c0d565eae95 | 2623813 |
| phase3/models/loco_v3_Edge-Loc_best.pth | 9d63ee5c6d407cd5 | 2624011 |
| phase3/models/loco_v3_Edge-Ring_best.pth | 32822cc3aac81b58 | 2624141 |
| phase3/models/loco_v3_Local_best.pth | 06b5b8bfdb4daf11 | 2623813 |
| phase3/models/loco_v3_Near-Full_best.pth | 0d60cf49acac08ab | 2624141 |
| phase3/models/loco_v3_Normal_best.pth | a6eebfb225f35077 | 2623879 |
| phase3/models/loco_v3_Random_best.pth | 238634e7fe75e38a | 2623879 |
| phase3/models/loco_v3_Scratch_best.pth | 0e73ad91a4e040b7 | 2623945 |

## 3. 目錄 / 報告 / 設定 / Log 盤點

| 項目 | 狀態 |
|---|---|
| phase4/results | PRESENT |
| phase4/src | PRESENT |
| phase4/p3 | PRESENT |
| phase4/p3/scripts | PRESENT |
| phase4/p3/results | PRESENT |
| phase4/p3/checkpoints | PRESENT |
| phase4/p3/calibration | PRESENT |
| phase4/p3/logs | PRESENT |
| phase4/p3/audits | PRESENT |
| phase4/reports | PRESENT |
| phase1 | PRESENT |
| phase2 | PRESENT |
| phase3 | PRESENT |
| data | PRESENT |

| 報告 | 路徑 | 狀態 |
|---|---|---|
| P1 report | phase4/reports/p1_inference_validation_zh_TW.md | PRESENT |
| P2 protocol design | phase4/reports/p2_phase3_protocol_design_zh_TW.md | PRESENT |
| P2 final report | phase4/reports/p2_phase3_final_report_zh_TW.md | PRESENT |
| P3 design | phase4/reports/p3_compression_design_zh_TW.md | PRESENT |
| P3 results | phase4/reports/p3_compression_results_zh_TW.md | PRESENT |

## 4. 資料集 split 與類別分布

| Split | Total | Classes |
|---|---|---|
| train | 5607 | 9 |
| valid | 702 | 9 |
| test | 702 | 9 |

Per-class（test）：Center=78, Donut=78, Edge-Loc=78, Edge-Ring=78, Local=78, Near-Full=78, Normal=78, Random=78, Scratch=78

## 5. 架構 ↔ Checkpoint 角色對應

- **分類模型**：`phase3/models/ms_nose_rot_caug_best.pth`（HybridMS，use_se=False，9 類）— P1 推論驗證、P3 E0–E5 分類。
- **OOD fold 模型**：`phase3/models/loco_v3_{fold}_best.pth` ×9（use_se=True，8 類，LOCO held-out 移除+標籤重映射）— P2 OOD、P3 OOD 矩陣。
- **備選模型**：`phase3/models/e7_caug_best.pth`（P3 設計備選，未用於 P3 結果）。

## 6. P3 Freeze 與 Audit 狀態

- Freeze manifest：`phase4/p3/results/freeze_manifest.json`（frozen_at=2026-12-25T14:04:48，git=2e63778，12 變體）
- P3 Audit：**PASS** {'PASS': 20, 'FAIL': 0, 'WARN': 0}（`phase4/p3/audits/p3_audit.json`）

## 7. Artifact 可讀性抽查

| Artifact | 狀態 |
|---|---|
| phase4/results/p1_consistency.json | READABLE |
| phase4/results/p2_phase1_results.json | READABLE |
| phase4/p3/results/freeze_manifest.json | READABLE |
| phase4/p3/results/classification/p3_test_evaluation.json | READABLE |
| phase4/p3/results/ood/p3_ood_results.json | READABLE |
| phase4/p3/results/benchmark/p3_benchmark_results.json | READABLE |
| phase4/p3/audits/p3_audit.json | READABLE |
| phase4/results/p2_phase1_scores_Center.npz | READABLE (28 keys) |
| phase4/p3/results/ood/p3_ood_scores_Center_fp16.npz | READABLE (29 keys) |
| phase4/results/p2_feats_Center.npz | READABLE (17 keys) |

## 8. 實驗索引（摘要）

共 **25** 項：EXECUTED=22, NOT_EXECUTED=2, NOT_SUPPORTED=1

| ID | Phase | Split | 關鍵指標 | 狀態 | Result path |
|---|---|---|---|---|---|
| P1-CONSIST | P1 | test | {"accuracy": 0.9857549857549858, "macro_f1": 0.9856974137685641, "n_test": 702} | EXECUTED | phase4/results/p1_consistency.json |
| P1-LAT-S1 | P1 | n/a (timing) | {"sessions": 1} | EXECUTED | phase4/results/p1_session1_latency.json |
| P1-LAT-S2 | P1 | n/a (timing) | {"sessions": 2} | EXECUTED | phase4/results/p1_session2_latency.json |
| P1-LAT-S3 | P1 | n/a (timing) | {"sessions": 3} | EXECUTED | phase4/results/p1_session3_latency.json |
| P1-VAL | P1 | n/a (validation) | {"verdicts": "see artifact"} | EXECUTED | phase4/results/p1_inference_validation.json |
| P2-PH1-OOD | P2 | test (per-fold known/unknown) | {"auroc_cls_maha_per_fold": [0.9124, 0.9666, 0.8079, 0.7336, 0.9863, 0.9472, 0.6366, 0.942 | EXECUTED | phase4/results/p2_phase1_results.json |
| P2-PH2 | P2 | per-fold | {"see artifact": ""} | EXECUTED | phase4/results/p2_phase2_results.json |
| P2-PH3 | P2 | per-fold | {"see artifact": ""} | EXECUTED | phase4/results/p2_phase3_protocols_results.json |
| P3-CLS-_fp32_consistency | P3 | test (single frozen pass) | {"accuracy": null, "macro_f1": null, "worst_class_recall": null} | EXECUTED | phase4/p3/results/classification/_fp32_consistency_test.json |
| P3-CLS-e1a_fp16_autocast | P3 | test (single frozen pass) | {"accuracy": 0.9858, "macro_f1": 0.9857, "worst_class_recall": 0.9359} | EXECUTED | phase4/p3/results/classification/e1a_fp16_autocast_test.json |
| P3-CLS-e1a_fp16_cast | P3 | test (single frozen pass) | {"accuracy": 0.9858, "macro_f1": 0.9857, "worst_class_recall": 0.9359} | EXECUTED | phase4/p3/results/classification/e1a_fp16_cast_test.json |
| P3-CLS-e1b_bf16_autocast | P3 | test (single frozen pass) | {"accuracy": 0.9858, "macro_f1": 0.9857, "worst_class_recall": 0.9359} | EXECUTED | phase4/p3/results/classification/e1b_bf16_autocast_test.json |
| P3-CLS-e1b_bf16_cast | P3 | test (single frozen pass) | {"accuracy": 0.9858, "macro_f1": 0.9857, "worst_class_recall": 0.9359} | EXECUTED | phase4/p3/results/classification/e1b_bf16_cast_test.json |
| P3-CLS-e2a_dynamic_int8 | P3 | test (single frozen pass) | {"accuracy": 0.9858, "macro_f1": 0.9857, "worst_class_recall": 0.9359} | EXECUTED | phase4/p3/results/classification/e2a_dynamic_int8_test.json |
| P3-CLS-e2b_static_fx_conv_only | P3 | test (single frozen pass) | {"accuracy": 0.9843, "macro_f1": 0.9843, "worst_class_recall": 0.9359} | EXECUTED | phase4/p3/results/classification/e2b_static_fx_conv_only_test.json |
| P3-CLS-e2b_static_fx_full | P3 | test (single frozen pass) | {"accuracy": 0.9843, "macro_f1": 0.9843, "worst_class_recall": 0.9359} | EXECUTED | phase4/p3/results/classification/e2b_static_fx_full_test.json |
| P3-CLS-e3_pruned_conv_10pct_ft | P3 | test (single frozen pass) | {"accuracy": 0.9929, "macro_f1": 0.9929, "worst_class_recall": 0.9615} | EXECUTED | phase4/p3/results/classification/e3_pruned_conv_10pct_ft_test.json |
| P3-CLS-e4a_pruned_fp16 | P3 | test (single frozen pass) | {"accuracy": 0.9929, "macro_f1": 0.9929, "worst_class_recall": 0.9615} | EXECUTED | phase4/p3/results/classification/e4a_pruned_fp16_test.json |
| P3-CLS-e4b_pruned_dynint8 | P3 | test (single frozen pass) | {"accuracy": 0.9929, "macro_f1": 0.9929, "worst_class_recall": 0.9615} | EXECUTED | phase4/p3/results/classification/e4b_pruned_dynint8_test.json |
| P3-CLS-e4c_pruned_fxstatic | P3 | test (single frozen pass) | {"accuracy": 0.9915, "macro_f1": 0.9915, "worst_class_recall": 0.9615} | EXECUTED | phase4/p3/results/classification/e4c_pruned_fxstatic_test.json |
| P3-CLS-fp32_baseline | P3 | test (single frozen pass) | {"accuracy": 0.9858, "macro_f1": 0.9857, "worst_class_recall": 0.9359} | EXECUTED | phase4/p3/results/classification/fp32_baseline_test.json |
| P3-E2C-GPU-INT8 | P3 | n/a | {} | NOT_SUPPORTED | phase4/p3/results/compression/p3_quant_probe.json |
| P3-E5-KD-QAT | P3 | n/a | {} | NOT_EXECUTED | phase4/p3/results/classification/e5_training_decision.json |
| P3-E3-HEAD-PRUNE | P3 | n/a | {} | NOT_EXECUTED | phase4/p3/results/compression/p3_e3_pruning.json |
| P3-AUDIT | P3 | n/a | {"verdict": "PASS", "counts": {"PASS": 20, "FAIL": 0, "WARN": 0}} | EXECUTED | phase4/p3/audits/p3_audit.json |

## 9. 缺少 / 注意事項

- Missing artifacts：無
- `phase4/results/p2_feats_*.npz`（9 檔）為 P2 特徵快取，**untracked**（P2 先例：不提交快取）；存在於 disk、可讀。
- `phase4/p3/results/ood/p3_ood_feats_*.npz`（~1.3 GB）為可再生快取，經 `.gitignore` 排除提交；存在於 disk。
- 完整機器可讀索引：`phase5/results/p5_inventory.json`。
