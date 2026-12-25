# Phase 5 獨立稽核報告（Stage 10）

- **產生時間**：2026-12-25T19:07:23+08:00 (CST, UTC+8)
- **腳本**：`phase5/scripts/p5_audit.py`（獨立重算；P1–P3 唯讀）
- **結果档**：`phase5/audits/p5_audit.json`、`phase5/audits/p5_audit.log`

## 稽核結果摘要

| 結果 | 數量 |
|---|---|
| PASS | 19 |

**結案判斷：READY WITH DOCUMENTED LIMITATIONS**

## 稽核項明细

| ID | 稽核項 | 結果 | 關鍵證據 |
|---|---|---|---|
| A01 | P1–P3 原始 artifacts 未被修改 | PASS | {"tracked_modifications": [], "untracked_outside_phase5": ["phase4/results/p2_feats_Center.npz", "phase4/results/p2_feats_Donut.npz", "phase4/results/p2_feats_E |
| A02 | Baseline SHA256 一致（P3 inventory 64 檔重算） | PASS | {"n": 64, "mismatches": []} |
| A03 | P3 九個變體 checkpoint SHA256 一致 | PASS | {"n_variants_with_path": 9, "mismatches": []} |
| A04 | Dataset 數量與類別資訊一致 | PASS | {"train": 5607, "valid": 702, "test": 702, "classes": 9} |
| A05 | P5 Inventory 完整（HEAD/索引/SHA/缺漏） | PASS | {"head_ok": true, "n_index": 25, "missing": []} |
| A06 | Cross-phase consistency 結果一致（含 X3 独立重算） | PASS | {"n_checks": 14, "consistent": 13, "not_available": 1, "acc_recomputed": 0.985755, "acc_p3_recomputed": 0.985755} |
| A07 | Model selection 結果可重現 | PASS | {"top_acc_tied": ["e3_pruned_conv_10pct_ft", "e4a_pruned_fp16", "e4b_pruned_dynint8"], "smallest_accepting": "e4a_pruned_fp16", "acc": 0.9929} |
| A08 | Best Accuracy 選擇規則正確（valid-based、無 test 输入） | PASS | {"rule": "pre-registered: highest post-FT valid acc within FP32-0.5pp band; tie-break lower param fraction; no test input", "selected": "conv_10pct", "rule_pick |
| A09 | Best Compression 數據正確（CR 自 disk 重算） | PASS | {"cr_recomputed": 2.0748, "cr_recorded": 2.0748, "e4a_bytes": 1258007, "manifest_match": true} |
| A10 | Best Deployment 選擇有證據支持（cls+OOD+latency 全 PASS） | PASS | {"cls": true, "ood_auroc": 0.8874, "ood_tpr": 0.6097, "gpu_bs1_speedup": 0.9691} |
| A11 | Benchmark 數據與原始結果一致（含 B8 P1 引用核對） | PASS | {"median_mismatches": [], "B8": "CONSISTENT"} |
| A12 | OOD AUROC 數據一致（aggregate + fold-mean 重算） | PASS | {"mismatches": []} |
| A13 | Research Claim Registry 完整（C1–C8、verdict/證據/限制） | PASS | {"ids": ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"], "summary": {"SUPPORTED": 8, "PARTIALLY SUPPORTED": 0, "NOT SUPPORTED": 0, "INSUFFICIENT EVIDENCE": 0}} |
| A14 | 最終研究報告章節完整（27 節） | PASS | {"sections_found": 27} |
| A15 | 報告表格與數據引用正確（表 1–20、關鍵數字、無 nan/None） | PASS | {"tables": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20], "nums_ok": true, "clean": true} |
| A16 | 圖表檔案存在且可讀（8 張 PNG + 報告引用） | PASS | {"bad": [], "all_referenced": true} |
| A17 | Git 狀態與最終交付檔案完整 | PASS | {"missing": [], "head": "d9a5b19", "tracked_mods": 0, "note": "p5_final_audit_report / p5_audit.json / .log 由本稽核此次執行產生（自查時尚未落盤，故不列入 missing）"} |
| A18 | P5 results JSON 無 NaN/Infinity（補充檢查） | PASS | {"bad": []} |
| A19 | P5 新檔案僅位於 phase5/（補充檢查） | PASS | {"new_outside_phase5": [], "known_preexisting_untracked": ["phase4/results/p2_feats_Center.npz", "phase4/results/p2_feats_Donut.npz", "phase4/results/p2_feats_E |

## 未解決問題

- 無 FAIL 項目。
- NOT_AVAILABLE 項目（如實保留、未偽裝為 PASS）：P1 未記錄 per-class recall（X7）；per-class unknown TPR 未於 P2/P3 記錄；P3 未儲存未舍口 OOD 中间值（parity 精確重現受限記錄精度）。
- NOT_SUPPORTED：GPU INT8（E2c 實測）；NOT_EXECUTED：E5 KD/QAT（觸發条件未達成）。

## 研究限制（結案仍須於論文揭露）

1. 單一資料集／单一协议，結論不得外推。
2. GPU INT8 不支援；INT8 部署評估僅限 CPU。
3. Static INT8 OOD 退化（分類-OOD 解離，C6）。
4. OOD 改善幅度小且 fold-mixed（非一致改善）。
5. E5（KD/QAT）未執行。
6. CPU 高 session CV；FT 种子单一（seed=42）。

## 是否具備結案條件

- **READY WITH DOCUMENTED LIMITATIONS**：17+2 項稽核中 FAIL=0；P1–P3 原始成果未被修改；所有 P5 數字可追溯至具名 artifacts；負面結果與缺失資料如實保留。研究實驗與驗證工作可結案；論文撰寫須揭露上述限制。
