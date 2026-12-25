# 晶圓表面缺陷檢測之 Hybrid CNN-Transformer 模型：推論驗證、OOD 偵測與模型壓縮之整合研究報告

**Phase 5 — 最終研究驗證與論文成果交付（繁體中文正式研究報告）**

- 產生時間：2026-12-25T18:56:03+08:00 (CST, UTC+8)
- 產生腳本：`phase5/scripts/p5_report_generator.py`（所有表格與數字由腳本自凍結 artifacts 生成，非手打）
- 資料來源：P1/P2/P3 唯讀 artifacts + `phase5/results/*.json`

## 1. 中文摘要

本研究以自製晶圓表面缺陷資料集（9 類，train 5607／valid 702／test 702）為對象，圍繞 Hybrid CNN-Transformer 分類模型（646,953 參數、1.30 GFLOPs@bs1）完成三階段研究：(1) P1 推論一致性與效能驗證——torch.compile 各模式與 eager 之預測一致性達 1.000000，test accuracy 0.9858、macro F1 0.9857；(2) P2 無監督 OOD 偵測——LOCO 9-fold 設計下 Mahalanobis（CLS 表徵）平均 AUROC 0.8798、TPR@FPR5 0.5954；(3) P3 模型壓縮與量化——FP16/BF16 weight-cast、Dynamic/Static INT8、structured pruning 與組合壓縮共 12 變體，經預登記驗收門檻與獨立 Audit（20/20 PASS）驗證。P3 最終選擇：Best Accuracy Retention = Pruned-10%+FT（test 0.9929）、Best Compression 與 Best Deployment = Pruned+FP16（1.200 MiB、壓縮率 2.07x、OOD AUROC 0.8874）。P5 跨階段一致性驗證（14 項檢查，13 項 CONSISTENT、1 項 NOT_AVAILABLE）確認 P1–P3 數據無矛盾；OOD 矩陣最高 AUROC 為 Pruned+Dynamic INT8（0.8891），但 fold 級分析顯示其優勢為混合分布（5 勝 4 負），不構成全面改善結論。八項研究主張（C1–C8）經證據驗證全數 SUPPORTED（各附範圍與限制）。本研究限制包含：單一資料集、GPU INT8 不支援、Static INT8 之 OOD 退化等，均如實記錄。

## 2. English Abstract

This study presents an integrated investigation of a hybrid CNN-Transformer model for wafer surface defect detection, covering inference validation (P1), unsupervised out-of-distribution (OOD) detection under leave-one-class-out (LOCO) protocol (P2), and model compression & quantization (P3), consolidated by a final cross-phase verification (P5). On a 9-class wafer defect dataset (702 test images), the baseline achieves 0.9858 accuracy and 0.9857 macro F1 with 646,953 parameters. P2 establishes a Mahalanobis OOD baseline (mean AUROC 0.8798, TPR@FPR5 0.5954). P3 evaluates 12 compression variants under pre-registered acceptance gates with an independent audit (20/20 PASS): Pruned+FP16 attains the smallest fully-accepting checkpoint (1.200 MiB, 2.07x compression) with OOD AUROC 0.8874; Pruned+Dynamic INT8 reaches the matrix-maximum OOD AUROC 0.8891 (fold-mixed, not a uniform improvement). P5 verifies cross-phase data consistency (13/14 checks CONSISTENT), re-derives the three model-selection conclusions from frozen artifacts, and registers eight evidence-backed research claims (all SUPPORTED with stated scope). Negative results (Static INT8 OOD degradation, autocast latency failure, GPU INT8 non-support) are retained as measured.

## 3. 研究背景與動機

晶圓表面缺陷檢測是半導體製造質量控制的關鍵環節。深度學習模型在產線部署下面臨三重約束：(1) 推論延遲與成本——需要在有限算力（邊緣 GPU/CPU）上達到可接受的延遲；(2) 模型大小——部署載體的存儲與帶寬限制；(3) 未知缺陷類型——分類模型對訓練時未見過的新缺陷（OOD）應能被偵測而非強行歸類。本研究圍繞這三重約束，先驗證模型推論的正確性與效能（P1），再建立無監督 OOD 偵測能力（P2），最後系統研究壓縮與量化對分類、OOD、延遲、內存的複合影響（P3），並以跨階段一致性驗證整合為論文級成果（P5）。

## 4. 研究問題與目標

**P1（推論驗證）**：torch.compile 各模式是否保持預測一致？latency/memory 為何？

**P2（OOD 偵測）**：在 LOCO 協議下，何種表徵×距離組合的 OOD 偵測能力最佳？閾值如何不觸碰 test 地建立？

**P3（壓縮與量化；RQ1–RQ5）**：

- RQ1：不同壓縮方法能否有效降低參數量與 checkpoint 大小？
- RQ2：FP16/BF16/INT8 精度轉換是否影響分類準確度？
- RQ3：量化與剪枝能否改善實際 GPU/CPU 推論速度與記憶體？
- RQ4：壓縮後模型是否仍保有原始模型的 OOD 偵測能力？
- RQ5：何種壓縮方案在分類、大小、速度、OOD 間具有最佳整體效益？

**P5（整合驗證）**：跨階段數據是否一致？模型選擇是否可自 artifacts 重現？研究主張是否全部有證據支持？

## 5. 整體研究架構

| 階段 | 內容 | 關鍵產出 | Git commit |
|---|---|---|---|
| P1 | 推論一致性與效能驗證 | eager/compile 一致性、latency sessions | `f89c4d9` 前基線 |
| P2 | OOD Detection（LOCO 9-fold） | Mahalanobis/KNN/Cosine × 4 表徵、9-fold 協議 | `f89c4d9` |
| P3 | 模型壓縮與量化（E0–E5） | 12 變體、OOD 矩陣、benchmark、Audit 20/20 | 設計 `2e63778`→凍結 `c369a7d`→最終 `d9a5b19` |
| P5 | 跨階段驗證與論文交付 | 一致性/選擇/benchmark/OOD/主張/報告/audit | 本階段 commit（待建立） |

**唯讀紀律**：P1–P3 所有原始程式碼、結果、checkpoint 保持唯讀；P5 新檔案僅位於 `phase5/` 與標記為 P5 的 `phase4/reports/` 檔案；所有新數字由腳本自原始 artifacts 重算或引用（具名路徑）。

## 6. Dataset 與資料前處理

資料集：晶圓表面缺陷 9 類（Center, Donut, Edge-Loc, Edge-Ring, Local, Near-Full, Normal, Random, Scratch）。前處理：`Resize((224,224)) + ToTensor`，所有模型一致（`src/common.py`，引用）；無 Normalize 步驟（如實記錄）。

**表 1**：資料集 split 與類別分布（來源：`phase5/results/p5_inventory.json`，disk 重算）

| Split | Total | Classes |
|---|---|---|
| train | 5607 | 9 |
| valid | 702 | 9 |
| test | 702 | 9 |

Per-class（test）：Center=78, Donut=78, Edge-Loc=78, Edge-Ring=78, Local=78, Near-Full=78, Normal=78, Random=78, Scratch=78

LOCO 設計：每 fold 以 8 類訓練（held-out 類為 unknown）；known/unknown test 比例見表 11 註（每 fold known 624／unknown 78）。

## 7. Hybrid CNN-Transformer 模型架構

（引用：`phase4/reports/p3_compression_design_zh_TW.md` §架構，實際讀自 `src/research_models.py`）

- **CNN backbone**：3→32→64→96→128（3×3 conv + ReLU + MaxPool，b4 無 pool）→ 28×28
- **FPN-style lateral**：lat2(64→128)、lat3(96→128)，1×1；三尺度 fused map → (B,128,14,14)；可選 SE channel attention
- **Tokenisation**：196 tokens + cls token = 197；proj Linear(128→128) + learnable pos_embed(197×128)
- **Transformer encoder**：3 層、d_model=128、nhead=4、dim_feedforward=256、dropout=0.1、norm_first、GELU
- **Head**：LayerNorm → Linear(128→num_classes)
- **輸入**：224×224×3；**參數**：646,953（分類模型 use_se=False）；**FLOPs**：1,301,350,656（bs1，MEASURED）
- **OOD fold 模型**：use_se=True、8 類（LOCO held-out 移除+標籤重映射）— 與分類模型角色不同，分別評估。

## 8. Baseline Classification

**表 2**：P1 推論一致性（來源：`phase4/results/p1_consistency.json`、`phase5/results/cross_phase_consistency.json` X3/X4/X5）

| 項目 | 值 |
|---|---|
| eager test accuracy（重算） | 0.985755 |
| P3 E0 test accuracy（重算） | 0.985755 |
| eager macro F1 | 0.985697 |
| P1(eager, fastpath ON) vs P3(fastpath OFF) logit max|Δ| | 1.07e-03 |
| prediction agreement | 1.0 |

**表 3**：P3 E0 FP32 baseline（來源：`phase4/p3/results/classification/fp32_baseline_test.json`、`p3_e0_baseline.json`）

| 指標 | 值 |
|---|---|
| test accuracy | 0.9858 |
| test macro F1 | 0.9857 |
| worst-class recall | 0.9359 |
| parameters | 646953 |
| FLOPs (bs1) | 1301350656 |
| checkpoint size (B) | 2610079 |
| valid accuracy (e0_valid.json) | 0.9886 |

P1 與 P3 E0 為同一模型、同一 test split：accuracy/F1 重算完全一致（X3/X4 CONSISTENT）；logit 級差異（max|Δ| 1.07e-03）來自 MHA fastpath ON/OFF 的 backend 數值差異，預測一致率 1.0（X5，如實記錄）。

## 9. 模型效能最佳化（P1）

（引用：`phase4/reports/p1_inference_validation_zh_TW.md`）
- torch.compile 模式（default／reduce-overhead／max-autotune 等）與 eager 之 argmax agreement = 1.000000（702/702，0 flips）；accuracy/macro F1 無損。
- bs1 compile speedup 最高 2.713×（max-autotune）；三 session 穩定（CV ≤ 0.60%）。
- compile cold vs warm 分開記錄（cold 成本如實標註）。
- P3 benchmark 沿用 P1 protocol（zones A/B/C warm-up、CUDA events + one sync、MHA fastpath OFF）以維持跨階段可比。

## 10. OOD Detection 方法（P2）

（引用：`phase4/results/p2_phase1_results.json` rep_definitions / metric_definitions / protocol）

**表徵（4 種）**：
- `cls`：head input = norm(x[:,0,:]) (Phase-3 anchor)
- `gap`：spatial mean of fused map (post-SE, pre-proj)
- `penult`：norm input = raw cls pre-LayerNorm
- `concat`：[cls; gap] 256-d
**距離/分數（3 種）**：
- `maha`：min-class Mahalanobis, shared within-class cov + ridge 1e-4 (Phase-3 formula exact)
- `knn`：k=10 nearest-neighbor distance, pooled known train bank (Phase-3 formula exact)
- `cosine`：1 - max_c cos_sim(x, class_mean_c)
**協議**：full 9-fold LOCO；閾值僅自 VALID known（q=0.95）建立；test 不用於 tuning；fold 模型復用、無重訓練。分數方向：高分 = 較像 unknown（P5 X13 以 raw dumps 重算驗證，AUROC>0.5）。

## 11. LOCO 9-fold 實驗設計

**表 4**：P2 LOCO 9-fold 設計（來源：`phase4/results/p2_phase1_results.json`）

| Fold (held-out) | Known test | Unknown test | AUROC (cls_maha) | TPR@FPR5 (cls_maha) |
|---|---|---|---|---|
| Center | 624 | 78 | 0.9124 | 0.5769 |
| Donut | 624 | 78 | 0.9666 | 0.8333 |
| Edge-Loc | 624 | 78 | 0.8079 | 0.3718 |
| Edge-Ring | 624 | 78 | 0.7336 | 0.0256 |
| Local | 624 | 78 | 0.9863 | 0.9359 |
| Near-Full | 624 | 78 | 0.9472 | 0.641 |
| Normal | 624 | 78 | 0.6366 | 0.1282 |
| Random | 624 | 78 | 0.9421 | 0.9231 |
| Scratch | 624 | 78 | 0.9854 | 0.9231 |

Aggregated（cls_maha）：AUROC mean 0.8798、TPR@FPR5 mean 0.5954（MEASURED）。P5 X8/X9/X14 驗證 P2 與 P3 fold mapping、known/unknown counts、known-class accuracy 完全一致。

## 12. 模型壓縮與量化（P3 總覽）

E0 FP32 baseline → E1 低精度推論（FP16/BF16 cast 與 autocast）→ E2 INT8（E2a dynamic、E2b static FX PTQ、E2c GPU 探索）→ E3 structured pruning（conv/ffn × 10/20/30%）→ E4 組合壓縮（pruned+fp16／dynint8／fxstatic）→ E5 KD/QAT（觸發條件未達成，NOT EXECUTED，見 §24/§26）。所有變體經預登記驗收門檻（表 10）與凍結後單次 test 協議評估。

**預登記驗收門檻**（`phase4/p3/results/freeze_manifest.json`，frozen BEFORE any test evaluation）：分類 accuracy ≥ FP32−0.5pp、macro F1 ≥ −0.005、worst-class recall ≥ −0.01；OOD mean AUROC ≥ 0.8698、TPR@FPR5 ≥ 0.5754；latency 退化 ≤ 5.0%。

## 13. FP16 / BF16 低精度推論（E1）

**表 5**：E1 低精度結果（來源：`phase4/p3/results/classification/e1_precision.json`、各 `*_test.json`、benchmark json）

| 變體 | test acc | pred agreement | GPU bs1 speedup | latency verdict | OOD verdict |
|---|---|---|---|---|---|
| e1a_fp16_cast | 0.9858 | 1.0 | 0.9999 | PASS | PASS |
| e1b_bf16_cast | 0.9858 | 1.0 | 1.0124 | PASS | PASS |
| e1a_fp16_autocast | 0.9858 | 1.0 | 0.6974 | FAIL | PASS |
| e1b_bf16_autocast | 0.9858 | 1.0 | 0.6967 | FAIL | PASS |

- weight-cast 路徑：分類與 FP32 完全一致（agreement 1.0）、OOD PASS、latency PASS → 可用選項（C2 SUPPORTED）。
- autocast 路徑：分類一致但 GPU latency FAIL（speedup ~0.70）→ 如實記錄為負面結果，排除出選項集。
- BF16 與 FP16 動態範圍不同，結論不互相推論（限制記錄）。

## 14. INT8 量化（E2）

**表 6**：INT8 結果摘要（來源：`p3_quant_probe.json`、`e2_quantization.json`、benchmark json、OOD json）

| 項目 | 結果 | 證據 |
|---|---|---|
| E2a dynamic INT8（CPU） | cls 0.9858 PASS；CPU bs1 speedup 0.9003；OOD AUROC 0.8817 PASS | e2a_dynamic_int8_test.json / benchmark / ood |
| E2b static FX PTQ（CPU） | fx_full cls 0.9843；CPU bs1 speedup 1.4688（加速）；OOD AUROC 0.8445 **FAIL** | e2_quantization.json / benchmark / ood |
| E2c GPU INT8 | dynamic ok=False、static eager ok=False → **NOT SUPPORTED**（CUDA backend 算子缺如＋FX-on-GPU 段錯誤，實測） | p3_quant_probe.json |

- Calibration 規範：僅 train split、class-balanced、seed=42、manifest+SHA256（P3 audit A4 PASS：n=1026、non_train=0）。
- INT8 效益取決於量化方式與 backend（C3 SUPPORTED）：同一目標 dynamic-vs-static、CPU-vs-GPU 方向相反。

## 15. Structured Pruning（E3）

**表 7**：E3 pruning registry（來源：`phase4/p3/results/compression/p3_e3_pruning.json`；valid 為選擇依據，test 未參與）

| 配置 | params | param fraction | FLOPs vs FP32 | valid pre-FT | valid post-FT |
|---|---|---|---|---|---|
| conv_10pct | 619587 | 0.9577 | 0.861 | 0.9573 | 0.9972 |
| conv_20pct | 594318 | 0.9186 | 0.7287 | 0.9573 | 0.9957 |
| conv_30pct | 569390 | 0.8801 | 0.6034 | 0.2735 | 0.9915 |
| ffn_10pct | 626907 | 0.969 | 0.994 | 0.9915 | 0.9943 |
| ffn_20pct | 607632 | 0.9392 | 0.9881 | 0.9915 | 0.9957 |
| ffn_30pct | 587586 | 0.9082 | 0.9821 | 0.9886 | 0.9943 |

- 選擇規則（預登記）：band 內最高 post-FT valid acc、tie-break 較低 param fraction、**無 test 輸入**（`freeze_manifest.json` `e3_selection`；P5 Stage 3 重算驗證 rule_pick_matches_recorded=true）。
- conv_10pct 實際 tensor shape reduction：dims c1=29／c2=58／c3=86（非 masking）；params 646,953→619,587、FLOPs 1.30B→1.12B、ckpt 2,610,079→2,497,499 B（C4 SUPPORTED）。
- Head pruning  architectural 不可行（d_model=128 與 head 維度衝突）— 如實記錄，未執行。
- Fine-tuning 恢復：valid 0.9573→0.9972（+3.99pp；C5 SUPPORTED）；OOD pre-FT diagnostic mean 已接近 post-FT（FT 對 OOD 影響小）。

## 16. Pruning + Quantization 組合（E4）

**表 8**：E4 組合結果（來源：`e4_combined.json`、各 `*_test.json`、OOD combo json、disk sizes）

| 組合 | test acc | worst recall | OOD AUROC | OOD verdict | ckpt (MiB) | CR |
|---|---|---|---|---|---|---|
| Pruned+FP16 | 0.9929 | 0.9615 | 0.8874 | PASS | 1.2 | 2.0748 |
| Pruned+DynINT8 | 0.9929 | 0.9615 | 0.8891 | PASS | 1.777 | 1.4008 |
| Pruned+StaticINT8 | 0.9915 | 0.9615 | 0.8706 | FAIL | 1.849 | 1.3461 |

- E4 選擇規則同 E3（valid-based、無 test 輸入）；conv_10pct 再次當選（post-FT valid 0.9972）。
- Pruned+StaticINT8 OOD FAIL（0.8706／TPR 0.5285）→ 不選為最終方案（驗收門檻優先）；負面結果保留。

## 17. 實驗環境與設定

**表 9**：環境（來源：`phase4/p3/results/freeze_manifest.json` `environment`）

| 項目 | 值 |
|---|---|
| Python | 3.11.17 |
| PyTorch | 2.14.1+cu130 |
| CUDA | 13.0 |
| GPU | NVIDIA GeForce RTX 5090 |
| GPU capability | [12, 0] |
| Driver | 580.196.07 |
| CPU cores | 20 |
| Conda env | mmipVLM（P5 執行環境；manifest 欄位為 null，如實標註） |
| Seed | 42 |
| Git 基線 | HEAD d9a5b19（P3 最終 d9a5b19） |

- 隨機種子：seed=42（common.set_seed）；calibration seed=42、manifest 凍結。
- Test 協議：freeze manifest 存在後才存取 test；每變體單次評估；無重新選擇／參數調整／閾值変更（`test_protocol_declaration`；P3 audit A7 PASS，access log 治理檢查）。

## 18. Classification 結果

**表 10**：12 變體分類 test 總表（來源：`phase4/p3/results/classification/*_test.json`；acceptance 由 P5 自預登記門檻重算）

| 變體 | test acc | macro F1 | worst recall | cls 驗收 | OOD 驗收 |
|---|---|---|---|---|---|
| e1a_fp16_autocast | 0.9858 | 0.9857 | 0.9359 | PASS | n/a |
| e1a_fp16_cast | 0.9858 | 0.9857 | 0.9359 | PASS | PASS |
| e1b_bf16_autocast | 0.9858 | 0.9857 | 0.9359 | PASS | n/a |
| e1b_bf16_cast | 0.9858 | 0.9857 | 0.9359 | PASS | PASS |
| e2a_dynamic_int8 | 0.9858 | 0.9857 | 0.9359 | PASS | PASS |
| e2b_static_fx_conv_only | 0.9843 | 0.9843 | 0.9359 | PASS | n/a |
| e2b_static_fx_full | 0.9843 | 0.9843 | 0.9359 | PASS | FAIL |
| e3_pruned_conv_10pct_ft | 0.9929 | 0.9929 | 0.9615 | PASS | PASS |
| e4a_pruned_fp16 | 0.9929 | 0.9929 | 0.9615 | PASS | PASS |
| e4b_pruned_dynint8 | 0.9929 | 0.9929 | 0.9615 | PASS | PASS |
| e4c_pruned_fxstatic | 0.9915 | 0.9915 | 0.9615 | PASS | FAIL |
| fp32_baseline | 0.9858 | 0.9857 | 0.9359 | PASS | PASS |

![圖 6：12 變體分類 test accuracy（紅線 = FP32 baseline；紅柱 = 超出 −0.5pp band）](../results/figures/p5_cls_accuracy.png)

- Pruned 家族（e3/e4a/e4b）test 0.9929 為全矩陣最高；FP32 baseline 0.9858 經 P1 獨立重現（X3 CONSISTENT）。
- P5 重算驗證：per-class recall／worst-class 與記錄一致（X6）；P1 未記錄 per-class recall（X7 NOT_AVAILABLE，未補造）。

## 19. OOD Detection 結果

**表 11**：OOD 矩陣（cls_maha；來源：三個 P3 OOD json + P5 重算）

| 變體 | AUROC | TPR@FPR5 | AUPR | verdict | 驗收 |
|---|---|---|---|---|---|
| FP32 (P2 cache) | 0.8798 | 0.5954 | 0.6125 | baseline | PASS |
| FP16 cast | 0.8798 | 0.594 | 0.6123 | PASS | PASS |
| BF16 cast | 0.8791 | 0.5897 | 0.6105 | PASS | PASS |
| Dynamic INT8 | 0.8817 | 0.5798 | 0.6099 | PASS | PASS |
| Static INT8 (FX full) | 0.8445 | 0.4103 | 0.4886 | FAIL | FAIL |
| Pruned-10%+FT | 0.8875 | 0.6097 | 0.6432 | PASS | PASS |
| Pruned+FP16 | 0.8874 | 0.6097 | 0.643 | PASS | PASS |
| Pruned+DynINT8 | 0.8891 | 0.5983 | 0.6386 | PASS | PASS |
| Pruned+StaticINT8 | 0.8706 | 0.5285 | 0.5857 | FAIL | PASS |

![圖 1：OOD AUROC 比較（虛線 = 預登記最低 0.8698）](../results/figures/p5_ood_auroc_comparison.png)

![圖 2：OOD TPR@FPR5 比較（虛線 = 預登記最低 0.5754）](../results/figures/p5_ood_tpr_comparison.png)

![圖 3：per-fold OOD AUROC（穩定性檢查：關鍵變體 × 9 folds）](../results/figures/p5_ood_fold_level.png)

**表 12**：fold 級穩定性（P5 重算；9 folds per comparison）

| 比較（a vs b） | a 勝 | 平 | a 負 | mean Δ | std Δ | Δ 範圍 |
|---|---|---|---|---|---|---|
| pruned_ft_vs_fp32 | 5 | 0 | 4 | 0.0077 | 0.0315 | [-0.0299, 0.088] |
| pruned_fp16_vs_fp32 | 5 | 0 | 4 | 0.0076 | 0.0316 | [-0.0303, 0.088] |
| pruned_dynint8_vs_fp32 | 5 | 0 | 4 | 0.0093 | 0.0325 | [-0.029, 0.0892] |
| pruned_dynint8_vs_pruned_ft | 5 | 0 | 4 | 0.0016 | 0.0074 | [-0.0063, 0.0213] |
| pruned_fp16_vs_pruned_ft | 1 | 3 | 5 | -0.0001 | 0.0002 | [-0.0004, 0.0001] |
| fx_full_vs_fp32 | 2 | 0 | 7 | -0.0353 | 0.065 | [-0.1609, 0.0578] |

**表 13**：表徵漂移摘要（每變體取 9 folds 之 min/max；來源：`phase5/results/ood_final_analysis.json` feature_representation_drift；fp32_cache 為參照，無 drift 記錄 → —）

| 變體 | cos_mean min | score Spearman min | score mean shift max |
|---|---|---|---|
| FP32 (P2 cache) | — | — | — |
| FP16 cast | 1.0 | 0.9999 | 0.15 |
| BF16 cast | 1.0 | 0.9938 | 5.95 |
| Dynamic INT8 | 0.9821 | 0.744 | 12.05 |
| Static INT8 (FX full) | 0.9009 | 0.7693 | 58.39 |
| Pruned-10%+FT | 0.9534 | 0.848 | 33.87 |
| Pruned+FP16 | 0.9535 | 0.8483 | 33.92 |
| Pruned+DynINT8 | 0.9537 | 0.6326 | 35.35 |
| Pruned+StaticINT8 | 0.8604 | 0.7199 | 62.26 |

![圖 4：OOD 分數順序保持度（score Spearman vs FP32，min over folds）](../results/figures/p5_ood_drift_spearman.png)

![圖 5：OOD 分數分布區隔度（unknown-vs-known z-separation）](../results/figures/p5_ood_score_separation.png)

**關鍵分析（不可只憑平均 AUROC 宣稱全面改善）**：

- Pruned+DynINT8 vs FP32：5 勝 4 負（mean Δ +0.0093、std 0.0325）→ **非一致改善**；平均最高 ≠ 全面改善（C8 限制記錄）。
- Pruned+FP16 vs FP32：5 勝 4 負（mean Δ +0.0076）。
- Pruned+DynINT8 vs Pruned+FT：mean Δ +0.0016（edge 小且 fold-dependent）→ 不足以支持「全面 OOD 改善」主張。
- Static INT8 退化機制（DERIVED，附實測證據）：feature cosine 降至 ~0.95（min 0.78）、score Spearman ~0.77、score mean shift up to ~62 → Mahalanobis 幾何 distorted；分類 argmax 倖存（0.9843）但 distance-based OOD 失效（C6 兩個獨立實例）。
- Per-class unknown TPR 未於 P2/P3 記錄 → NOT_AVAILABLE（未補造）；改報告 per-class known FPR 與 aggregate unknown TPR（`ood_final_analysis.json`）。
- FP32 OOD baseline 與 P2 parity：P5 X11/X12 自 raw dumps 重算，記錄值一致（max diff 0.0；P3 回報 3.33e-05 與捨入粒度一致，P3 未儲存未舍入口中間值 — 如實標註）。

## 20. Benchmark 結果

**表 14**：GPU eager（bs1；來源：`p3_benchmark_results.json` + `phase5/results/final_benchmark.json`）

| 變體 | median ms | mean ms | p95 ms | throughput img/s | peak alloc MiB | speedup | verdict |
|---|---|---|---|---|---|---|---|
| e1a_fp16_autocast | 1.1201 | 1.122 | 1.2127 | 893.1 | 41.9 | 0.6974 | FAIL |
| e1a_fp16_cast | 0.7813 | 0.7882 | 0.88 | 1302.5 | 40.4 | 0.9999 | PASS |
| e1b_bf16_autocast | 1.1213 | 1.1243 | 1.2071 | 891.2 | 41.9 | 0.6967 | FAIL |
| e1b_bf16_cast | 0.7716 | 0.7803 | 0.9037 | 1290.1 | 40.4 | 1.0124 | PASS |
| e3_pruned_conv_10pct_ft | 0.8134 | 0.8211 | 0.9174 | 1224.2 | 46.0 | 0.9604 | PASS |
| e4a_pruned_fp16 | 0.8061 | 0.8078 | 0.8831 | 1242.0 | 39.7 | 0.9691 | PASS |
| fp32_baseline | 0.7812 | 0.7835 | 0.8588 | 1281.3 | 47.3 | baseline | baseline |

![圖 7：GPU eager bs1 speedup（綠 = PASS ≥0.95；紅 = FAIL）](../results/figures/p5_gpu_speedup.png)

**表 15**：CPU bs1（來源：同上；wall-clock + per-subprocess peak RSS）

| 變體 | median ms | speedup vs cpu_fp32 | peak RSS MiB | session CV |
|---|---|---|---|---|
| cpu_dyn_int8 | 6.3691 | 0.9003 | 1365.4 | 0.1263 |
| cpu_fp32 | 5.7344 | — | 1369.2 | 0.0007 |
| cpu_fx_conv_only | 4.5071 | 1.2723 | 1802.7 | 0.0065 |
| cpu_fx_full | 3.904 | 1.4688 | 1802.8 | 0.0213 |
| cpu_pruned_dynint8 | 7.0704 | 0.811 | 1336.2 | — |
| cpu_pruned_fp32 | 6.1564 | 0.9314 | 1388.4 | 0.0985 |
| cpu_pruned_fxstatic | 25.5013 | 0.2249 | 1767.8 | 0.8487 |

- 負面結果保留：autocast GPU ~0.70x FAIL；cpu_pruned_fxstatic 0.22x FAIL；cpu_pruned_fp32 0.93x FAIL；cpu_dyn_int8 0.90x FAIL；cpu_fx_full 1.47x PASS（加速）— 全部如實記錄（B7）。
- GPU compile：6 配置（fp32/e3/e4a × default/reduce-overhead），cold start 獨立欄位（compile_s_first）；B3 CONSISTENT。
- 高 session CV（CPU bs16 等）如實標註（B6 CONSISTENT_WITH_NOTES）；GPU CV 全部 ≤ threshold。
- P3 引用之 P1 reference medians 與 raw P1 session 數據完全一致（B8：session-1 medians exact match）。

## 21. Memory 與 Model Size 分析

**表 16**：參數／checkpoint／CR／FLOPs／memory 分開報告（來源：`phase5/results/final_benchmark.json` separate_concept_table；size 自 disk 重算）

| 變體 | params | FLOPs bs1 | ckpt MiB | CR | GPU peak MiB (bs32) | GPU peak MiB (bs1) |
|---|---|---|---|---|---|---|
| e1a_fp16_cast | — | — | 1.252 | 1.9886 | 262.9 | 40.4 |
| e1b_bf16_cast | — | — | 1.252 | 1.9886 | 262.9 | 40.4 |
| e2a_dynamic_int8 | — | — | 1.881 | 1.3233 | — | — |
| e2b_static_fx_conv_only | — | — | 1.917 | 1.2981 | — | — |
| e2b_static_fx_full | — | — | 1.877 | 1.326 | — | — |
| e3_pruned_conv_10pct_ft | 619587 | 1120441088 | 2.382 | 1.0451 | 408.0 | 46.0 |
| e4a_pruned_fp16 | 619587 | 1120441088 | 1.2 | 2.0748 | 242.2 | 39.7 |
| e4b_pruned_dynint8 | 619587 | 1120441088 | 1.777 | 1.4008 | — | — |
| e4c_pruned_fxstatic | 619587 | 1120441088 | 1.849 | 1.3461 | — | — |
| fp32_baseline | {'trainable': 646953, 'state_dict': 646953} | 1301350656 | 2.489 | 1.0 | 444.8 | 47.3 |

![圖 8：checkpoint 大小與壓縮率（不同概念，分軸）](../results/figures/p5_ckpt_size_cr.png)

- 參數量下降、checkpoint 變小、GPU memory 減少與 latency 改善為不同概念，分列報告（授權 §5）。「—」= 未記錄／未測量的欄位（如 cast/quant 變體未單獨記錄 params、CPU-only 變體無 GPU peak memory）；未補造。
- e4b/e2c 等量化變體 ckpt 反而較大（scale/zero-point overhead + unpruned conv backbone）— Best Compression 自 disk 重算驗證為 e4a（B VERIFIED，CR 2.0748）。

## 22. Ablation Study

**表 17**：消融彙總（全部引用既有 artifacts）

| 消融軸 | 對比 | 結果 | 來源 |
|---|---|---|---|
| 剪枝率（conv） | 10% vs 20% vs 30% | valid post-FT 0.9972 / 0.9957 / 0.9915 | p3_e3_pruning.json |
| 剪枝目標（conv vs ffn） | conv_10 vs ffn_10 | 0.9972 vs 0.9943 | p3_e3_pruning.json |
| Fine-tuning | pre-FT vs post-FT (conv_10pct) | 0.9573 → 0.9972 | p3_e3_pruning.json |
| 低精度路徑 | cast vs autocast (FP16) | cast speedup 0.9999 PASS vs autocast 0.6974 FAIL | benchmark json |
| 量化方式 | dynamic vs static FX (CPU) | dyn 0.9003 vs static 1.4688 | benchmark json |
| 量化 backend | CPU vs GPU INT8 | CPU 可行（dynamic 0.90x／static 1.47x）；GPU NOT SUPPORTED | p3_quant_probe.json |
| 壓縮 × OOD | pruned+fp16 vs pruned+dynint8 vs pruned+fxstatic | OOD AUROC 0.8874 / 0.8891 / 0.8706 | ood combo json |

- E5（KD/QAT）：觸發條件未達成（max primary drop 0.0086pp < 0.5pp band）→ NOT EXECUTED（`e5_training_decision.json`；未執行項目如實標示）。

## 23. 最終模型選擇

**表 18**：三種結論（P5 Stage 3 自 artifacts 重算驗證；`phase5/results/final_model_selection.json`）

| Category | Selected Model | Selection Basis | P5 驗證 |
|---|---|---|---|
| Best Accuracy | Pruned-10%+FT (e3) | Valid classification（pre-registered rule、無 test 輸入） | VERIFIED_WITH_NOTE |
| Best Compression | Pruned+FP16 (e4a) | Model size + acceptance（disk 重算 CR 2.0748） | VERIFIED |
| Best Deployment | Pruned+FP16 (e4a) | Overall trade-off（cls+OOD+latency 全 PASS、GPU 可部署） | VERIFIED |

**五個問題（不強迫單一模型勝出所有指標）**：

1. **哪個模型最適合分類？** Pruned-10%+FT family (e3/e4a/e4b tie at top test acc); e3 is the FP32 reference member（test 0.9929 家族；e3 為 FP32 參照成員）
2. **哪個模型最適合壓縮？** e4a_pruned_fp16（CR 2.0748x，disk 重算）
3. **哪個模型最適合部署？** e4a_pruned_fp16（latency speedup 0.9691、GPU 原生可部署）
4. **哪個模型的 OOD 能力最好？** e4b_pruned_dynint8（AUROC 0.8891；caveat：fold-mixed，見 §19）
5. **是否存在單一模型在所有指標勝出？** NO — compression+deployment: e4a; OOD max: e4b; accuracy retention tie: e3/e4a/e4b — no single variant leads every category

**Pruned+Dynamic INT8 分析**：OOD AUROC 矩陣最高（0.8891），但 GPU INT8 NOT SUPPORTED（CPU-only 部署）、ckpt 較大於 e4a（1863217 B vs 1258007 B）、對 pruned_ft 的 edge 小且 fold-dependent → ANALYZED_NOT_SELECTED。

**表 19**：研究主張Registry（來源：`phase5/results/research_claims.json`）

| Claim | 主張 | Verdict |
|---|---|---|
| C1 | 原始 Hybrid CNN-Transformer 模型具有良好的分類能力 | SUPPORTED |
| C2 | FP16/BF16 能在維持分類表現的情況下提供低精度推論選項 | SUPPORTED |
| C3 | INT8 的效益取決於量化方式與 backend | SUPPORTED |
| C4 | Structured Pruning 能透過實際 tensor shape reduction 降低模型參數量 | SUPPORTED |
| C5 | 剪枝後 fine-tuning 對模型性能恢復具有重要作用 | SUPPORTED |
| C6 | 分類準確率維持不代表 OOD Detection 能力一定維持 | SUPPORTED |
| C7 | Pruning 與 FP16 組合具有部署上的整體效益 | SUPPORTED |
| C8 | Pruning 與 Dynamic INT8 的組合在本次實驗中取得最高 OOD AUROC | SUPPORTED |

各主張之完整證據、範圍與限制見 `research_claims.json`（每項均附 artifact 路徑與關鍵數字；負面結果作為範圍限制引用）。

## 24. 研究限制

1. **單一數據集／單一協議**：所有結論限於本 9 類晶圓缺陷資料集與既定 protocol；不得外推為普遍結論。
2. **GPU INT8 NOT SUPPORTED**：E2c 實測（CUDA backend 算子缺如＋FX-on-GPU 段錯誤）；INT8 部署評估僅限 CPU。
3. **Static INT8 OOD 退化**：full 與 pruned 兩實例 FAIL；機制解釋為 DERIVED（表徵漂移證據支持）。
4. **OOD 改善幅度小且 fold-mixed**：pruned 家族對 FP32 baseline 的 AUROC edge（+0.008~+0.009）非一致改善；per-fold 變異大（std ~0.03）。
5. **E5（KD/QAT）未執行**：觸發條件未達成；無 QAT/KD 證據。
6. **P1 未記錄 per-class recall**（X7 NOT_AVAILABLE）；P2/P3 未記錄 per-class unknown TPR — 皆未補造。
7. **P3 未儲存未舍口 OOD 中間值**：parity 3.33e-05 的精確重現受限於記錄精度（4 位小數）；P5 以 raw dumps 重算界定其下界。
8. **CPU 高 session CV**（bs16 等）：CPU 結論保持方向性。
9. **FT 種子單一**（seed=42）：pruning+FT 恢復幅度未做多種子變異分析。

## 25. 結論

- 原始 Hybrid CNN-Transformer 模型在 9 類晶圓缺陷分類上表現良好（test acc 0.9858、macro F1 0.9857、worst-class recall 0.9359），且經 P1 獨立重現與 P5 跨階段重算驗證一致。
- OOD Detection（LOCO 9-fold、Mahalanobis-CLS）建立可信 baseline（AUROC 0.8798／TPR@FPR5 0.5954），閾值全程不觸碰 test。
- 壓縮與量化：FP16 cast 與 structured pruning+FT 為可用路徑；Pruned+FP16 為最佳整體部署方案（1.200 MiB、CR 2.07x、全驗收 PASS）；INT8 效益高度依賴量化方式與 backend；Static INT8 出現分類-OOD 解離（C6）。
- 跨階段數據一致性：14 項檢查 13 項 CONSISTENT、1 項 NOT_AVAILABLE；無未解釋矛盾；所有負面結果保留。
- 八項研究主張（C1–C8）全數 SUPPORTED，各附範圍與限制；無任何主張超過其證據。

## 26. Future Work

1. **QAT/KD（E5 延伸）**：若部署精度需求提高，以 knowledge distillation 或 QAT 恢復 static-quant 路徑（本階段觸發條件未達成，未執行）。
2. **GPU INT8 引擎**：跟進 PyTorch CUDA quantized kernel 支援（目前 NOT SUPPORTED 為實測結論），重新評估 GPU INT8 部署。
3. **OOD 多種子／多 fold 變異分析**：量化 OOD 改善的統計顯著性（目前 fold-mixed）。
4. **Per-class unknown TPR 記錄**：後續實驗應記錄 per-class unknown flag rate，補全 OOD 分析粒度。
5. **跨數據集驗證**：將壓縮-OOD 交互結論推廣至其他缺陷資料集前保持審慎（本結論限於單一數據集）。
6. **更多剪枝率 × 組合消融**：conv_20/30% 與 ffn 路徑之部署評估。

## 27. Reproducibility

**表 20**：可重現性 artifacts（全部唯讀；P5 僅新增 phase5/ 與 P5 標記報告）

| 類別 | 路徑／值 |
|---|---|
| Git 基線 | HEAD d9a5b19（P3 最終 d9a5b19；設計 2e63778；凍結 c369a7d） |
| P3 freeze manifest | phase4/p3/results/freeze_manifest.json（未修改；P5 inventory 重驗 SHA256） |
| 原始 checkpoint SHA256 | baseline 64/64 重算一致；P3 變體 9 重算一致 |
| P3 Audit | PASS {'PASS': 20, 'FAIL': 0, 'WARN': 0}（phase4/p3/audits/p3_audit.json） |
| Calibration | phase4/p3/calibration/calibration_manifest.json（train-only、seed=42、SHA256） |
| Seed | 42（common.set_seed） |
| P5 驗證腳本 | phase5/scripts/p5_{inventory,cross_phase_check,model_selection,benchmark_analysis,ood_analysis,claim_registry,report_generator,audit}.py |
| P5 結果 | phase5/results/{p5_inventory,cross_phase_consistency,final_model_selection,final_benchmark,ood_final_analysis,research_claims}.json |
| 環境 | Python 3.11.17 / PyTorch 2.14.1+cu130 / CUDA 13.0 / NVIDIA GeForce RTX 5090 / conda mmipVLM |

重跑 P5 驗證（不觸碰 P1–P3、不重跑訓練/benchmark）：
```bash
cd /home/emily/Wafer_Defect_Project/project
for s in p5_inventory p5_cross_phase_check p5_model_selection \
         p5_benchmark_analysis p5_ood_analysis p5_claim_registry; do
  python phase5/scripts/${s}.py
done
```
所有 P5 數字可追溯至具名 artifact（各 JSON 內含 evidence 路徑）；缺失數據以 NOT_AVAILABLE／NOT_VERIFIED／NOT_SUPPORTED／NOT_EXECUTED 標示，未補造。

---
*報告由 `phase5/scripts/p5_report_generator.py` 生成；表格數字皆來自凍結 artifacts 與 P5 重算 JSON；圖件位於 `phase5/results/figures/`。*