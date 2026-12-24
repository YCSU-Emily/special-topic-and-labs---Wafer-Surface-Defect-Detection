# Phase 4 研究計畫 — Deployment, Optimization & Research Validation

**日期**：2026-12-24
**前置狀態**：Phase 1/2/3 全部完成（9 commits，工作樹乾淨）；Phase 1–3 目錄
**唯讀**，所有新產出僅寫入 `phase4/`。
**環境（規則 9 記錄）**：conda `mmipVLM`（python 3.11.17）、torch 2.14.1+cu130、
CUDA 13.0、NVIDIA GeForce RTX 5090（32,607 MiB，driver 580.196.07）、
單 GPU；磁碟剩餘 189 GB。

---

## 0. Step 1 Audit 結果（已完成）

### 0.1 Phase 3 數據再驗證 — 12/12 PASS

以 `phase4/src/verify_phase3_numbers.py` 對實際檔案/checkpoint 重驗證
（唯讀，無重訓）；結果存 `phase4/results/verify_phase3_numbers.json`。

| # | 引用數據 | 來源檔案 | 驗證值 | 狀態 |
|---|---|---|---|---|
| 1 | Val Acc 0.9900±0.0026 | `multi_seed_valid_selection.json` | 0.9900±0.0026 | ✅ |
| 2 | Params 646,953 | `ms_nose_rot_caug_best.pth`（state_dict 計數） | 646,953 | ✅ |
| 3 | Compiled latency 0.347 ms | `inference_opt_results.csv` | 0.3471 ms（eager 0.6895，1.987×） | ✅ |
| 4 | Mahalanobis mean AUROC 0.8798 | `openset_loco_v3.json`（9 folds） | 0.8798（energy 0.5971，FPR95 0.3561） | ✅ |
| 5 | Contrast×0.7 0.9875±0.0015 | `seed_stats_contrast_aug.csv`（5 seeds 重算） | 0.9875±0.0015 | ✅ |
| 6 | Rotation 135° 0.9883±0.0040 | `rot135_seeds_...json` | 0.9883±0.0040（CI95 [0.9838, 0.9929]） | ✅ |
| 7 | Data splits | `data/` 資料夹實數 | train 5607 / valid 702 / test 702 | ✅ |
| 8 | Checkpoint 可載入+前向 | (2,3,224,224)→(2,9) | PASS（27 個 ckpt，65.6 MB；selected 2.61 MB） | ✅ |

**精度定義註記**（以實際檔案為準）：#1 的 0.9900±0.0026 是 A6 **selection
score** = 5 seeds 在 valid 上 {clean, ×0.7, ×0.5} 三條件平均；纯 clean
valid = 0.9909。#5 為 **test** 5-seed（seeds 42–46）。

### 0.2 Audit 發現（2 項，影響後續步驟）

1. **`inference_opt_results.csv` 的 compile_overhead 列 test_acc 欄位為空**
   ——Phase 3 C2 僅對 eager/compile(default)/fp16 記錄了 accuracy，
   reduce-overhead 模式未記錄 → **P1 必須補測 prediction consistency**
   （eager vs compiled 全 test set logits 比對），不可沿用口頭宣稱。
2. **git remote 已存在**（`origin` → `YCSU-Emily/special-topic-and-
   labs---Wafer-Surface-Defect-Detection.git`，非本 session 添加）——
   尚未推送任何 commit；能見度（private/public）未驗證。**推送/公開
   仍在使用者明確確認閘門之後**（本次指示明列）。

### 0.3 Phase 3 最終模型可否直接部署？

| 組件 | 狀態 | 依據 |
|---|---|---|
| 分類核心 | ✅ **可部署** | ckpt 完整（state_dict/model_type/class_to_idx/config 齊全）、前向驗證通過、compiled 2× 路徑已量測 |
| OOD 層 | ⚠️ **尚不可** | Mahalanobis bank 為 LOCO 折內 8-class 拟合（部署產物）；部署需以 selected model 對 **full 9-class train 特徵**重拟合 bank（僅特徵抽取，無重訓，成本低）+ valid 校準 threshold |
| Confidence 語義 | ⚠️ **不可当作 OOD probability** | Phase 3 B2 證據：T-scaling 改善 ECE（0.084→0.011）但**不改善偵測 AUROC** → 校準與偵測正交；P4 输出格式须明確分離兩者 |

**結論：條件式可部署** —— 分類現在即可；OOD 層需 P4 的 bank 重拟合 +
threshold 校準（小型工作，已排入）。

---

## 1. P1：Inference Performance Validation

**模型**：ms_nose_rot_caug（seed42，selected）。**Baseline**：eager。

### 實驗設計

1. **Compile modes 比較**：`default`、`reduce-overhead`、
   `max-autotune-no-cudagraphs`、`max-autotune`（若编译時間可接受）——
   Phase 3 已知 reduce-overhead ~2×；本週期確認是否為最優 mode 並可重現。
2. **Batch sizes**：1、8、16、32（latency/總量 + throughput img/s）。
3. **Warm-up vs steady-state**：分區計時（iter 1–10、11–50、51–200、
   201–500）→ warm-up 曲線；正式數字以 steady-state（>50 iter）為準。
4. **GPU utilization / memory**：持续负载下 nvidia-smi 取樣（util%、
   mem）+ `torch.cuda.max_memory_allocated`（eager vs compiled）。
5. **輸入尺寸**：架构限制——`pos_embed` 為固定 learned 参数（197×192，
   224/16 grid），**無插值邏輯** → 非 224 尺寸原生不支援。方案：
   (a) 實作 inference-time pos-embed bicubic 插值變體（量測 latency 用）；
   (b) 160/288 的 accuracy 影響一併量測但**標明未訓練尺寸**（不調參、
   不選型）；(c) 若插值變體不可行，誠實記錄限制。
6. **Prediction consistency（audit 發現 #1 補測）**：eager vs 各 compile
   mode 於**全 test set**（702 張）：max |Δlogit|、argmax 一致率、
   top-1 一致率；目標 100% argmax 一致（數值容差記錄）。
7. **多-session 重現（「不能只測一次」）**：關鍵量測（bs1 eager/
   compile_overhead）於 **3 個独立進程 session** 重測 → mean±std；
   量測前 nvidia-smi 確認無 co-tenant（規則 12 延續）。

### 評估指標與成功判定

- Mean / median / P95 latency、throughput、peak memory、speedup、
  consistency。
- **成功**：重現 ~2× compile speedup（±10%）；argmax 一致率 100%；
  3-session std < 5%。若 max-autotune 更優 → 採用並記錄。
- **失敗處理**：speedup 不重現 → 檢查 clock/co-tenant、記錄負面結果。

## 2. P2：Mahalanobis OOD Reliability

**基線**：cls-token + class-conditional means + shared covariance，
mean AUROC 0.8798（9 folds，全報）。**所有變體重用已存 9 個 fold
models（唯讀）+ 重新抽特徵——無重訓**。

### 實驗設計（对应研究目標 1–8）

1. **Feature layer 選擇**：cls-token（現行）vs 最後 conv 层 GAP vs
   penultimate vs 多層 concatenation——hook 抽取，逐折比較。
2. **CLS vs 其他表征**：與 1 同表報告（representation × score 矩陣）。
3. **Global vs class-wise covariance**：(a) 現行 shared covariance；
   (b) per-class full covariance；(c) global single-Gaussian 基線。
4. **Covariance regularization**：shrinkage λ∈{0, 0.1, 0.3, 0.5, 0.7}
   （Σ_reg=(1−λ)Σ+λ·tr(Σ)/d·I）——**λ 以各折 valid 選**（規則 4），
   test 仅终评。
5. **Distance metrics**：Mahalanobis（現行）、kNN（已有）、cosine-to-
   class-mean、Euclidean 基線。
6. **Per-unknown-class**：完整 9 折 × 各變體表（不挑折）。
7. **Threshold calibration**：以各折 **valid known-class 分數分布**定
   threshold（如 95th percentile → 目標 FPR 5%）；report FPR95/TPR@FPR5
   與 class-wise vs global threshold 比較。
8. **OOD vs 分類準確率關係**：per-fold known_acc × maha AUROC scatter +
   相關分析（9 點，誠實標明 n 小）。

**Latency overhead**：特徵抽取 + scoring 每張图增量时间（相対 Phase 3
分層數據）。

### 成功判定

- 某變體 mean AUROC **顯著優於 0.8798**（以折級 paired 比較）→ 採用；
- 全部無改善 → 誠實記錄「0.8798 已近此协议上限」+ 机制解释（特徵
  可分性瓶頸 vs score 设计瓶頸）。
- **限制**：9 folds 全報；threshold 仅 valid；不挑折（使用者明列）。

## 3. P3：Model Compression（先篩選，後完整）

**Phase 3 前提（不可預設有效）**：bs1 為 kernel-launch-bound（encoder
43–59% wall-clock）→ compute-reduction 类方法（pruning/quantization）
**预期对 latency 無益**，但對 params/size/吞吐可能有益；**wall-clock 为
唯一裁判**（使用者明列）。compile 2× 為「免費基線」——壓縮方法須
超越或互補它。

### 篩選階段（小規模，1 seed）

| # | 方法 | 實作 | 成本 | 预期（待验证） |
|---|---|---|---|---|
| 1 | Dynamic quantization | `torch.ao.quantization.quantize_dynamic`（Linear→INT8） | 分钟级 | GPU 上不支援/無益；CPU latency 另測 |
| 2 | FP16 / BF16 | model.half() / .bfloat16()，eager + compile | 分钟级 | Phase 3 fp16=1.01×（launch-bound）→ 预期负面；BF16 同测 |
| 3 | INT8 PTQ | static post-training（valid calibration） | 分钟级 | accuracy 保持但 latency 无益（预期）；记录 |
| 4 | Knowledge distillation | teacher=selected；students：(a) 小型 CNN、(b) encoder 2 层 hybrid、(c) 无 laterals 变体；soft CE T∈{2,4} | 每个 ~5 min | 唯一可能同時降 latency+保 accuracy 的路径 |
| 5 | Structured channel pruning | backbone 通道幅度剪枝 20/30% + fine-tune | ~10 min | FLOPs/params↓ 但 wall-clock 预期不↓（launch-bound） |
| 6 | Architecture simplification | encoder layers 4→2、d_model 192→128 等 | 每个 ~5 min | 与 4b/4c 重叠，合并实验 |

**篩選規則**：仅当 (accuracy drop ≤0.5pp) 且 (bs1 wall-clock 改善
≥1.2× 或 throughput 改善 ≥1.2× 或 size ↓≥40% 且 latency 不退) 才進入
完整 5-seed 驗證；否則保留負面結果 + 机制解释（規則 10）。

### 完整階段（僅對通過篩選者）

5-seed 訓練（相同 protocol：seed42–46、20ep、best-by-val）+ 完整指標：
Accuracy、Macro F1、Params、**模型档案大小**、FLOPs、bs1 wall-clock
latency（同 P1 量測协议）、throughput、GPU memory。

## 4. P4：Deployment Pipeline

```
Input Image → Preprocessing → Classification (compiled)
            → Feature Extraction (cls-token) → Mahalanobis OOD Score
            → Confidence / OOD Decision → JSON Output
```

**交付物**（`phase4/deploy/`）：

1. `inference.py`：CLI + importable API；單張/批次；config-driven。
2. `make_ood_bank.py`：以 selected model 對 **full 9-class train
   split 特徵**拟合 class means + shared covariance（+ P2 选出最优
   regularization）→ `ood_bank.json/npz`（含版本、provenance、拟合
   数据范围记录）。
3. **Threshold 設定與版本記錄**：以 **valid known-class 分數分布**校準
   （目標 FPR 5%）→ `thresholds.json`（版本化；**絕不用 test**——規則 4）。
4. 输出 JSON 格式（每張）：
   `{image, class, confidence, top3, ood_score, ood_decision,
   latency_ms, model_version, bank_version, timestamp}`——
   **confidence 与 OOD decision 明確分離**（confidence 非 OOD
   probability；若提供校準信心則附 T-scaling 版本，T 以 valid 拟合）。
5. 推論時間統計（per-call + 批次 summary）。
6. 錯誤處理：坏档/尺寸不符/缺模型/CUDA 初始化失败 → 明確錯誤輸出。
7. 模型與設定檔載入：ckpt config（model_type/class_to_idx 已內含）+
   deploy config JSON；版本欄位。
8. consistency gate：P4 pipeline 使用 compiled 路徑 → 以 P1 consistency
   結果為前提；pipeline 自帶 eager fallback 開關。

## 5. P5：Final Research Validation

- **跨_phase 模型比較總表**：Phase 1（E0–E7）、Phase 2（equivariant/
  DTP/LOCO v2）、Phase 3（caug 系列/styleaug/early-exit）、Phase 4
  （compression/deploy variants）。
- 所有主要 ablation、5-seed 統計、rotation/contrast robustness、OOD、
  inference performance、compression results、**失敗實驗目录（全
  phase）**、研究限制。
- **產生**：`phase4/results/phase4_final_results.csv`、
  `phase4/results/phase4_final_summary.json`、
  `phase4/reports/phase4_final_report_zh_TW.md`、`phase4/plots/`、
  可重現 inference pipeline、完整執行指令。
- 彙編脚本機器抄錄既有結果（沿用 Phase 3 finalize 模式，無手工轉錄）。

## 6. 執行順序與預算

| Step | 内容 | 預估 | 依賴 |
|---|---|---|---|
| 3a | P1 inference validation（3 sessions） | ~45–60 min | 無（可立即開始） |
| 3b | P2 OOD reliability（9 folds × 變體，無重訓） | ~60–90 min | 已存 fold models |
| 4 | P3 篩選 → （通過者）完整驗證 | ~2–3 h | P1 量測协议 |
| 5 | P4 pipeline（bank 拟合 + threshold + 測試） | ~1 h | P2 最优变体、P1 consistency |
| 6 | P5 彙報 + 报告 | ~1 h | 全部 |

GPU 使用记录：每量測/訓練前 nvidia-smi 檢查；避免重训结果仍有效的模型
（P2 全部重用已存 fold models——零重训）。

## 7. 規則合規對照（Phase 4 十規則）

| 規則 | 落实方式 |
|---|---|
| 1 Phase 1–3 唯讀 | 仅 import/唯读加载；新产出全在 phase4/ |
| 2 新成果在 phase4/ | src/deploy/results/reports/plots |
| 3 不刪失敗實驗 | 负面结果存档 + 解释（沿用 Phase 3 模式） |
| 4 不用 Test 调模型/Threshold | threshold/bank/λ 均以 valid（+train 拟合）定；test 仅终评 |
| 5 不编造数据 | 全部实际执行；finalize 机器抄录 |
| 6 新模型保留 checkpoint | phase4/models/ |
| 7 记录 seed/config/环境/log | configs/ + histories + logs + 本计划 §0 环境记录 |
| 8 现有 conda 环境 | mmipVLM（torch 2.14.1+cu130）；不重装套件 |
| 9 记录 GPU/CUDA/PyTorch | RTX 5090 / CUDA 13.0 / torch 2.14.1+cu130 / driver 580.196.07 |
| 10 负面结果保留+解释 | P3 预期负面项（量化/pruning vs launch-bound）以实验验证后如实记录 |

## 8. 成功/失敗判定總表

| 项 | 成功 | 失敗（保留+解释） |
|---|---|---|
| P1 | ~2× 重现（±10%）、consistency 100%、3-session std<5% | speedup 不重现→clock/co-tenant 分析 |
| P2 | 某变体 mean AUROC > 0.8798（折级 paired） | 无改善→「协议上限」+机制分析 |
| P3 | 通过筛选标准（acc −0.5pp 内 + 实质改善） | 全数负面→launch-bound 机制解释（预期） |
| P4 | pipeline 端到端跑通 + consistency gate 通过 | — |
| P5 | 全部交付物产生且数字可追溯 | — |