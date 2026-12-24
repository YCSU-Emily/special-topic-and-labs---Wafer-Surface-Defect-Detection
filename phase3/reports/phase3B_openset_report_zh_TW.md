# Phase 3-B 實驗報告：Open-set / OOD Detection（LOCO v3）

**日期**：2026-12-24
**週期**：Phase 3-B（Priority 2，四大問題之第二項）
**狀態**：完成（B1 LOCO v3 全 9 folds → ECE bug 修正 → 圖表）
**協定**：與 Phase 2 LOCO v2 完全相同的 9-fold protocol；self-check 精確重現
v2 的 msp/entropy/energy（0 mismatch）→ 協議同一性已驗證。所有 folds 全部
報告，不挑選。selection/校準一律只用 validation；test 僅單次評估。

---

## 1. 問題背景（Phase 2 v2 結果）

- Energy AUROC ≈ **0.597**、FPR95 ≈ 0.689、TPR@FPR5 ≈ 0.256。
- 失效模式：**Center / Donut / Near-Full** 作為未知類別時被「高信心錯誤
  分類」——模型對它們的 confidence/energy 與已知類別重疊甚至反向
  （Center energy AUROC 0.047，比擲硬幣還差）。
- 目標：特徵空間方法（Mahalanobis、kNN）能否修復；校準能否降低高信心
  誤分；class-wise vs global threshold。

## 2. B1 設計（`openset_loco_v3.py`）

- **模型**：每折訓練 8 類 HybridMS（use_se + FocalLoss γ2 + rotation aug，
  seed 42，best-by-val）——與 v2 相同的 `train_fold`（唯讀 import Phase 2
  程式碼，未改動）。
- **分數（7 種）**：maxprob、entropy、energy（v2 重現對照）＋ **Mahalanobis**
  （class-conditional Gaussian，shared covariance，Lee et al. 2018，feature
  = 128-d cls token）＋ **kNN-10**（known-bank 特徵距離）＋ logit_norm、
  feat_norm（範數基，對照）。
- **校準**：Temperature scaling T* 仅用 **valid 的 known samples** 拟合
  （NLL/LBFGS）；test 不參與。
- **閾值**：global（valid known 分數的 FPR 分位數）與 class-wise（每個已知
  類別各自的 valid 分位數）兩套；報告 TPR@FPR5%。
- **Self-check**：v3 的 msp/ent/energy AUROC/FPR95 必須與 v2 JSON 精確一致。

## 3. Self-check 結果

```
sanity_vs_phase2_v2: checked=True, n_mismatch=0, mismatches=[]
```
mean AUROC：maxprob 0.5623 / entropy 0.5761 / energy 0.5971 —— 與 v2 完全
相同。**協議同一性成立**，v3 的新舊比較有效。

## 4. 9-fold 平均結果（全部 folds，不挑選）

| 分數 | AUROC | FPR95 | TPR@FPR5（global） |
|---|---|---|---|
| maxprob | 0.5623 | 0.7195 | 0.2792 |
| entropy | 0.5761 | 0.7265 | 0.2849 |
| energy | 0.5971 | 0.6893 | 0.2564 |
| **maha** | **0.8798** | **0.3561** | **0.5954** |
| knn | 0.8185 | 0.4790 | 0.5299 |
| logit_norm | 0.4508 | 0.7375 | 0.0057 |
| feat_norm | 0.4959 | 0.6546 | 0.0071 |

Known-class accuracy：**0.9858**（與 v2 相同——OOD 分數不影響分類本體）。

### 4.1 逐折 AUROC（完整表）

| held-out | maxprob | entropy | energy | **maha** | knn | known_acc | T* |
|---|---|---|---|---|---|---|---|
| Center | 0.215 | 0.223 | 0.047 | **0.912** | 0.835 | 0.9824 | 0.281 |
| Donut | 0.374 | 0.381 | 0.271 | **0.967** | 0.957 | 0.9840 | 0.416 |
| Edge-Loc | 0.504 | 0.536 | 0.384 | **0.808** | 0.747 | 0.9792 | 0.272 |
| Edge-Ring | 0.354 | 0.415 | 0.667 | **0.734** | 0.778 | 0.9840 | 0.408 |
| Local | 0.721 | 0.705 | 0.827 | **0.986** | 0.974 | 0.9856 | 0.388 |
| Near-Full | 0.194 | 0.182 | 0.559 | **0.947** | 0.914 | 0.9888 | 0.521 |
| Normal | 0.984 | 0.991 | 0.773 | 0.636 | 0.251 | 0.9904 | 0.495 |
| Random | 0.771 | 0.809 | 0.911 | **0.942** | 0.933 | 0.9952 | 0.442 |
| Scratch | 0.944 | 0.943 | 0.935 | **0.985** | 0.979 | 0.9824 | 0.410 |

## 5. 核心發現

### 5.1 v2 的三個失效折全部被 Mahalanobis 修復

| 折 | energy AUROC | maha AUROC | maha TPR@FPR5 | 特徵距離 separation（known→unknown） |
|---|---|---|---|---|
| Center | 0.047（反向） | **0.912** | 0.577 | 61.2 → 181.9（×3.0） |
| Donut | 0.271 | **0.967** | 0.833 | 52.1 → 383.0（×7.3） |
| Near-Full | 0.559 | **0.947** | 0.641 | 57.7 → 214.8（×3.7） |

這些未知類別在 **logit 空間**與已知類別重疊（高信心誤分），但在
**特徵空間**距離 known bank 3–7 倍遠——Mahalanobis 直接利用此 Separation。
這回答了他研究目標 1/3/4：分數分布分析顯示 logit-based 分數對这三類失效，
特徵距離有效。

### 5.2 殘餘弱點（誠實記錄，不隱藏）

| 折 | maha AUROC | maha TPR@FPR5 | 說明 |
|---|---|---|---|
| Edge-Ring | 0.734 | **0.026** | 未知 Edge-Ring 落在 known 分布內側；maha FPR95 0.571 |
| Normal | 0.636 | 0.128 | Normal wafer 在特徵空間「像已知」；**但 msp/entropy 在此折極強（0.984/0.991）**——Normal 未知類會得到低信心 → 互補 |
| Random | 0.942 | 0.923 | 排序能力強但 FPR95 0.883（距離重尾）→ 低 FPR 操作點需小心 |
| Edge-Loc | 0.808 | 0.372 | 中等 |
| knn@Normal | 0.251（反向） | 0.128 | kNN 對 Normal 特定失效（距離低估） |

### 5.3 範數基分數：無效（負面結果保留）

logit_norm mean AUROC 0.451、feat_norm 0.496 —— 且逐折不穩
（logit_norm：Center 0.886 vs Random 0.095，方向不一致）。**不建議使用**。

## 6. 校準分析（研究目標 6）

**⚠️ ECE bug 审计trail**：v3 首次執行的 ECE 欄位（JSON/CSV 內 `ece_known_*`）
**無效**——計算時用 9 類标签比較 8 類預測（known samples 标签未 remap），
數值（0.4376/0.4918）膨脹失真。主腳本已修復（`openset_loco_v3.py` patch），
修正值由 `eval_ece_corrected.py` 用**已存的 9 個折模型**重算（无需重訓），
並通過 9/9 npz energy AUROC 精確重現驗證管線一致。修正檔：
`openset_v3_ece_corrected.{json,csv}`。**其他所有指標不受此 bug 影響**
（AUROC/AUPR/FPR95/TPR/known_acc 均未使用該标签路徑）。

修正後結果（known test samples，8 類标签正確 remap）：

| 指标 | 值 |
|---|---|
| Mean confidence（known, T=1） | 0.9039 |
| Known accuracy | 0.9858 |
| **ECE@T1** | **0.0841**（逐折 0.066–0.119） |
| **ECE@T\***（valid 拟合） | **0.0107**（逐折 0.005–0.018，8× 改善） |

**發現**：模型在 known samples 上是**輕度 underconfident**（conf 0.904 <
acc 0.986）——這解釋了所有 T* < 1（0.27–0.52，sharpening 降低 NLL）。
T-scaling 大幅改善 ECE（0.084→0.011），**但幾乎不改善偵測 AUROC**
（T* 後：maxprob 0.562→0.535、entropy 0.576→0.536、energy 0.597→0.613）。
**結論：校準與偵測正交**——「高信心錯誤分類」的修复手段是特徵距離分數，
不是 temperature scaling。

## 7. Threshold：global vs class-wise（研究目標 5）

maha 的 TPR@FPR5：global mean **0.5954** vs class-wise mean **0.648**。
逐折互有勝負（class-wise 較佳：Local 0.987 vs 0.936、Near-Full 0.910 vs
0.641、Normal 0.179 vs 0.128；略差：Donut 0.769 vs 0.833）。**無一致
dominance**；兩套結果皆完整保存於 `openset_loco_v3.csv`
（`tpr_at_fpr5_*` / `tpr_classwise_*` 欄位）。建議：部署時以 class-wise
為默认（平均較佳），但需逐折驗證。

## 8. 成功標準核對（Phase 3 計畫 Step 2 預設）

| 判準 | 結果 |
|---|---|
| Mean AUROC ≥ 0.75 | ✅ **0.8798**（maha） |
| ≥6/9 folds FPR95 ≤ 0.5 | ✅ **6/9**（Center 0.268、Donut 0.152、Local 0.034、Near-Full 0.155、Normal 0.476、Scratch 0.077） |
| Known-class accuracy 不退步（≥0.98） | ✅ **0.9858**（與 v2 相同） |

**Priority 2 成功標準達成。**

## 9. 推荐（OOD 分數選擇）

1. **Primary：Mahalanobis**（mean AUROC 0.88 / FPR95 0.36 / TPR@FPR5 0.60）。
2. **Complement：maxprob/entropy 用于 Normal-like OOD**（Normal 折 0.984/
   0.991，恰好是 maha 弱項）——但两者合成（ensemble/late-fusion）**未在本
   週期實測**，僅列為未来方向，不宣稱效果。
3. **不使用**：logit_norm / feat_norm（負面結果）；kNN 单独作為 primary
   （Normal 折反向 0.251）。
4. 校準：部署前做 T-scaling（valid known 拟合，ECE 0.084→0.011），但了解
   它不改善 OOD 偵測。

## 10. 限制（誠實条款）

1. **Held-out known class ≠ 真正未知缺陷**：LOCO 协议是 proxy（留出已知
   類別）；真实 fab 的新缺陷型譜可能落在任何位置。與 Phase 2 的 proxy
   声明一致。
2. Mahalanobis 假设 class-conditional Gaussian（shared covariance）；
   特徵分布偏態時可能低估尾部距離（Random 折 FPR95 0.883 顯示重尾存在）。
3. T* 仅以 valid known samples 拟合；未验证跨折迁移。
4. 单一数据集、单一分辨率；未测试其他 backbone。
5. Edge-Ring/Normal 弱點代表方法边界——未宣稱全面解決 OOD。

## 11. 重現指令

```bash
cd phase3/src
PY=/home/emily/miniconda3/envs/mmipVLM/bin/python
$PY openset_loco_v3.py        # B1 全 9 folds（~35 min；含 v2 self-check）
$PY eval_ece_corrected.py     # ECE 修正重算（~2 min，用已存折模型）
$PY make_plots.py             # 5 張正式圖（A+B）
```

## 12. 交付物清单（全部實際存在）

```
phase3/
├── src/    openset_loco_v3.py（含 ECE 修复 patch）, eval_ece_corrected.py,
│           make_plots.py
├── models/ loco_v3_{9 類}_best.pth（含各折 T_star、model_kwargs）
├── results/ openset_loco_v3.{csv,json,log}（7 分數 × 9 折完整指標）,
│           openset_v3_scores_{9 類}.npz（原始分數，可审计）,
│           openset_v3_ece_corrected.{csv,json,log}（修正 ECE）
└── plots/  p3b_openset_auroc_perfold.png, p3b_openset_tpr_at_fpr5.png,
            p3b_maha_distance_separation.png（＋ A 週期 2 張）
```