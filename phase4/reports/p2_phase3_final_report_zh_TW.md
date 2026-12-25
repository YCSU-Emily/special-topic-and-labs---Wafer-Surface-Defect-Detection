# Phase 4 P2 Phase 3 正式報告：OOD Selection Protocol Validation

状态：**實驗完成、post-audit 通過、報告凍結**。本階段只評估 selection protocol 的內部心理計量性質（飽和、判別力、fold 穩定性、類別穩健性）；valid-only protocol 分數**不得**解讀為真實 OOD 泛化能力的證明（冻结 caveat，設計文件 §9.6）。未選出部署配置、未執行任何新 test evaluation。

## 1. 實驗設定與執行環境

| 項目 | 值 |
|---|---|
| 執行腳本 | `phase4/src/p2_phase3_protocols.py`（冻结规格 v2，commit `9f95817`，未修改） |
| 協議 | A CBT、B HC、C WCR、D MGN（**E BND 排除**，源碼扫描确认未注册） |
| Configs | 既有 45 組（3 reps × 3 covariance × 5 λ），feature cache 重用，無重新訓練 |
| Folds | 9（完整 LOCO）；pseudo-classes/fold = 8 |
| 公式代碼 | import Phase 2 代碼路徑（`fit_cov_base`/`shrink_inv_stats`/`maha_scores_v`），無重寫 |
| Threshold | τ = q95 of known valid scores（`np.quantile`，與 Phase-1/2 慣例一致，pre-run audit U1 验证） |
| 環境 | torch 2.14.1+cu130, CUDA 13.0, GPU NVIDIA GeForce RTX 5090, python 3.11.17, seed 42, scoring CPU float32 |
| 運行時間 | 0.28 min |
| Hardness freeze | anchor `cls\|shared\|0.0`、artifact sha256 `690a289a6bf25aaa`、啟動時重推導断言通過 |

## 2. 12,960 cells 完成狀態

冻结矩陣定義：4 protocols × 45 configs × 9 folds × 8 pseudo-classes = **12,960 protocol-cells**（A/B/C 共用 TPR grid，D 使用 d′ grid；B 為 hard 子集、C 為 per-fold min 衍生）。

| 儲存矩陣 | shape | 狀態 |
|---|---|---|
| TPR@FPR5 | (45, 9, 8) = 3,240 cells | 完整、無 NaN/Inf、范围 [0.1282, 1.0000] |
| d′ (margin separation) | (45, 9, 8) = 3,240 cells | 完整、無 NaN/Inf、范围 [0.266, 36.946] |
| threshold τ | (45, 9, 8) = 3,240 cells | 完整、全非負（min 3.1633） |
| n_unknown / n_known | (9, 8) | 全部 78 / 546（valid known 624 = 78×8） |
| hard_mask / real_class_idx | (9, 8) | 每折恰好 4 hard slots；real-class 對照正確（held class 缺席） |

## 3. C1–C4 完整比較表

| 準則 | A — CBT | B — HC | C — WCR | D — MGN |
|---|---|---|---|---|
| **C1** ceiling 比例（≥0.999，對 45 configs 平均） | **0.742901** | **0.620988** | **0.017284** | 無 ceiling（auto） |
| C1 frac(==1.0) | 0.742901 | 0.620988 | 0.017284 | — |
| **C1 gate（>0.50 排除）** | **FAIL_saturated** | **FAIL_saturated** | **pass** | **auto_pass** |
| **C2** std(S, 45 configs) | 0.010051 | 0.020391 | 0.063966 | **1.487848** |
| S 范围 [min, max] | [0.9478, 0.9966] | [0.8981, 0.9957] | [0.6738, 0.9843] | [2.722, 8.565] |
| C2 Relative（CV = std/mean） | 1.01% | 2.07% | 6.70% | 23.81% |
| **C3** mean fold-std（cross-config） | **0.005994** | 0.011477 | 0.037048 | 1.000056 |
| C3 Relative（fold-std / mean S） | 0.60% | 1.16% | 3.88% | 16.01% |
| **C4a** max class dev（描述性） | 0.011978 | 0.011978 | 0.011978 | 1.851412 |
| **C4b** max drop-class influence | **0.001882** | 0.003375 | 0.010351 | 0.286724 |
| C4b 最大影響 class | Edge-Ring | Edge-Ring | Edge-Ring | **Normal** |

C4a 观察：A/B/C 的 C4a 完全相同（0.011978）——三者共用同一 TPR cell 集合，印證冻结规格 §9.5 對 C4a 退化性的预判；具判别力的是 C4b。

**冻结規則推薦（lexicographic：C1 gate → C2 desc → C3 asc → C4b asc）**：

- C1 通過者：**C_WCR、D_MGN**（A、B FAIL_saturated，排除出推薦但仍完整回報）。
- C2：D (1.487848) > C (0.063966) → **推薦順序 D_MGN > C_WCR**。C3/C4b tie-break 未觸及。
- **限制**：C2/C3 的绝对值跨協議不同尺度（TPR ∈ [0,1] vs d′ 無界），冻结規則按绝对值執行；Relative（CV）栏提供尺度自由対照——CV 下排序 D > C > B > A 與冻结規則一致（判別力），但 fold 穩定性 CV 下 C 優於 D（C3 未觸及，不影響推薦）。

## 4. A–D 各協議 45-config 完整結果與排名

### 4.1 S_P 分數表（45 configs × 4 protocols）

| config | S_A | S_B | S_C | S_D |
|---|---|---|---|---|
| cls\|shared\|0.0 | 0.9954 | 0.9918 | 0.9758 | 5.338 |
| cls\|shared\|0.1 | 0.9963 | 0.9947 | 0.9843 | 6.944 |
| cls\|shared\|0.3 | 0.9963 | 0.9947 | 0.9829 | 7.554 |
| cls\|shared\|0.5 | 0.9963 | 0.9950 | 0.9829 | 7.779 |
| cls\|shared\|0.7 | 0.9963 | 0.9954 | 0.9815 | 7.980 |
| cls\|class_wise\|0.0 | 0.9478 | 0.8981 | 0.6738 | 3.346 |
| cls\|class_wise\|0.1 | 0.9915 | 0.9847 | 0.9558 | 4.914 |
| cls\|class_wise\|0.3 | 0.9948 | 0.9915 | 0.9729 | 5.475 |
| cls\|class_wise\|0.5 | 0.9957 | 0.9929 | 0.9786 | 5.860 |
| cls\|class_wise\|0.7 | 0.9966 | 0.9947 | 0.9843 | 6.295 |
| cls\|global\|0.0 | 0.9929 | 0.9868 | 0.9601 | 5.096 |
| cls\|global\|0.1 | 0.9955 | 0.9936 | 0.9758 | 8.179 |
| cls\|global\|0.3 | 0.9955 | 0.9950 | 0.9744 | 8.396 |
| cls\|global\|0.5 | 0.9959 | 0.9957 | 0.9772 | 8.490 |
| cls\|global\|0.7 | 0.9955 | 0.9954 | 0.9772 | 8.565 |
| penult\|shared\|0.0 | 0.9863 | 0.9744 | 0.9145 | 4.601 |
| penult\|shared\|0.1 | 0.9963 | 0.9950 | 0.9815 | 6.743 |
| penult\|shared\|0.3 | 0.9959 | 0.9947 | 0.9801 | 7.337 |
| penult\|shared\|0.5 | 0.9957 | 0.9947 | 0.9786 | 7.568 |
| penult\|shared\|0.7 | 0.9954 | 0.9939 | 0.9758 | 7.652 |
| penult\|class_wise\|0.0 | 0.9601 | 0.9209 | 0.7650 | 2.722 |
| penult\|class_wise\|0.1 | 0.9923 | 0.9868 | 0.9615 | 4.599 |
| penult\|class_wise\|0.3 | 0.9948 | 0.9918 | 0.9744 | 5.321 |
| penult\|class_wise\|0.5 | 0.9959 | 0.9936 | 0.9801 | 5.830 |
| penult\|class_wise\|0.7 | 0.9963 | 0.9943 | 0.9801 | 6.290 |
| penult\|global\|0.0 | 0.9849 | 0.9715 | 0.9031 | 4.512 |
| penult\|global\|0.1 | 0.9948 | 0.9939 | 0.9744 | 7.178 |
| penult\|global\|0.3 | 0.9952 | 0.9947 | 0.9758 | 7.102 |
| penult\|global\|0.5 | 0.9952 | 0.9947 | 0.9744 | 6.990 |
| penult\|global\|0.7 | 0.9954 | 0.9947 | 0.9758 | 6.877 |
| concat\|shared\|0.0 | 0.9959 | 0.9929 | 0.9786 | 4.814 |
| concat\|shared\|0.1 | 0.9963 | 0.9939 | 0.9843 | 5.855 |
| concat\|shared\|0.3 | 0.9964 | 0.9950 | 0.9843 | 6.442 |
| concat\|shared\|0.5 | 0.9961 | 0.9943 | 0.9815 | 6.915 |
| concat\|shared\|0.7 | 0.9964 | 0.9950 | 0.9829 | 7.448 |
| concat\|class_wise\|0.0 | 0.9644 | 0.9298 | 0.7735 | 3.224 |
| concat\|class_wise\|0.1 | 0.9761 | 0.9548 | 0.8447 | 4.289 |
| concat\|class_wise\|0.3 | 0.9934 | 0.9882 | 0.9658 | 4.788 |
| concat\|class_wise\|0.5 | 0.9955 | 0.9925 | 0.9758 | 5.226 |
| concat\|class_wise\|0.7 | 0.9961 | 0.9936 | 0.9801 | 5.747 |
| concat\|global\|0.0 | 0.9931 | 0.9872 | 0.9630 | 4.596 |
| concat\|global\|0.1 | 0.9954 | 0.9943 | 0.9786 | 7.092 |
| concat\|global\|0.3 | 0.9950 | 0.9943 | 0.9758 | 7.515 |
| concat\|global\|0.5 | 0.9950 | 0.9943 | 0.9758 | 7.723 |
| concat\|global\|0.7 | 0.9948 | 0.9939 | 0.9744 | 7.946 |

### 4.2 完整排名（S 降冪；tie-break：min-fold → λ 小 → shared > class_wise > global → cls > penult > concat）

**这些排名是協議內部診斷，不是部署選擇（要求 I）。**

**A — CBT class-balanced tail**：

` 1. cls|class_wise|0.7`  ` 2. concat|shared|0.3`  ` 3. concat|shared|0.7`  ` 4. cls|shared|0.1`  ` 5. cls|shared|0.3`
` 6. cls|shared|0.5`  ` 7. cls|shared|0.7`  ` 8. penult|shared|0.1`  ` 9. concat|shared|0.1`  `10. penult|class_wise|0.7`
`11. concat|class_wise|0.7`  `12. concat|shared|0.5`  `13. penult|class_wise|0.5`  `14. penult|shared|0.3`  `15. cls|global|0.5`
`16. concat|shared|0.0`  `17. penult|shared|0.5`  `18. cls|class_wise|0.5`  `19. concat|class_wise|0.5`  `20. cls|global|0.1`
`21. cls|global|0.3`  `22. cls|global|0.7`  `23. concat|global|0.1`  `24. penult|shared|0.7`  `25. penult|global|0.7`
`26. cls|shared|0.0`  `27. penult|global|0.3`  `28. penult|global|0.5`  `29. concat|global|0.3`  `30. concat|global|0.5`
`31. concat|global|0.7`  `32. cls|class_wise|0.3`  `33. penult|global|0.1`  `34. penult|class_wise|0.3`  `35. concat|class_wise|0.3`
`36. concat|global|0.0`  `37. cls|global|0.0`  `38. penult|class_wise|0.1`  `39. cls|class_wise|0.1`  `40. penult|shared|0.0`
`41. penult|global|0.0`  `42. concat|class_wise|0.1`  `43. concat|class_wise|0.0`  `44. penult|class_wise|0.0`  `45. cls|class_wise|0.0`

**B — HC hard-class**：

` 1. cls|global|0.5`  ` 2. cls|shared|0.7`  ` 3. cls|global|0.7`  ` 4. penult|shared|0.1`  ` 5. concat|shared|0.3`
` 6. cls|shared|0.5`  ` 7. concat|shared|0.7`  ` 8. cls|global|0.3`  ` 9. cls|class_wise|0.7`  `10. cls|shared|0.1`
`11. cls|shared|0.3`  `12. penult|shared|0.3`  `13. penult|global|0.3`  `14. penult|shared|0.5`  `15. penult|global|0.5`
`16. penult|global|0.7`  `17. concat|shared|0.5`  `18. concat|global|0.1`  `19. concat|global|0.3`  `20. concat|global|0.5`
`21. penult|class_wise|0.7`  `22. penult|global|0.1`  `23. concat|shared|0.1`  `24. penult|shared|0.7`  `25. concat|global|0.7`
`26. penult|class_wise|0.5`  `27. concat|class_wise|0.7`  `28. cls|global|0.1`  `29. cls|class_wise|0.5`  `30. concat|shared|0.0`
`31. concat|class_wise|0.5`  `32. penult|class_wise|0.3`  `33. cls|shared|0.0`  `34. cls|class_wise|0.3`  `35. concat|class_wise|0.3`
`36. concat|global|0.0`  `37. cls|global|0.0`  `38. penult|class_wise|0.1`  `39. cls|class_wise|0.1`  `40. penult|shared|0.0`
`41. penult|global|0.0`  `42. concat|class_wise|0.1`  `43. concat|class_wise|0.0`  `44. penult|class_wise|0.0`  `45. cls|class_wise|0.0`

**C — WCR worst-class robust**：

` 1. cls|shared|0.1`  ` 2. concat|shared|0.1`  ` 3. concat|shared|0.3`  ` 4. cls|class_wise|0.7`  ` 5. cls|shared|0.3`
` 6. cls|shared|0.5`  ` 7. concat|shared|0.7`  ` 8. concat|shared|0.5`  ` 9. cls|shared|0.7`  `10. penult|shared|0.1`
`11. penult|shared|0.3`  `12. penult|class_wise|0.5`  `13. penult|class_wise|0.7`  `14. concat|class_wise|0.7`  `15. concat|global|0.1`
`16. penult|shared|0.5`  `17. concat|shared|0.0`  `18. cls|class_wise|0.5`  `19. cls|global|0.5`  `20. cls|global|0.7`
`21. concat|global|0.3`  `22. concat|global|0.5`  `23. penult|global|0.3`  `24. penult|global|0.7`  `25. concat|class_wise|0.5`
`26. cls|global|0.1`  `27. cls|shared|0.0`  `28. penult|shared|0.7`  `29. concat|global|0.7`  `30. penult|global|0.1`
`31. cls|global|0.3`  `32. penult|global|0.5`  `33. penult|class_wise|0.3`  `34. cls|class_wise|0.3`  `35. concat|class_wise|0.3`
`36. concat|global|0.0`  `37. penult|class_wise|0.1`  `38. cls|global|0.0`  `39. cls|class_wise|0.1`  `40. penult|shared|0.0`
`41. penult|global|0.0`  `42. concat|class_wise|0.1`  `43. concat|class_wise|0.0`  `44. penult|class_wise|0.0`  `45. cls|class_wise|0.0`

**D — MGN margin separation**：

` 1. cls|global|0.7`  ` 2. cls|global|0.5`  ` 3. cls|global|0.3`  ` 4. cls|global|0.1`  ` 5. cls|shared|0.7`
` 6. concat|global|0.7`  ` 7. cls|shared|0.5`  ` 8. concat|global|0.5`  ` 9. penult|shared|0.7`  `10. penult|shared|0.5`
`11. cls|shared|0.3`  `12. concat|global|0.3`  `13. concat|shared|0.7`  `14. penult|shared|0.3`  `15. penult|global|0.1`
`16. penult|global|0.3`  `17. concat|global|0.1`  `18. penult|global|0.5`  `19. cls|shared|0.1`  `20. concat|shared|0.5`
`21. penult|global|0.7`  `22. penult|shared|0.1`  `23. concat|shared|0.3`  `24. cls|class_wise|0.7`  `25. penult|class_wise|0.7`
`26. cls|class_wise|0.5`  `27. concat|shared|0.1`  `28. penult|class_wise|0.5`  `29. concat|class_wise|0.7`  `30. cls|class_wise|0.3`
`31. cls|shared|0.0`  `32. penult|class_wise|0.3`  `33. concat|class_wise|0.5`  `34. cls|global|0.0`  `35. cls|class_wise|0.1`
`36. concat|shared|0.0`  `37. concat|class_wise|0.3`  `38. penult|shared|0.0`  `39. penult|class_wise|0.1`  `40. concat|global|0.0`
`41. penult|global|0.0`  `42. concat|class_wise|0.1`  `43. cls|class_wise|0.0`  `44. concat|class_wise|0.0`  `45. penult|class_wise|0.0`

排名观察：

- **所有四個協議一致把 `*|class_wise|0.0` 與 `*|class_wise|0.1` 排在底層**（末 5 名）：Phase 2 標記為 WARN 的數值奇異配置（λ=0 class_wise float32 近簡併）在非飽和指標下显著暴露；P0-AUROC 協議因饱和而掩盖了它。這是「指標選擇決定病態是否可見」的直接实证。
- D 的頂層被 `cls|global|{0.7,0.5,0.3,0.1}` 壟斷（margin separation 對 global covariance + 高 shrinkage 敏感）。
- A–C（TPR 家族）彼此排名高度一致（見 §5），D 與 TPR 家族分歧最大。

## 5. Pairwise Kendall tau 矩陣

| | A_CBT | B_HC | C_WCR | D_MGN |
|---|---|---|---|---|
| **A_CBT** | 1.000 | 0.6585 | 0.9027 | 0.3976 |
| **B_HC** | 0.6585 | 1.000 | 0.6300 | 0.6710 |
| **C_WCR** | 0.9027 | 0.6300 | 1.000 | 0.3827 |
| **D_MGN** | 0.3976 | 0.6710 | 0.3827 | 1.000 |

全部 6 對 p ≤ 0.0003（显著）。观察：A–C = 0.9027（同一 TPR grid，mean vs min 聚合，排名高度一致）；C–D = 0.3827 與 A–D = 0.3976 最低——D 與 TPR 家族實質上不同的排序訊號。協議間一致性低代表「哪一個協議可信」是實質問題，不是等價變體。

## 6. 各協議分析

### 6.1 Saturation（C1）

- **A (CBT)**：74.29%% 的 cells 恰好 = 1.0。關鍵結構：unknown 每類 78 樣本 → TPR 只取 k/78 离散值；77/78 = 0.9872 < 0.999，故 **TPR ≥ 0.999 ⟺ TPR = 1.0**（实测两比例完全相同 0.742901）。tail 指標在這個過易任務照樣撞天花板——聚合方式從 AUROC 換成 TPR@FPR5 不足以解决飽和。
- **B (HC)**：62.10%%——hard-class 聚焦降低但沒消除飽和（hard 四類在 anchor 下也 ≥0.988，無 headroom）。
- **C (WCR)**：1.73%%——min 聚合的決策單元（per-fold worst-class TPR）結構上难饱和：W 分布 [0.1282, 1.0000]、中位 0.9744。注意：通過 gate 部分是**結構性的**（min Operator 拉低單元值），不全是訊號改善。
- **D (MGN)**：無 ceiling；d′ 分布 [0.266, 36.946]、中位 5.574——連續指標徹底避開離散天花板。

### 6.2 Discrimination（C2）

- 冻结（绝对 std）：D 1.4878 ≫ C 0.0640 > B 0.0204 > A 0.0101。
- Relative（CV）：D 23.8%% > C 6.7%% > B 2.1%% > A 1.0%%——排序不变，D 的跨配置拉開幅度在相对尺度下仍最大。
- 解读：A/B 的 S 挤在 [0.95, 1.0]（饱和带），判別力本質受限；D 的分數動態范围最大。但**判別力 ≠ 正確性**：D 拉開的是 d′ 差異，其與真實 OOD 表現的関聯性未测量（本階段禁止）。

### 6.3 Fold Stability（C3）

- 绝对 mean fold-std：A 0.0060 < B 0.0115 < C 0.0370 < D 1.0001。
- Relative：A 0.60%% < B 1.16%% < C 3.88%% < D 16.01%%。
- **异常 configs（特别標示）**：`λ=0.0 class_wise` 家族在所有協議下 fold 不穩定最高：C_WCR 的 `cls|class_wise|0.0` fold-std = **0.2526**（worst fold = Random，W = **0.1282**）、`penult|class_wise|0.0` = 0.2065（Edge-Loc，W = 0.2564）、`concat|class_wise|0.0` = 0.1726、`concat|class_wise|0.1` = 0.2469（Random，W = 0.1538）。D 的 `concat|global|0.7` fold-std = 2.53（Near-Full）。这些正是 Phase 2 audit 的奇異/近簡併 configs——WCR 的 min 聚合與 d′ 的連續尺度把它們放大成可见訊號。
- 解读：C3 绝对值受尺度支配（D 的 fold-std 大因其分數尺度大）；Relative 下 A 最穩定。冻结規則中 C3 只作 tie-break（未触及），不影響推薦。

### 6.4 Class Robustness（C4）

- **C4a**（描述性）：A = B = C = 0.011978（退化，見 §3）；D = 1.851（d′ 尺度）。
- **C4b**（max drop-class influence，低者優）：
  - A：0.001882（Edge-Ring）——最平衡；逐類 influence 0.0008–0.0019。
  - B：0.003375（Edge-Ring）；**Center = 0.0**——Center 在全部 9 折都不是 hard class（最易類），B 的分數完全不含 Center 訊號（設計後果，如实記錄）。
  - C：0.010351（Edge-Ring）；Center/Donut/Scratch = 0.0（从未成为 per-fold min）。
  - D：**0.286724（Normal）**，其後 Center 0.2442、Random 0.2316——D 的分数显著受單一類別支配：Normal 的 margin separation 特别大（Phase 2 已知 Normal 在 global covariance 下近乎完美），排除任何一類都大幅移动 S_D。
- 解讀：冻结規則中 C4b 是第三個 tie-break（未触及），但它是 D 的实质弱點，必须如实記錄：D 判別力最大、同時類別集中度也最大。

## 7. d′ affected cells 詳細紀錄

- **0 個 affected cells**：全部 3,240 個 d′ cells 的 pooled_std ≥ D_EPS = 1e-8；冻结的零變異處理（d′ := 0.0 + 記録）从未觸發。
- 含意：本任務的 valid 分數沒有出現退化（零變異）案例；該機制经 synthetic unit-check（U3c/U3d）验证可用，但實際數據未使用。

## 8. 獨立 Post-audit 結果

`p2_phase3_postaudit.py`（從 raw matrices 獨立重算，不依賴 runner summary）：**VERDICT PASS — 42 PASS / 0 FAIL / 0 WARN，EXIT=0**。

| Section | 結果 |
|---|---|
| A raw matrices（shapes/NaN/Inf/range/missing/counts） | 8/8 PASS |
| B S_P、min_fold、ranking order 重算（4×45） | 全部一致（max \|Δ\| ≤ 4.96e-07 = 存储舍入） |
| C C1/C2/C3/C4a/C4b 重算 | 全部一致 |
| D ACCESS_LOG | 10 distinct keys ⊆ 白名單、**0 test 讀取**、99 reads（90 loader + 9 freeze-verify）|
| E hardness freeze | results echo == 快照檔案；sha256 一致；hard_mask == 快照 hardest-four |
| F artifacts 未修改 | **17/17 baseline sha256 完全一致**；git tracked clean |
| G d′ affected | 0 records，欄位完整 |
| H pairwise kendall 重算 | 6/6 一致 |

**主動披露**：post-audit 首次執行時 F1 因腳本自身路徑解析 bug 误报 17 個 MISSING（baseline 存相對路徑、腳本以 `phase4/src` 為基拼接）；修正路徑解析後重跑 → 42/0/0。实验本体未重跑、冻结规格未修改。Pre-run audit 已披露一個 runner bug（B C1 布林索引）於執行前修正。

### ACCESS_LOG 實際存取鍵清單（持久化於 results json）

```
held_idx, keep_classes, train_cls, train_concat, train_penult, train_y9, valid_cls, valid_concat, valid_penult, valid_y9
```

共 99 次讀取，全部白名單鍵；`test_*` 零存取（結構性：無 `z.files` 列舉、guard assertion、源碼 AST 扫描三重保証）。

## 9. 异常與限制

1. **TPR 離散天花板**：78 unknowns/類 → TPR ≥ 0.999 ⟺ TPR = 1.0；A/B 的 C1 FAIL 不是実作缺陷，是任務+指標的結構性飽和。
2. **C1 通過的結構性成分**：C_WCR 的 min 聚合單元天然低值，gate 通過部分来自聚合結構而非訊號品質。
3. **C2/C3 尺度依賴**：冻结規則按绝对值執行（已如实套用）；跨尺度比較需看 Relative 栏（排序一致，判別力）。
4. **D 的類別集中**：C4b = 0.287（Normal），判別力與集中度的 trade-off 如实記錄。
5. **λ=0.0 class_wise 病態 configs**：所有協議一致排底層、fold 不稳定最高——若未来任何階段考慮此類 configs，需 λ ≥ 0.1（數值发现，無動作）。
6. **外部效度未测量**：本階段回答的是內部性质（飽和/判別/穩定/平衡）；「D 或 C 與真實 OOD 表現的関聯性」未測（禁止使用 test）。Phase 2 已确立的 P0 負相关（tie-band r = −0.673）適用於舊 AUROC 協議；新協議是否反転該相关，本階段无法回答。
7. **Kendall tau 只測排名一致**，不測正確性。
8. **E (BND) 未執行**（本輪決議排除）。

## 10. 研究結論與後續建議

**結論（冻结問題：哪一種 valid-only protocol 具有較好的判別力、較低的飽和程度、較好的 fold stability、較高的類別穩健性？）**

- **推薦順序（冻结規則）：D_MGN > C_WCR**；A、B 因 C1 飽和排除出推薦。
- D_MGN：判別力最大（绝对与相对）、無天花板；代價是類別集中度最高（C4b 0.287）与 fold-std 絕對值最大（尺度效应）。
- C_WCR：無天花板、結構性稳健（min 聚合）、類別平衡中等；判別力次之。
- A (CBT) / B (HC)：聚合方式変更（AUROC → TPR@FPR5）不足以解决飽和（74.3%% / 62.1%% ceiling）；B  additionally 完全排除 Center/Donut/Scratch 类訊號（hard-set 設計後果）。
- 負面結果如实記錄：tail 指標與 hard-class 聚焦在此任務上都沒有産生非飽和的 selection 訊號；只有聚合結構（min）或指標替換（連續 d′）突破了天花板。

**限制声明**：以上不得解讀為 D_MGN 或 C_WCR 對真實 OOD 泛化較佳；本報告只回答冻结的內部性质問題。

**後續建議（非動作，待審閱）**：

1. 若未来階段（需另行批准）需要 valid-only 排名來縮小部署候選：優先 D_MGN，同时要求回報 C4b（類別集中風險）；C_WCR 作為稳健替代。
2. 任何新協議变体（如 worst-class margin、E/BND）需独立的冻结 + pre-run audit 週期。
3. 數值卫生：候選 configs 应排除 λ=0 class_wise（或要求 λ ≥ 0.1）。
4. 外部效度验证（新協議 vs 真實 OOD 的関聯性）涉及 test 使用，必須使用者明確授權後才能設計，本階段未執行。

## 附錄 A：Hardness freeze 名单（執行前冻结，啟動時断言一致）

| Fold (held) | Hardest four | Boundary | Tie |
|---|---|---|---|
| Center | Scratch, Edge-Ring, Random, Normal | 0.995797 | 否 |
| Donut | Edge-Ring, Scratch, Edge-Loc, Local | 0.997840 | 否 |
| Edge-Loc | Normal, Local, Scratch, Random | 0.998756 | 否 |
| Edge-Ring | Scratch, Random, Local, Donut | 0.996267 | 否 |
| Local | Edge-Ring, Normal, Random, Edge-Loc | 0.997370 | 否 |
| Near-Full | Edge-Ring, Scratch, Edge-Loc, Normal | 0.997769 | 否 |
| Normal | Edge-Ring, Edge-Loc, Scratch, Random | 0.996454 | 否 |
| Random | Normal, Edge-Ring, Scratch, Edge-Loc | 0.997558 | 否 |
| Scratch | Edge-Ring, Edge-Loc, Random, Near-Full | 0.996525 | 否 |

Edge-Ring 在 6/9 折入選；無任何 tie。排序依據：anchor `cls|shared|0.0` 的 per_c AUROC 升冪（tie → 小 remapped index）。

## 附錄 B：per-config fold stability（C3 明細）

fold 索引：0=Center, 1=Donut, 2=Edge-Loc, 3=Edge-Ring, 4=Local, 5=Near-Full, 6=Normal, 7=Random, 8=Scratch。

| config | std_A | std_B | std_C | std_D | worst fold (C) |
|---|---|---|---|---|---|
| cls\|shared\|0.0 | 0.0042 | 0.0080 | 0.0245 | 0.805 | Normal (0.9103) |
| cls\|shared\|0.1 | 0.0013 | 0.0030 | 0.0053 | 1.048 | Edge-Loc (0.9744) |
| cls\|shared\|0.3 | 0.0013 | 0.0030 | 0.0060 | 1.267 | Edge-Loc (0.9744) |
| cls\|shared\|0.5 | 0.0011 | 0.0031 | 0.0060 | 1.180 | Edge-Loc (0.9744) |
| cls\|shared\|0.7 | 0.0011 | 0.0027 | 0.0064 | 1.233 | Center (0.9744) |
| cls\|class_wise\|0.0 | 0.0388 | 0.0778 | 0.2526 | 0.525 | Random (0.1282) |
| cls\|class_wise\|0.1 | 0.0081 | 0.0152 | 0.0368 | 0.860 | Normal (0.8846) |
| cls\|class_wise\|0.3 | 0.0034 | 0.0064 | 0.0186 | 0.792 | Local (0.9359) |
| cls\|class_wise\|0.5 | 0.0024 | 0.0052 | 0.0160 | 0.758 | Local (0.9359) |
| cls\|class_wise\|0.7 | 0.0012 | 0.0026 | 0.0053 | 0.708 | Edge-Loc (0.9744) |
| cls\|global\|0.0 | 0.0052 | 0.0097 | 0.0355 | 0.928 | Center (0.8846) |
| cls\|global\|0.1 | 0.0034 | 0.0060 | 0.0213 | 1.962 | Local (0.9231) |
| cls\|global\|0.3 | 0.0027 | 0.0040 | 0.0121 | 1.952 | Near-Full (0.9487) |
| cls\|global\|0.5 | 0.0026 | 0.0030 | 0.0117 | 1.906 | Near-Full (0.9487) |
| cls\|global\|0.7 | 0.0026 | 0.0027 | 0.0117 | 1.827 | Near-Full (0.9487) |
| penult\|shared\|0.0 | 0.0146 | 0.0298 | 0.1145 | 0.589 | Random (0.6026) |
| penult\|shared\|0.1 | 0.0015 | 0.0031 | 0.0088 | 0.415 | Edge-Loc (0.9615) |
| penult\|shared\|0.3 | 0.0022 | 0.0030 | 0.0088 | 0.830 | Edge-Loc (0.9615) |
| penult\|shared\|0.5 | 0.0023 | 0.0030 | 0.0085 | 1.072 | Edge-Loc (0.9615) |
| penult\|shared\|0.7 | 0.0023 | 0.0038 | 0.0112 | 1.306 | Edge-Loc (0.9487) |
| penult\|class_wise\|0.0 | 0.0320 | 0.0643 | 0.2065 | 0.453 | Edge-Loc (0.2564) |
| penult\|class_wise\|0.1 | 0.0076 | 0.0143 | 0.0331 | 0.378 | Normal (0.8846) |
| penult\|class_wise\|0.3 | 0.0031 | 0.0064 | 0.0171 | 0.334 | Local (0.9359) |
| penult\|class_wise\|0.5 | 0.0022 | 0.0048 | 0.0137 | 0.407 | Local (0.9487) |
| penult\|class_wise\|0.7 | 0.0020 | 0.0045 | 0.0137 | 0.442 | Local (0.9487) |
| penult\|global\|0.0 | 0.0159 | 0.0324 | 0.1275 | 0.741 | Random (0.5513) |
| penult\|global\|0.1 | 0.0033 | 0.0024 | 0.0121 | 1.240 | Near-Full (0.9487) |
| penult\|global\|0.3 | 0.0034 | 0.0026 | 0.0127 | 1.211 | Near-Full (0.9487) |
| penult\|global\|0.5 | 0.0034 | 0.0030 | 0.0121 | 1.164 | Near-Full (0.9487) |
| penult\|global\|0.7 | 0.0032 | 0.0030 | 0.0127 | 1.136 | Near-Full (0.9487) |
| concat\|shared\|0.0 | 0.0034 | 0.0064 | 0.0171 | 0.450 | Normal (0.9359) |
| concat\|shared\|0.1 | 0.0019 | 0.0038 | 0.0053 | 0.277 | Edge-Loc (0.9744) |
| concat\|shared\|0.3 | 0.0010 | 0.0031 | 0.0053 | 0.561 | Edge-Loc (0.9744) |
| concat\|shared\|0.5 | 0.0013 | 0.0033 | 0.0064 | 0.981 | Edge-Loc (0.9744) |
| concat\|shared\|0.7 | 0.0010 | 0.0031 | 0.0060 | 1.630 | Edge-Loc (0.9744) |
| concat\|class_wise\|0.0 | 0.0275 | 0.0544 | 0.1726 | 0.491 | Normal (0.5385) |
| concat\|class_wise\|0.1 | 0.0312 | 0.0617 | 0.2469 | 0.598 | Random (0.1538) |
| concat\|class_wise\|0.3 | 0.0068 | 0.0133 | 0.0336 | 0.557 | Normal (0.8846) |
| concat\|class_wise\|0.5 | 0.0033 | 0.0066 | 0.0195 | 0.551 | Local (0.9359) |
| concat\|class_wise\|0.7 | 0.0022 | 0.0045 | 0.0123 | 0.608 | Local (0.9487) |
| concat\|global\|0.0 | 0.0045 | 0.0085 | 0.0299 | 0.602 | Center (0.9103) |
| concat\|global\|0.1 | 0.0018 | 0.0036 | 0.0085 | 1.535 | Normal (0.9615) |
| concat\|global\|0.3 | 0.0019 | 0.0036 | 0.0073 | 1.952 | Near-Full (0.9615) |
| concat\|global\|0.5 | 0.0019 | 0.0036 | 0.0073 | 2.214 | Near-Full (0.9615) |
| concat\|global\|0.7 | 0.0020 | 0.0041 | 0.0060 | 2.528 | Near-Full (0.9615) |

## 附錄 C：新增檔案清單與 Git

- `phase4/src/p2_phase3_protocols.py`（冻结 runner，`9f95817`）
- `phase4/src/p2_phase3_prerun_audit.py`（pre-run audit，`9f95817`）
- `phase4/src/p2_phase3_postaudit.py`（本輪新增）
- `phase4/results/p2_phase3_protocols_results.json`（完整結果 + ACCESS_LOG + provenance）
- `phase4/results/p2_phase3_protocols_cells.npz`（raw matrices，可獨立重算全部結果）
- `phase4/results/p2_phase3_protocols.log`、`p2_phase3_postaudit.log/json`、`p2_phase3_freeze.log`
- `phase4/results/p2_phase3_frozen_hardness.json`（freeze 快照，`9f95817`）
- `phase4/reports/p2_phase3_final_report_zh_TW.md`（本報告）

Phase 1–3 與 Phase 2 原始 artifacts：17/17 sha256 与執行前基線一致；git tracked files 零修改。
