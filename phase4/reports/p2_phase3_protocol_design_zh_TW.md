# Phase 4 P2 Phase 3 設計方案：OOD Selection Protocol Validation

状态：**設計稿，等待確認後執行**。本文件與所有協議定義在執行前 commit 冻结（呼應 Phase 2 v1→v2 教訓：實作必須忠於規格，且規格先於計算固定）。

---

## 0. 目標與紅線

**研究目標**：解決 pseudo-OOD validation score 高度飽和、且與真實 test AUROC 在 tied band 內呈負相關（Phase 2 已确立：tie-band Pearson r=−0.673）的問題，**改善 OOD 評估方法的可信度**——不是為了取得更高的 AUROC 而修改選擇規則。

**紅線（對應使用者要求 C/F/G/I）**：
- 新協議的所有定義、指標、聚合、tie-breaking、比較準則均為 **valid-only**；不使用 test AUROC、test labels、test scores 設計或調參。
- 不執行任何新的 test evaluation；不選出新的正式部署配置。
- 不修改 Phase 1–3 及 Phase 2 已完成之原始實驗結果（read-only）。
- 所有新檔案僅位於 `phase4/`。
- 使用既有 feature cache，不重新訓練任何模型。
- 已established的 test 數字（0.8798/0.9063/逐類 AUROC）僅作為 report context 引用，永不作為計算輸入。

---

## 1. Part A：現行協議（P0）的限制 — 實證分析

來源：`p2_phase3_analysis.json`（唯讀分析既有 artifacts；`p2_phase3_analysis.log`）。

### 1.1 飽和結構（45 configs × 9 folds × 8 classes = 3240 cells）

| 統計 | 值 |
|---|---|
| selection mean72 範圍 | [0.9890, 0.9984]，std=0.00202，IQR=0.00217 |
| 距最大值 ≤0.001 / ≤0.005 的 configs | **21 / 45**、**42 / 45** |
| cell 中位數 | 0.99859 |
| cell ≥0.999 比例 | **42.8%** |
| cell 精確 =1.0 比例 | **18.1%** |
| cell 最小值 | 0.8480 |
| 對照：true LOCO 逐類 test AUROC 範圍 | [0.6366, 0.9863] |

### 1.2 變異壓縮（saturation 的直接證據）

mean72 與 ceiling-cell（≥0.999）比例的 Pearson **r=+0.599**：平均分數越高的 config，越多 cell 堆在天花板。→ **top band 的均值差異反映「飽和程度」而非「判别力」**。這正是 tie-band 內選擇變成噪聲、甚至與 test 反相關（r=−0.673，Phase 2 已确立）的機制的直接來源。

### 1.3 無 headroom 的任務

- 即使「最難」的 pseudo class（Edge-Ring，anchor config）也有 AUROC **0.9885**；全部 9 類的 cross-config 平均介於 0.992–0.9995。
- fold 穩定性：per-config fold-std 平均僅 0.0012（穩定但無意義——因為整體飽和）。附帶發現：fold 變異最高的 config 正是數值奇異的 `cls|class_wise|0.0`（0.0058）——Phase 2 的奇異性以 fold 不穩定形式顯現。
- 類別平衡：max class deviation 平均 0.0066——平衡，但全部飽和。

### 1.4 機制探測（valid-only）

- pseudo 難度與 class 幾何部分相關：within-class trace 與 anchor pseudo 難度的 Pearson +0.318（弱、n=9、不顯著）——較分散的 class 較易、較紧湊的 class（Edge-Ring trace=2.0）最難。pseudo 難度部分是 **within-class spread 的幾何伪影**；true LOCO 難度由語義新穎性驅動。
- 逐類效度診斷（post-hoc，僅引用 established 數字，**不用於調參**）：pseudo per-class 難度 vs true per-class test AUROC 的 Spearman = **0.45（p=0.224，不顯著）**——只有部分訊號（Edge-Ring/Normal 在兩邊都 hardest），class targeting 噪聲大。

### 1.5 結論：兩個失敗模式、兩個槓桿

1. **任務太容易**：known-class 互辨（pseudo-OOD）≪ 真實 novel-defect 偵測的難度 → 所有 class 無 headroom。
2. **指標 ceiling**：AUROC 在極易任務上撞 1.0 → 變異壓縮 → 選擇變噪聲。

→ 候選協議沿兩個槓桿設計：**聚合/指標槓桿**（tail 指標、連續 margin 指標取代撞 ceiling 的 AUROC）與**任務槓桿**（hard-class 聚焦、boundary-adjacent unknowns 製造 headroom）。

---

## 2. 候選協議的數學定義

**共用記號**：折 f（held class h_f）；known class 集 K_f（|K_f|=8，remapped 0..7）；valid known 樣本 V_f（624，每類 ~78）；train bank T_f。config g=(rep r_g, covariance v_g, λ_g)，取自既有 45 組 grid。pseudo-task (f,c)：bank B_{f,c} = T_f 去掉 class c（7 類，~4351 樣本）；以 config g 的公式 fit（import Phase 2 的 `fit_cov_base`/`shrink_inv_stats`/`maha_scores_v` 代碼路徑，不重寫公式）得 (μ, Σ_λ)；對 valid 樣本計分 s_{f,c}(x)（min-class Mahalanobis，越高越 unknown-like）。

**P0（現行，基準）**：AUROC_{f,c}(g)（Mann-Whitney，`RE._auroc`）；S₀(g)=72 cell 平均。

### A — Class-Balanced Tail（CBT）【聚合/指標槓桿】

- **基本量**（tail 指標，取代撞 ceiling 的 AUROC）：
  TPR@FPR5_{f,c}(g) = (1/|U_{f,c}|) · Σ_{x∈U_{f,c}} 1[s_{f,c}(x) > τ_{f,c}(g)]
  其中 U_{f,c} = valid 的 class-c 樣本（unknown，~78）；τ_{f,c}(g) = 任務 (f,c) 下 **known valid 分數（其他 7 類，~546）的 q95 分位数**（與 Phase 1/2 threshold 協議一致）。∈[0,1]，越高越好。
- **類別平衡**：等權聚合（每 (f,c) 同權）＋ 強制回報 8×9 per-class×fold 矩陣與偏差統計（平衡性可見、可查）。
- **聚合**：S_A(g) = mean of 72 cells。
- **Tie-breaking**（canonical 順序，與 Phase 2 一致）：min-fold contribution（每折 8-class 平均的 minimum）→ λ 小者优先 → shared > class_wise > global → cls > penult > concat。
- **理由**：在決策關鍵的 tail 區域（5% FPR）取解析度；AUROC 的 ceiling 問題被 tail 計數部分緩解。

### B — Hard-Class Pseudo-OOD（HC）【任務槓桿】

- **Hardness 冻结**（執行前、valid-only、config-independent）：以 anchor g0 = `cls|shared|0.0`（established 公平比較錨點）的逐折逐類 pseudo AUROC（直接讀既有 `p2_phase2_selection.json` 的 detail_per_fold，valid artifact）；每折取 AUROC 最低的 4 類為 hard 集 H_f（平手 → remapped index 小者优先）。冻结後寫入 results json 快照。
- **基本量**：同 A 的 TPR@FPR5_{f,c}。
- **聚合**：S_B(g) = mean of 36 cells（f, c∈H_f）；回報 per-fold hard-mean。
- **Tie-breaking**：min-fold hard-mean → canonical 順序。
- **理由**：把選擇訊號集中到最非飽和的 pseudo-tasks，proxy 困難類別的robustness。
- **Caveat（来自分析，誠實標註）**：所有 class ≥0.9885，「hard」class 仍近 ceiling → 預期 B 的判别力有限；且 per-class targeting 噪聲大（Spearman 0.45, p=0.22）。B 的價值在於檢驗「聚焦困難類別」是否比全平均更有 discriminative power——這是可驗證的命題，不是預設成立。

### C — Worst-Class Robust Selection（WCR）【聚合槓桿】

- **基本量**：同 A 的 TPR@FPR5_{f,c}。
- **聚合**：W(g,f) = min_{c∈K_f} TPR_{f,c}(g)；S_C(g) = mean_f W(g,f)（9 個 fold-worst 的平均）；另回報 worst-of-worst = min_f W(g,f)。
- **Tie-breaking**：min_f W(g,f) 高者优先 → canonical 順序。
- **理由**：直接以 robustness 為目標；對易類 inflate 最不敏感。

### D — Margin Separation（MGN）【指標槓桿：連續無 ceiling】

- **基本量**（標準化分離度，d-prime 型，連續、無界、rank-free、結構上無 ceiling）：
  d'_{f,c}(g) = (μ_U − μ_K) / sqrt((σ_U² + σ_K²)/2)
  μ/σ 為任務 (f,c) 下 valid 分數的 U（class-c，~78）與 K（其他 7 類，~546）之mean/std；分母 ε-guard 1e-8。
- **聚合**：S_D(g) = mean of 72 cells；另回報各 config 的 S_D vs S_A 排序相關（Kendall tau）。
- **Tie-breaking**：min-fold mean d' → canonical 順序。
- **理由**：直接检验「飽和（而非任務易度）是否為束縛约束」——若 D 的 config 間 spread 显著大於 A/B/C，則 ceiling 是主因。Caveat：maha 分數重尾，d' 對 outlier 敏感（誠實標註；不另設穩健變體以保持規格单纯）。

### E — Boundary-Adjacent Unknowns（BND）【 Exploratory — 需要明確核准才執行】

- **Frozen unknown subset**（valid-only、config-independent）：每 (f,c)，以 anchor g0 對 B_{f,c} 的 pseudo-fit 計算 class-c valid 樣本的 maha 距離，取**最近（most known-like）的 20%**（~16 樣本）為 pseudo-unknown U2_{f,c}；known = 其他 7 類 valid 樣本。
- **基本量**：TPR@FPR5 on U2（τ 同 A）。
- **聚合**：S_E(g) = mean of 72 cells（U2 上）；解析度 caveat：1/16 ≈ 0.0625 格。
- **Tie-breaking**：min-fold → canonical。
- **理由**：任務Difficulty槓桿——在任務太易处製造 headroom。**假設（未確立）**：near-bank unknowns 比 whole-class unknowns 更接近 true OOD 的性質；此為探索性命題，結果独立回報，不與核心協議混論。

---

## 3. 協議比較準則（預定義、valid-only）

**目的**：推薦「最可信的評估協議」供未來驗證階段使用——**不是**選配置（要求 I）。每個協議 P ∈ {A,B,C,D,(E)} 對同一 45-config grid 計算 S_P(g)。

**準則（lexicographic，計算前固定）**：
1. **C1 飽和 gate**：ceiling-cell 比例（TPR==1.0 cells / 72 per config，對 45 configs 平均）。平均 >50% → 標記 "still saturated"，**排除出推薦**（仍完整回報）。D 無 ceiling → gate 自動通過（回報其分數分佈代替）。
2. **C2 判别力（primary）**：S_P(g) 跨 45 configs 的 **std**（越高越好）——協議必須實際拉得開 configs。
3. **C3 fold 穩定性**：per-config 之 fold contribution std 的 cross-config 平均（越低越好）。
4. **C4 類別平衡**：max_class |per-class mean contribution − overall mean|（越低越好；B 在 hard classes 內計算）。

**推薦規則**：通過 C1 的協議中，C2 降冪排序；平手 → C3 升冪 → C4 升冪。第一名 = 推薦協議。另回報：協議間 S_P 的 pairwise Kendall tau（協議間是否一致）、各協議 ceiling 結構、完整 45-config S_P 表。

**明確禁止**：以 test AUROC 或任何 test 衍生量參與上述比較或推薦。

---

## 4. 實驗矩陣

| 維度 | 值 |
|---|---|
| 協議 | A (CBT)、B (HC)、C (WCR)、D (MGN) 核心；E (BND)  exploratory（待核准） |
| Configs | 既有 45 組（feature cache 重用；Phase 2 公式代碼 import，不重寫、不重訓） |
| Folds | 9（完整 LOCO） |
| Pseudo classes / fold | 8 |
| 基本量 cells | 核心 4×45×9×8 = **12,960**（TPR@FPR5 或 d'）；E 若核准 +4,320 |
| 每協議產出 | 45 個 S_P(g)、per-class×fold 矩陣、C1–C4 統計、tie-break 记录 |
| 冻结物（執行前寫入快照） | B 的 H_f（讀既有 valid artifact）；E 的 U2 子集（若核准；anchor g0 计算） |
| 預估運行時間 | <5 分鐘（與 Phase 2 pass-1 同量級 + quantile/d' 統計） |

執行腳本（待確認後編寫）：`phase4/src/p2_phase3_protocols.py`；audit：`phase4/src/p2_phase3_protocols_audit.py`（含聚合公式的 synthetic unit-check：以合成的 known/unknown 分數向量驗證 TPR@FPR5、d'、worst-class、hard-mean 聚合與本文件公式一致，才允許检查 artifacts——防止 Phase 2 式規格/實作漂移）。

---

## 5. 資料隔離方式（結構性保證）

1. **Key 白名單載入器**：runner 僅讀 `p2_feats_*.npz` 的 {train_*, valid_*, train_y9, valid_y9, keep_classes, held_idx}；**test_* 鍵永不存取**；執行時 log 實際存取的鍵清单，audit 核验。
2. **無 test 計分路徑**：runner 代碼不含任何 test-split 特徵/標籤/分數的計算；audit 以源碼扫描核验（grep test 相關引用必須僅出現於白名單 assertion 與註解）。
3. **設計冻结**：本文件＋runner docstring 於執行前 commit；執行中規格不得修改（Phase 2 v1→v2 教训：audit 先做聚合公式 synthetic unit-check）。
4. **既有 artifacts read-only**：Phase 1/2 results/selection json 不寫入；新產出僅 `phase4/results/p2_phase3_protocols*`。
5. **Established test 數字僅為 context**：引用处限於本文件/report 的動機章節；計算輸入零 test 依赖。
6. **不選配置、不做新 test evaluation**（要求 I）：runner 不讀 decision/winner 欄位；產出僅協議比較。

---

## 6. 合规對照（要求 A–I）

| 要求 | 設計元素 | 强制方式 |
|---|---|---|
| A 分析現行限制 | §1（實證數字） | `p2_phase3_analysis.json`（已執行） |
| B ≥3 協議（含指定三種） | §2 A/B/C ＋ D（指標槓桿對照）＋ E（exploratory） | 本文件 §2 數學定義 |
| C 不用 test 設計 | §0 紅線、§5.1–5.2、§5.5 | 白名單載入器＋源碼扫描 audit |
| D 預定義指標/聚合/tie-break | §2 各協議、§3 準則 | 文件冻结＋synthetic unit-check audit |
| E 重用 cache、不重訓 | §4 | import Phase 2 代碼路徑；無模型載入 |
| F 不改既有結果 | §5.4 | read-only；git diff 验证 |
| G 新檔案僅 phase4/ | 全部路徑 | commit 前 git status 核验 |
| H 比较 saturation/穩定性/平衡 | §3 C1–C4 | 預定義 lexicographic 準則 |
| I 不選配置、不新 test eval | §0、§5.6 | runner 結構性排除 |

---

## 7. 產出與停止條件

執行後產出：協議比較報告（各協議 saturation/stability/balance＋45-config S_P 表＋pairwise 一致度＋推薦協議）、audit（含 unit-check）、git commit。**然後停止**——不選部署配置、不執行 test evaluation、不進入 P3，等待確認。

## 8. 待確認問題

1. **E (BND) 是否納入**？（exploratory；預設：核心 A–D 先執行，E 待你明確核准）
2. **B 的 hardness anchor**：預設 `cls|shared|0.0`（established 錨點、既有 valid artifact）；替代方案為全 45-config 平均難度（較不任意但引入 grid 依赖）。
3. **C1 gate 阈值 50%** ceiling-cell 比例：是否接受？
4. **比較準則順序**（C1 gate → C2 std → C3 fold std → C4 balance）：是否接受？
5. **BND 的 20% boundary 比例**（若 E 核准）：是否接受？

---

## 9. 修訂 v2（2026-12-24 批准，冻结）

**決議**：執行核心 A–D；**E (BND) 本輪不納入，不得自行加入**。hardness anchor 固定為 `cls|shared|0.0`，使用既有 valid-only artifact（`p2_phase2_selection.json`）選出每折最低四類，**執行前凍結名單**（快照 commit 於實驗之前；runner 重新推導並断言一致，不一致即中止）。比較規則維持 C1 → C2 → C3 → C4。核心矩陣 4 × 45 × 9 × 8 = 12,960 cells。

**冻结補充規格**：

1. **Ceiling-cell 定義**：TPR ≥ **0.999**（非 1.0）；另報 TPR = 1.0 比例。C1 量測每個協議**自身的決策單元**：A = 72 cells/config、B = 36 hard cells/config、C = 9 個 W 值/config，各自 ≥0.999 比例對 45 configs 平均；D 無 ceiling → gate 自動通過，改報 d' 分佈。
2. **d′ 零變異處理**：pooled std = √((var_U+var_K)/2)，變異數採**母體慣例 ddof=0**（所有 std 同）。若 pooled < **D_EPS=1e-8** → d′ := 0.0（保守零分離，不 inflate 分數），且該 cell 記入 affected-cells 清單（fold、config、real class、pooled_std、mu_U、mu_K）。
3. **C 原始矩陣保留**：完整 fold × pseudo-class TPR 矩陣（含 d′、threshold、known/unknown counts、hard_mask、real-class 對照）persist 於 `p2_phase3_protocols_cells.npz`，非僅聚合結果。
4. **B 记录要求**：快照記錄 anchor config、artifact 路徑＋sha256、每折 per_c AUROC（排序依據）、 hardest four 名單（real class 名＋remapped index）、boundary 值與 tie 狀態。
5. **C4 操作化定義（修訂）**：原「per-class mean deviation」對共用同一 cell 集合的協議（A/C/D）退化無判别力 → 保留為 **C4a 描述性**指標；排序使用 **C4b drop-class sensitivity**：對每个 **real class** C*，排除其全部 cell（B 僅排除其 hard cells；C 自 per-fold min 中移除）後重算 45-config 的 S_P，influence = mean|S_P^excl − S_P|，C4b = max（低者優）。注意 pseudo slot 與 real class 的映射（keep_classes）逐折不同，排除以 real class 為準。
6. **非解讀性 caveat（冻结）**：valid-only protocol 分數**不得**解讀為真實 OOD 泛化能力的證明；本階段產出僅為協議可信度比較。
7. **Pre-run audit（執行前强制）**：synthetic unit-checks（threshold/TPR 嚴格不等號、d′ 公式與 ε 處理、worst-class、hard-mean、hardest-four tie-break、ranking sort key）＋ source scan（AST：無 `.files` 列舉、無 test_* 字串常量、npz 存取僅經白名單 guard、無模型載入呼叫、無 E/BND 協議注册）＋ 資料存取 audit（9 折 dry-run：ACCESS_LOG ⊆ 白名單、無 test_*、shape/NaN 检查）＋ hardness freeze 验证。全部通過前**不得執行實驗**。

**執行流程**：本节与 runner 规格 commit 冻结 → pre-run audit 通過 → （使用者確認後）執行實驗 → 回報協議比較＋完整 audit＋異常紀錄 → 停止。