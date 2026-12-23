# 研究審查報告（Research Audit Report）— 第二階段・任務一

**審查日期**：2026-12-23
**審查對象**：第一階段 E0–E7 研究升級之全部結論（`reports/research_upgrade_zh_TW.md`）
**審查方法**：以論文審查標準逐項獨立驗證——重新计算（recompute）、檔案時序核對（mtime/provenance）、程式碼路徑檢查、以及以 validation-only 協議重做關鍵校準。所有審查結果以機器可驗證證據存於 `phase2/results/audit_results.json`（26 項檢查：22 PASS / 4 WARN / 0 FAIL；其中 2 個 WARN 经人工代码复核后降级，见 §4）。
**審查程式**：`phase2/src/audit.py`（可重跑：`cd phase2/src && python audit.py`）

---

## 1. 總結論表（結論 → 證據 → 可信度）

| # | 第一階段結論 | 獨立驗證結果 | 關鍵證據檔 | 可信度 |
|---|---|---|---|---|
| 1 | E0–E7 使用相同 Test Split | **成立** | `audit.py` A1/A4；`src/research_eval.py:57-67`（單一 `load_split_tensors` 路徑 + class-order assert）；D1 重算 4 個模型 test acc 完全一致 | 高 |
| 2 | 無資料洩漏／重複影像 | **成立** | A2：7,011 檔 → 7,011 個唯一 MD5（split 內、跨 split 皆 0 重複）；A3：eval transform 鏈無任何 Random 運算 | 高 |
| 3 | E7 實際架構與報告描述一致 | **成立**（_one处文字小瑕疵_） | C1：params=651,193 ✓、197 runtime tokens ✓、3 層 encoder/4 heads/FF256/pre-norm ✓、SE reduction=8 ✓、FocalLoss(γ=2) ✓；瑕疵：報告「各帶 ReLU+MaxPool」中 b4 實際無 MaxPool（f4 維度 128×28×28 之敘述仍正確） | 高 |
| 4 | 135° 旋轉結果可重現 | **成立** | D2：E7@135° 重算 = 0.9872（與 `rotation_sweep.csv` 完全一致）；E7@90°=0.99、@180°=0.9872、ms_rot_se@135°=0.9872 皆精確重現；G1：ms_nose 在 **validation** 上同样崩潰（@135°=0.4487）→ 現象在獨立資料上重現 | 高 |
| 5 | Model selection 未用 test set | **大体成立，兩处例外**（見 §3、§4） | B2/B3：trainer 以 validation 選模、16/16 checkpoint 的 val_accuracy 與 history CSV 最佳值一致；例外①：energy τ 掃描在 test 上進行（E2）；例外②：E7 的「提案模型」角色部分依据 test rotation 結果（G2，已以 validation 掃描補救） | 中–高 |
| 6 | Multi-Scale／Rotation／SE／Focal 各自貢獻 | **數字正確；統計效力待多 seed 確認** | `ablation_summary.csv` 與 metrics JSON 一致（B3、D1）；但 ablation 為單 one seed（42），+0.29pp 等級的差異是否超出 seed 雜音 → 任務二多 seed 執行中 | 中（待 Task 2 升級） |
| 7 | Energy Pruning 校準獨立 | **不成立 → 已修復** | E1/E2：Phase-1 τ 掃描直接在 test 上進行並由 test 數字選擇 τ=0.8；本階段以 pre-registered 規則在 validation 上重校準（τ*=0.7），test 影響量化見 §3.1 | 低→已修復 |
| 8 | OOD 評估合理 | **方法合理、但為合成 OOD** | H1：240 張合成紋理（noise/gradient/checkerboard/blob，seed=0 固定）；rotated wafer 正確地排除為 in-distribution；temperature scaling 以 valid 拟合；限制：合成 OOD ≠ 真實 fab 偏移（報告已自我披露） | 中 |
| 9 | Latency benchmark 公平 | **方法學公平** | H2：同一 GPU/test tensors/解析度/batch sizes；20-batch warm-up；每次 repeats 前 `torch.cuda.synchronize()`；5 次重複；model-only 與 end-to-end 分開報告；FLOPs 以 FlopCounterMode（grad-enabled forward，文件已注明 inference mode 會隐藏 fused encoder）。注意：與 co-tenant 程序共享 GPU 時絕對值可能漂移，但同一 run 內之相对比较公平（std ≤ 0.015ms） | 高（附 caveat） |
| 10 | DTP scorer saturation 分析 | **成立，provenance 完整** | D1：E5=0.9858 由现存 v2 checkpoint 精確重現；時序：v2 retrain ckpt 19:50 → metrics 20:02（其後）；失敗的 hardmask v1 保留為 `dtp_rot_hardmask_v1_failed_*`；`dtp_calibration.json`：adaptive 每張恰好 25 tokens（θ=1.0 飽和） | 高 |

---

## 2. 資料與協定審查細節（檢查 A、B、C、D）

### A. 資料切分（全部 PASS）
- **A1**：train=5,607 / valid=702 / test=702；test 每類恰好 78 張；三個 split 的資料夾類別順序皆等於 `EXPECTED_CLASSES`（9 類，sorted）。
- **A2**：7,011 個檔案 → **7,011 個唯一 MD5**；split 內與跨 split 重複數皆為 0。第一階段「無洩漏」結論 independently 成立。
- **A3**：訓練 transform 鏈 = `[RandomRotation, Resize, ToTensor]`；評估鏈 = `[Resize, ToTensor]`——評估端**零**隨機運算，增強僅作用於 train。
- **A4**：所有評估 section 共用 `load_split_tensors(data_root, "test")`：ImageFolder（檔案排序）+ `shuffle=False` + class-order assert ⇒ 所有模型餵入完全相同的 tensor 序列。E0–E7 相同 test split 成立。

### B. 訓練協定（B1 WARN→已釐清、B2 WARN→人工覆核為 PASS、B3 PASS）
- **B1**：16 個 config 檔，seed=42 / epochs=20 / batch=16 / Adam / lr=0.001 全部一致。**WARN 原因**：config 未記錄 `data_root` 欄位（文獻文件缺口，非不一致）；data split 一致性由 A4 的代码路徑保证。
- **B2**：审查脚本的宽匹配 heuristics 给出 WARN；**人工代码复核结果为 PASS**：`trainer.py:60` `train_ds_plain, valid_ds, _ = splits["train"], splits["valid"], splits["test"]` —— test split 被取用後立即丢弃（`_`），訓練迴圈只使用 train_loader/valid_loader；選模條件為 `val_acc > best["val_accuracy"]`（trainer.py:142）。**訓練期間从未載入 test。**
- **B3**：16/16 checkpoint 的 `val_accuracy` 與对应 history CSV 的最佳 val_accuracy 完全一致；所有 checkpoint 的 `class_to_idx` 與 `EXPECTED_CLASSES` 一致。無「事后改分」痕跡。

### C. E7 架構一致性（PASS）
C1 重算與除錯：
- params = **651,193**（與報告、`ablation_summary.csv` 一致）；
- runtime tokens = **197**（196 + CLS，以 forward hook 实测）；
- backbone 3→32→64→96→128；lat2=Conv2d(64→128,1×1)、lat3=Conv2d(96→128,1×1)；fusion = pool(f4)+pool(lat3(f3))+pool(lat2(f2)) @14×14；SE reduction=8（128→16→128）；encoder 3 層、4 heads、FF=256、norm_first=True、GELU；head=Linear(128→9)；loss 欄位 = `"FocalLoss(gamma=2)"`。
- **唯一文字瑕疵**：報告 §2 架構圖註記「各帶 ReLU+MaxPool」——實際 b4 只有 Conv+ReLU（無 MaxPool），f4 維持 28×28；報告同時標註的 f4 shape（128×28×28）正確，不影響任何數字。

### D. 可重現性（全部 PASS）
| 模型 | 重算 test acc | 储存值 | Phase-1 宣稱 |
|---|---|---|---|
| baseline (E0) | 0.9459 | 0.9459 | 0.9459 ✓ |
| hybrid (E1) | 0.9886 | 0.9886 | 0.9886 ✓ |
| dtp_rot (E5) | 0.9858 | 0.9858 | 0.9858 ✓ |
| ms_rot_se_focal (E7) | 0.9915 | 0.9915 | 0.9915 ✓ |

Rotation 重現（同一 `rotate_tensor` code path，bilinear）：

| 模型 | @90° | @135° | @180° |
|---|---|---|---|
| ms_rot_se_focal (E7) | 0.9900 ✓ | **0.9872 ✓** | 0.9872 ✓ |
| ms_rot_se | 0.9886 ✓ | **0.9872 ✓** | 0.9886 ✓ |

**135° 結論判定：可重現（精確到小數 fourth 位）。** 且 ms_nose 的 135° 崩潰在 validation split 上独立重現（0.4487，見 §4 G1）——即使不重跑 ms_nose 的 test，該現象已有兩個独立 split 的證據。

### DTP provenance 時序（任務一「重複實驗」檢查）
1. 主鏈 original dtp_rot 訓練發散（best val 0.5271 @ ep8，`training_research.log:119-140`）＝ hardmask v1；其權重與 history 已以独立名稱保留（`dtp_rot_hardmask_v1_failed_best.pth`，19:39）。
2. v2 retrain（19:47–19:50，soft-gate 修正版）：best val 0.9886 @ ep18 → 现存 `dtp_rot_best.pth` + `dtp_rot_history.csv`。
3. E5 的 metrics（20:02）**晚於** v2 ckpt（19:50）→ E5 列的數字来自现存 v2 checkpoint，且本審查已精確重現（D1）。
4. **Provenance 缺口（低嚴重度）**：original 失敗run 的 history CSV 被 v2 retrain 覆写（同名檔案）；失败 run 的完整 epoch 軌跡仍存於 `training_research.log`。无結果捏造風險，但建議未來 retrain 一律加版本后缀。

---

## 3. 兩处協定問題與影響量化

### 3.1 Energy Pruning 校準不獨立（E2 WARN → 已修復）
**發現**：`sec_energy_pruning`（`research_eval.py:217-254`）直接在 **test** 上做 τ 掃描，Phase-1 由 test 數字選擇 τ=0.8 並宣稱「零 accuracy 損失下 token −24%」。這属于 hyperparameter 由 test  informed。

**修复（本階段，pre-registered 規則）**：在 **validation** 上重做 τ 掃描；規則＝「在 valid_acc ≥ valid_acc(τ=1.01) 的 τ 中選 mean_tokens 最小者」；選定後只在 test 上評估一次。

| 模型 | valid 掃描（acc） | τ*（valid-based） | test @ τ* | Phase-1（test-based） |
|---|---|---|---|---|
| hybrid_focal | 0.7:0.9929 / 0.8:0.9943 / 0.9:0.9957 / 0.95:0.9943 / 0.99:0.9929 / 1.01:0.9929 | **0.7** | **0.9815** | τ=0.8 → 0.9858 |
| hybrid_rot | 全 τ：0.9915（0.99 除外：0.9900） | **0.7** | **0.9815** | τ=0.8 → 0.9815 |

**影響判读**：
- hybrid_rot：τ*=0.7 與 Phase-1 結論相同（test 0.9815）→ 原結論稳健。
- hybrid_focal：strict validation-only 協議下，最大修剪且 valid 無損的Operating point 是 τ=0.7（token −35%），其 test = 0.9815（vs 無修剪 0.9858，−0.43pp）。Phase-1 的「τ=0.8 零損失」是 test-informed 的；在公平協議下「零損失」應改述為「**validation 零損失**（τ≤0.9 於 valid 均 ≥ baseline），test 端代價 −0.43pp（τ=0.7）或 0（τ=0.8，但該選擇由 test 做出）」。
- **論文写進規則**：報告引用 energy pruning 結果時必須標明校準 split。本階段所有新校準一律 validation-only。

### 3.2 E7 的「提案模型」選擇（G2）
**發現**：以 validation accuracy 单选，最高的是 **ms_se（0.9986）**，不是 E7（0.9886）。Phase-1 選 E7 的依據之一（rotation robustness）是在 **test** 上量測的。

**补救（本階段）**：在 **validation** 上重做 rotation 掃描（0/90/135/180/225°，同一 code path）：

| 模型 | 0° | 90° | 135° | 180° | 225° |
|---|---|---|---|---|---|
| ms_se | 0.9986 | 0.9430 | 0.8490 | 0.8704 | 0.9231 |
| ms_nose | 0.9858 | 0.4886 | **0.4487** | 0.4829 | 0.5712 |
| ms_rot_se | 0.9929 | 0.9900 | 0.9843 | 0.9886 | 0.9843 |
| **E7 (ms_rot_se_focal)** | 0.9886 | 0.9900 | **0.9886** | 0.9929 | 0.9886 |

**結論**：仅凭 validation 即可完整支持「rotation augmentation + SE 消除 90–225° 崩潰」的選型結論（ms_nose/ms_se 在 valid 上同样崩潰，E7 在 valid 上全角度 ≥0.984）。E7 相對於 ms_rot_se 的增量（focal，test +0.29pp）仍属 test 量測——其統計意義由任務二的多 seed 配对比較判定。此外：ms_se 的 0.9986 val 与其 test 0.9886 的落差也顯示 val/test 各有 ±1pp 等級的杂音，支持任務二信心区间的必要性。

---

## 4. 其余檢查（F、H）

- **F1（worst-class 名稱核對，PASS）**：報告表格中所有 worst-class 標註與 stored metrics JSON 一致：E0=Local(0.7436)、E1=Edge-Ring(0.9744)、E3=Random(0.9615)、**E3c=Near-Full(0.9615) ✓（第一階段遗留的未核實項，現已確認報告無誤）**、E5=Random(0.9231)、**E6=Random(0.9359) ✓**、E7=Random(0.9615)。
- **H1（OOD，PASS with limitation）**：合成 OOD（4 类×60，seed=0）設計正確地把 rotated wafer 排除為 in-distribution；entropy-AUROC 失效（0.0144–0.18）是真实的负面結果而非實作錯誤（max-prob AUROC 0.60–0.99 對照）。限制：合成紋理 != 真實跨 fab 偏移——任務五处理。
- **H2（Latency，PASS with caveat）**：方法學如 §1#9 所述；唯一 caveat 為 co-tenant GPU 负载（审查期间 GPU 同时有其他程序）——所有 Phase-1 benchmark 為同一 run 内顺序量測，相互比較有效。

---

## 5. 對第一階段結論的最終判定

| 判定 | 項目 |
|---|---|
| **完全成立（高可信）** | 無資料洩漏；相同 test split；E7 架構描述；135° 可重現；D1 四项 test acc 精確重現；DTP saturation 分析與 provenance；latency 方法學 |
| **成立但需改述（中–高可信）** | 「Energy pruning 零損失」→ 需標明校準 split（validation-only 下 τ*=0.7、test −0.43pp）；「E7 為提案模型」→ 選型理由需以 validation rotation 掃描支持（本報告 §3.2 已補） |
| **待多 seed 確認（中可信）** | +0.29pp（E7−E1）等小差異的統計顯著性 → 任務二（seeds 43–46 訓練中）；ablation 單 seed 限制 |

**審查結論**：第一階段無捏造、無洩漏、核心數字全部可精確重現；兩处協定缺陷（energy τ 以 test 校準、提案模型Selection部分依据 test）均已量化影响並以 validation-only 協議修復。研究結論整體可信，論文写作時须采用本報告 §3 的改述。

---

*所有数字要點：本報告引用的每個數值皆可在 `phase2/results/audit_results.json`（26 項檢查的機器可讀結果）或 Phase-1 原始檔案中查證。審查过程未修改任何 Phase-1 檔案。*