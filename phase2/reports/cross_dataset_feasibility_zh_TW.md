# 任務五：跨資料集泛化可行性評估（Cross-Dataset Generalization Feasibility）

**日期**：2026-12-23
**性質**：研究可行性評估 + 本地可執行之替代實驗（open-set / proxy shift）
**原則**：先確認資料實際標註內容與可用性，不假設不同資料來源具有相同標籤；不捏造跨 Fab 實驗。

---

## 1. 本地資料集實際標註內容（已驗證）

| 項目 | 實際狀態 | 驗證方式 |
|---|---|---|
| 位置 | `project/data/wafer/pic/`（7,020 檔） | 目錄掃描 |
| 模態 | **光學 RGB 影像**（PIL 可讀） | Phase-1 loader |
| 標籤來源 | **僅資料夾名稱**，無任何 metadata | 目錄結構檢查 |
| 類別 | 9 類：Center, Donut, Edge-Loc, Edge-Ring, Local, Near-Full, Normal, Random, Scratch | `EXPECTED_CLASSES` |
| 切分 | train 5,607 / valid 702 / test 702 | Phase-1 audit A1 |
| 唯一性 | 7,011 個唯一 MD5，無重複 | Phase-1 audit A2 |
| Fab / 製程 / 機台 / 日期 metadata | **無** | 目錄掃描 |
| 資料來源 | **單一來源**（無第二 Fab） | 目錄掃描 |

**結論**：本地資料集為**單一出產來源**、無 fab 級 metadata。**單靠本地資料無法執行真正的跨 Fab 泛化實驗**——不存在「第二个 Fab」的影像或標籤。

## 2. WM-811K 可用性與模態差異（已查證）

| 項目 | WM-811K 實際狀態 |
|---|---|
| 規模 | 811,457 張 wafer map（46,393 lots）；172,950 張有標註 |
| 模態 | **die-level 二值 wafer map**（3-value encoding：0=外部/1=pass/2=fail），**非光學影像** |
| 類別 | 9 類 pattern：Center, Donut, Edge-Loc, Edge-Ring, **Loc**, Random, Scratch, **Near-full**, **none** |
| 分佈 | 極不平衡：none=147,431 vs Near-full=149（~989:1） |
| 取得 | Kaggle `qingyi/wm811k-wafer-map`（LSWMD.pkl，2.1 GB） |
| 標籤語意 | **Loc ≠ Local**（語意不同）、**none ≠ Normal**（none 為「無標註缺陷 pattern」，Normal 為光學影像中的正常類） |

**模態不匹配（关键）**：WM-811K 是 die 級二值 defect map，本地是晶圓光學 RGB 影像。两者**輸入模態、解析度雜訊特性、標籤語意皆不同**，無法直接做 domain adaptation（無 shared feature space、無對應標籤）。將 WM-811K 當作本地模型的「跨 Fab 測試集」属于**方法論錯誤**。

## 3. 跨 Fab 泛化研究判定

| 研究選項 | 可行性 | 判定 |
|---|---|---|
| 本地資料 → 第二 Fab 光學資料 | **不可行**（本地無第二 Fab 資料） | 需外部取得第二 Fab 光學影像（超出本專案資源） |
| 本地 → WM-811K 直接遷移 | **不可行**（模態不符） | 拒絕執行，理由如上 |
| WM-811K map → 合成光學影像對齊 | 理論可行但**無實際資料支撐** | 不執行（會捏造資料） |
| **本地 open-set / unknown-defect（LOCO）** | **可行** | ✅ 已執行（`openset_loco.py`） |
| **本地 proxy 成像條件移位** | **可行** | ✅ 已執行（`proxy_domain_shift.py`） |

**判定**：本專案**不適合**宣稱「跨 Fab 泛化」研究。誠實的研究定位為：(1) 單資料源內的 **open-set recognition / unknown defect detection**；(2) **成像條件 robustness**（blur/contrast/brightness/noise）作為 fab 差異的**代理**（proxy），並明確標註為 proxy 而非真實跨 Fab。

## 4. 實際執行之替代實驗

### 4.1 Open-set / Unknown Defect Detection（LOCO，9-fold）
- 方法：每次留出一個類別作為「未見缺陷」，其餘 8 類訓練（E7 recipe：HybridMS+SE、FocalLoss γ=2、rotation aug、best-by-val）；測試時計算 MSP / energy / entropy 分數，報告 AUROC 與 FPR@95TPR。
- 腳本：`phase2/src/openset_loco.py` → `phase2/results/openset_loco.json`。
- 意義：這是在**本地資料內可 rigorously 執行**的 unknown-defect 實驗，不需要外部資料。

### 4.2 Proxy 成像條件移位（domain-shift proxy）
- 方法：對獨立 test set 施加确定性成像移位（gaussian blur σ∈{0.5,1,2}、contrast ×{0.7,0.5}、brightness ±0.15、additive noise σ∈{0.05,0.1,0.2}），比較 baseline / hybrid / E7 的 accuracy 退化。
- 腳本：`phase2/src/proxy_domain_shift.py` → `phase2/results/proxy_domain_shift.csv`。
- 意義：模擬不同 fab 的照明/光學/感測差異，**明確標註為 proxy**。

## 5. Domain Adaptation / Domain Generalization 文獻定位

- WM-811K 是 wafer map 分類的標準公開基準（見 Kaggle `qingyi/wm811k-wafer-map`、GitHub `arijit-m/Wafer-map-defect-classification`），但其 die-level map 模態與本專案光學影像不同。
- 真正的跨 Fab domain adaptation 研究需要**兩個 Fab 的同模態光學資料**；本專案僅有單一出產來源，故此方向列為**未來工作**，不在本階段宣稱範圍內。

## 6. 結論

1. **本地資料集不適合研究跨 Fab 泛化**（單一出產來源、無 fab metadata）。
2. **WM-811K 無法作為 drop-in 跨 Fab 測試集**（模態與標籤語意不符）。
3. 本階段以 **LOCO open-set** 與 **proxy 成像移位** 兩個本地可執行實驗，誠實覆盖 unknown-defect detection 與成像 robustness，並明确標註其為本地/代理性質。
4. 跨 Fab 泛化列為未來工作，需外部第二 Fab 光學資料。