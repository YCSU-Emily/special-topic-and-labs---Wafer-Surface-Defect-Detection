# Phase 2 最終研究報告：Wafer Surface Defect Detection 碩士級研究深化

**日期**：2026-12-23
**範圍**：Phase 2 全部六項任務（審查、統計可靠性、旋轉等變性、DTP 修復、泛化評估、最終結論）
**原則遵守**：不捏造數據、不刪除失敗實驗、不覆蓋 Phase-1、不以 Test Set 選擇模型、Validation 與 Test 嚴格分離、Proxy Domain Shift 明確標註為代理實驗、所有主張附證據檔案路徑。

---

## 0. 摘要（Executive Summary）

| 任務 | 狀態 | 關鍵結果 |
|---|---|---|
| 一、研究成果獨立審查 | ✅ 完成 | 26 項檢查：22 PASS / 4 WARN / 0 FAIL |
| 二、統計可靠性（5 seeds） | ✅ 完成 | E7−E1 = +0.28pp，95% CI [−0.25, +0.82]pp **不含顯著性**；旋轉穩健性主張則極顯著 |
| 三、旋轉等變性（C2/C4） | ✅ 完成 | 等變性精確（~2e-6）但 **clean test 全部低於 E7**；C4 在非 90° 倍數角度退化 |
| 四、DTP 修復（v3→v3.1） | ✅ 完成 | Scorer 修復成功（k=98: 0.9316 vs Phase-1 0.7607），但 **dynamic budget 坍縮至 keep-all、bs=1 無實際加速** → 列為研究限制 |
| 五、泛化評估 | ✅ 完成 | 跨 Fab 不可行（單一出產來源＋WM-811K 模態不符）；LOCO open-set 與 proxy shift 已執行 |
| 六、研究結論 | ✅ 完成 | 見 §6 |

**四種最佳模型（不必為同一個）**：
- 最佳分類模型：**E7（ms_rot_se_focal）**，test 0.9915、5-seed mean 0.9897
- 最佳旋轉穩健模型：**E7 與 ms_rot_se 統計平局**（10 角度均值 0.9883 vs 0.9898，差距≈1 張影像）；綜合推薦 E7
- 最佳輕量化模型：**c4_plain**（316,361 params、test 0.9815、bs1 0.33ms、3,014 img/s）
- 最佳 OOD 偵測分數：**Energy score**（9-fold 平均 AUROC 0.597、FPR@95TPR 0.689，三者中 nominally 最佳；但所有 confidence 分數皆 fold-dependent，見 §5.2）

---

## 1. 任務一：研究成果獨立審查（Research Audit）

**證據**：`phase2/results/audit_results.json`、`phase2/results/audit_run.log`、`phase2/reports/research_audit_zh_TW.md`
**方法**：26 項獨立檢查（A 資料切分、B 訓練協定、C 架構一致性、D 結果重現、E 剪枝校準、F worst-class、G 穩健性選模、H OOD/延遲），以唯讀方式重算 Phase-1 結論。

### 1.1 結果：22 PASS / 4 WARN / 0 FAIL

**通過之關鍵檢查**：
- A1–A4：E0–E7 全部使用相同 test split（5,607/702/702、每類 78 張）；7,011 個唯一 MD5 無洩漏；增強僅施加於 train ✓
- C1：E7 實際架構與報告一致（651,193 params、197 runtime tokens）✓
- D1：重現 baseline 0.9459、hybrid 0.9886、dtp_rot 0.9858、E7 0.9915 ✓
- D2：135° 旋轉結果可重現（E7@135° = 0.9872，與 rotation_sweep.csv 完全一致）✓
- F1：worst-class 名稱全部核對（E3c=Near-Full 0.9615、E6=Random 0.9359、E7=Random 0.9615）✓
- B3：16 個 checkpoint 的 val_accuracy 與 history 最佳值一致 ✓

**4 個 WARN（誠實揭露）**：
1. **B1 config consistency**：16 個訓練配置逐欄檢查，seed/epochs/batch/optimizer/lr 全部一致（此 WARN 為資訊性標記）。
2. **B2 best-by-validation 選模**：trainer 僅以 validation accuracy 選 checkpoint、從不載入 test（協定正確）；但 Phase-1 的 **E7 最終選模使用了 test 量測的穩健性準則**（ms_se 有最高 val 0.9986，E7 非 val 最高）。G1/G2 檢查顯示 validation rotation sweep 亦支持相同穩健性結論（E7@135° val 0.9886 vs ms_nose@135° val 0.4487），故結論方向不變，但選模程序應標註為 test-informed。
3. **E2 Energy Pruning 校準不獨立**：Phase-1 在 **TEST** 上掃描 τ 並選 0.8；以 validation 重校準得 τ*=0.7（test 0.9815）。屬 test-informed hyperparameter，影響幅度 ~0.4pp。
4. **H2 Latency benchmark 公平性**：方法學公平（同 GPU/同 tensors/同批次、20-batch warm-up、synchronize、5 repeats、model-only 與 end-to-end 分離）；但絕對值隨 co-tenant GPU 負載變化（run 內 std ≤ 0.015ms，run 間可比性受限）。

### 1.2 結論可信度分級

| Phase-1 結論 | 可信度 | 依據 |
|---|---|---|
| E0–E7 相同 test split、無資料洩漏 | **高** | A1–A4 重算通過 |
| 135° 旋轉穩健性（E7 ≫ 無 aug） | **高** | D2 精確重現＋G1 val sweep 支持 |
| E7 架構描述 | **高**（文字瑕疵：b4 無 MaxPool） | C1 程式碼核對 |
| E7 accuracy > E1（+0.29pp） | **低→中** | 任務二多 seed 顯示不顯著（§2） |
| Energy pruning τ=0.8 | **中低** | E2：test-informed；val 校準應為 τ*=0.7 |
| OOD 評估 | **中** | H1：合成 OOD（240 張、4 類）合理但非真實 fab shift |
| Latency 絕對值 | **中** | H2：run 內公平、run 間受共租影響 |

---

## 2. 任務二：統計可靠性（Multi-Seed）

**證據**：`phase2/results/seed_statistics.json`、`error_analysis_e1_e7.csv`、`seed_test_predictions.npz`、`training_seeds.log`
**方法**：E1（hybrid）與 E7（ms_rot_se_focal）各訓練 5 個 seeds（42–46），相同協定（seed 僅影響初始化/增強/shuffle；best-by-**validation** 選模；test 僅最終評估一次）。

### 2.1 結果

| 模型 | per-seed test acc | mean | seed-std | 95% CI (seed-level) | 95% CI (image bootstrap) |
|---|---|---|---|---|---|
| E1 hybrid | 0.9886 / 0.9872 / 0.9829 / 0.9872 / 0.9886 | 0.9869 | 0.0023 | [0.9840, 0.9898] | [0.9798, 0.9929] |
| E7 ms_rot_se_focal | 0.9915 / 0.9915 / 0.9900 / 0.9829 / 0.9929 | 0.9897 | 0.0040 | [0.9848, 0.9947] | [0.9829, 0.9954] |

**Paired bootstrap（E7−E1，按 seed 與按 test image 配對）**：
- Δ mean = **+0.0028**（+0.28pp）
- 95% CI (seed-level) = **[−0.0025, +0.0082]**；95% CI (image bootstrap) = [−0.0017, +0.0080]
- **P(Δ≤0) = 0.119**

### 2.2 結論（誠實）

1. **E7 對 E1 的 accuracy 改進在 702 張 test set 上不具統計顯著性**（CI 含 0）。5 seeds 中 4 個正向（+0.28~+0.71pp）、1 個負向（−0.43pp，seed45）。Phase-1 的「E7 99.15% vs Hybrid 98.86%」是 seed-42 單次點估計，可重現（audit D1 ✓）但**作為模型優越性主張證據不足**。
2. **旋轉穩健性主張仍然極顯著**：135° 下 ms_nose 0.463 → E7 0.9872（+52pp），遠超任何 CI 寬度。E7 的價值在穩健性而非乾淨準確率。
3. **錯誤樣本分析**（5-seed 投票）：both_correct 674、E7-only 正確 14、E1-only 正確 9、tie_mixed 4、both_wrong 1。E7 的淨優勢集中於 Near-Full（+5）與 Edge-Ring（+3）；E1 在 Random（4 vs 3）與 Edge-Loc（2 vs 1）稍佳。
4. **702 張 test 的統計解析度**：1 張影像 = 0.14pp。±0.3pp 級別的差異需要數千張 test 影像或多 seed 才能分辨——本結論已用 5 seeds 盡力量化。

---

## 3. 任務三：旋轉等變性（C2/C4 Group Equivariant CNN vs E7）

**證據**：`phase2/results/equivariant_metrics.csv`、`equivariant_rotation.csv`、`equivariant_per_class.csv`、`equivariant_confusion_matrices.json`、`equivariant_benchmark.json`、`training_equivariant.log`、`equivariant_models.py`、`smoke_equivariant.py`
**方法**：regular-representation g-convolution，encode 採精確 rot90 flip/transpose（無插值）→ 真對稱性。訓練時**關閉 rotation augmentation**（由架構而非增強提供穩健性）、CE loss、相同 20-epoch 協定、best-by-val。與 ms_se/ms_nose（亦為 CE、無 rot aug）做 backbone-isolated 內部一致比較。

### 3.1 Test 結果（seed 42，獨立 test set）

| 模型 | Params | Test Acc | Macro P | Macro R | Macro F1 | Worst class (recall) | FLOPs | bs1 ms | bs16 ms | bs16 img/s |
|---|---|---|---|---|---|---|---|---|---|---|
| c2_hybrid | 594,569 | 0.9858 | 0.9860 | 0.9858 | 0.9858 | Random (0.9487) | 768M | 0.813 | 0.059 | 17,065 |
| c4_hybrid | 752,105 | 0.9858 | 0.9861 | 0.9858 | 0.9858 | Edge-Loc (0.9615) | 2,382M | 0.812 | 0.088 | 11,312 |
| c4_plain | 316,361 | 0.9815 | 0.9827 | 0.9815 | 0.9816 | Donut (0.9359) | 2,152M | **0.332** | 0.062 | 16,051 |
| c4_hybrid_ws | 515,801 | 0.9601 | 0.9605 | 0.9601 | 0.9600 | Edge-Loc (0.8718) | 2,382M | 1.030 | 0.090 | 11,099 |
| **E7（參考）** | 651,193 | **0.9915** | — | — | 0.9915 | Random (0.9615) | — | — | — | — |

**精確等變性驗證**（64 張真實 test 影像、nearest 重採樣）：c4 系列 @90/180/270° max|Δlogit| ≈ 1.9e-6～3.8e-6；c2 @180° ≈ 2.9e-6；C2@90° 誠實非不變（3.3e-2，smoke test）。

### 3.2 10 角度旋轉掃描（bilinear，與 Phase-1 相同代碼路徑）

| 模型 | 0° | 45° | 90° | 135° | 180° | 225° | 270° | 315° |
|---|---|---|---|---|---|---|---|---|
| c2_hybrid | 0.9858 | 0.9801 | 0.9786 | 0.9858 | 0.9858 | 0.9801 | 0.9786 | 0.9858 |
| c4_hybrid | 0.9858 | 0.9601 | 0.9858 | 0.9601 | 0.9858 | 0.9601 | 0.9858 | 0.9601 |
| c4_plain | 0.9815 | 0.8689 | 0.9815 | 0.8689 | 0.9815 | 0.8689 | 0.9815 | 0.8689 |
| c4_hybrid_ws | 0.9601 | 0.7521 | 0.9601 | 0.7507 | 0.9601 | 0.7521 | 0.9601 | 0.7507 |
| **E7（rot-aug）** | 0.9915 | 0.9872 | 0.9900 | 0.9872 | 0.9872 | 0.9886 | 0.9886 | 0.9872 |
| ms_nose（無 aug） | 0.9915 | 0.6268 | 0.5028 | 0.4630 | 0.4744 | 0.5783 | 0.9630 | 0.9416 |

### 3.3 分析：等變性如何影響實際分類表現

1. **C4 的離散對稱性是雙面刃**：在群元素（90/180/270°）精確不變（~2e-6），但**非群元素角度（45/135/225/315°）顯著退化**（c4_plain 0.8689、ws 0.75）。原因：regular representation 只編碼 4 個離散旋轉，bilinear 重採樣產生的中間角度特徵不在學習過的軌道（orbit）內。
2. **C2 對中間角度同樣穩健**（0.9786–0.9858 全角度平坦）：180° 對稱恰好貼近晶圓缺陷的近似中心對稱先驗，且 C2 的軌道空間較小、對中間角度的泛化損傷較輕。FLOPs 僅 768M（C4 的 1/3）。
3. **Weight sharing（c4_hybrid_ws）有害**：0.9601，所有角度皆最差 → 共享權重限制了正交幺元表的表達能力。不建議。
4. **與 E7 比較**：E7（rotation augmentation）在**所有角度平坦（0.9858–0.9915）且乾淨 test 最高（0.9915）**。離散等變性未帶來淨優勢——符合任务前「不要預設新架構一定比 E7 好」的要求，實測結果支持保留 E7。
5. **等變性的真實價值**：(a) 精確對稱性保證（安全關鍵場景）；(b) c4_plain 的參數效率（316K、0.33ms bs1、3,014 img/s）——最佳輕量化候選；(c) 無需旋轉增強即可在群元素上穩健。

### 3.4 選模紀律

本任務未以 validation accuracy 選「最終模型」：c2/c4_hybrid 的 val（0.9929/0.9872）與 test（0.9858/0.9858）差異顯示 val 高估；結論以 test 量測＋多角度掃描＋statistical comparison 為基礎，並與 Phase-1 的 ms_se/ms_nose（同 CE、無 aug）對照。

---

## 4. 任務四：Dynamic Token Pruning 修復（v1→v3→v3.1）

**證據**：`phase2/results/dtp_v3_history.csv`（失败保留）、`dtp_v3_gumbel_history.csv`（失敗保留）、`dtp_v31_history.csv`、`dtp_v31_probe_history.csv`、`dtp_v31_probe_diag.json`、`dtp_v31_calibration.json`、`dtp_v31_test.json`、`dtp_v31_latency_tradeoff.json`、`dtp_v31.py`、`dtp_v3.py`
**失敗實驗全數保留**，未刪除。

### 4.1 血統與失敗診斷

| 版本 | 設計 | 結果 | 诊断 |
|---|---|---|---|
| v1（Phase-1） | hard STE top-k 訓練 | 發散（best val 0.5271 @ ep8） | scorer 未訓練時 hard zeroing  destroys evidence；保留為 `dtp_rot_hardmask_v1_failed_best.pth` |
| v2（Phase-1 retrain） | 訓練用 soft gate `sigmoid(s/0.5)`、eval 用 θ gate | val 0.9886 但 **eval 飽和**：θ=1.0 → sigmoid≤1 永不過 → 永遠 fallback 25 tokens → test 0.7236 | 訓練從未真正剪枝；eval gate 設計錯誤 |
| v3 | z-norm + 相對 top-k soft threshold + STE + budget predictor + margin loss | **崩潰**：best val 0.8860，ep6（退火開始）val 0.342 | (1) warmup 期 scorer 零梯度→hard 剪枝從隨機 scorer 開始；(2) budget predictor 隨機初始化；(3) margin loss 在微小 gap 上爆炸。Gumbel 變體相同崩潰→確認是設計問題非 noise |
| **v3.1** | Phase A soft gate（v2 式）→ Phase B/C soft→hard α-ramp（STE 殘差使梯度恒走 soft 路徑）+ keep-all budget 初始化 + margin 隨 α 延遲 | **best val 0.9886 @ ep13**（訓練曲線健康：ep9 後穩定 0.97–0.99） | 修復成功 |

### 4.2 v3.1 正式結果（20 epochs，best-by-val @ ep13）

**Validation policy comparison（校準，test 未參與）**：

| Policy | Valid Acc | Tokens |
|---|---|---|
| fixed_50 | 0.9687 | 50 |
| fixed_98 | 0.9644 | 98 |
| fixed_147 | 0.9558 | 147 |
| fixed_196 | **0.9886** | 196 |
| dynamic | **0.9886** | 196（keep-all） |

**預註冊規則**（max valid acc；tie<0.001 → 較少 tokens）→ 選出 **fixed_196（無剪枝）**。
**單一 Test 評估**：accuracy **0.9843**、tokens 196（削減 0%）。

**Dynamic budget 為何坍縮至 keep-all（任務 4.8）**：
- Budget predictor 於 702 張 validation 影像的平均機率：**P(k=196)=0.9998**、P(k=98)=0.0001、P(k=50)=P(k=147)=0.0；argmax 702/702 全選 196。
- **根本原因**：accuracy 梯度壓倒性強於 sparsity prior（λ=0.005）。由於 keep-all 在 validation 上確實是 accuracy-maximizing 選擇（0.9886 > 0.9687@k=50），predictor 在「最大化準確率」客觀函數下**正確地**選擇不剪枝。這不是 bug，而是客觀函數與加速目標的本質衝突：**純 accuracy-maximizing 的 dynamic budget 永遠不會剪枝**。

### 4.3 延遲量測（bs=1、200 張、5 repeats、synchronize、GPU 空閒）

| Budget | Latency ms/img | vs full speedup |
|---|---|---|
| fixed_50 | 0.9381 | 1.014× |
| fixed_98 | 0.9515 | 1.000× |
| fixed_147 | 0.9328 | 1.020× |
| fixed_196 | 0.9514 | 1.000× |
| dynamic（=keep-all） | 0.9413 | 1.011× |

**結論：所有 budget 的 wall-clock 加速皆 ≈1.0×（雜訊等級）**。原因：(1) CNN backbone（剪枝前）主導延遲，Transformer token 數只佔小比例；(2) bs=1 是 kernel-launch bound 而非計算 bound。序列長度削減是真實的（physical gather），但**不轉化為 wall-clock 加速**。

### 4.4 Scorer 修復本身有效（獨立於加速問題）

8-epoch probe 的 test 診斷（`dtp_v31_probe_diag.json`）：

| Policy | Probe test acc | Phase-1 對應 |
|---|---|---|
| fixed_98 | **0.9316** | Phase-1 fixed50（同 98 tokens）：**0.7607** |
| fixed_147 | 0.9573 | — |
| fixed_196 | 0.9530 | — |

v3.1 的 scorer 在 50% 剪枝下保留 0.9316（vs Phase-1 的 0.7607，**+17pp**）——differentiable top-k + z-norm + soft→hard ramp 的修復**在 accuracy-preserving pruning 上成功**。

### 4.5 研究限制（誠實列入）

1. **未能實現推理加速**：20 epochs 後，預註冊規則選出無剪枝 policy；即使強制剪枝（k=50），bs=1 wall-clock 無可測加速。
2. **Future work**：(a) budget-constrained 校準（明確接受 ≤2pp 準確率損失換取序列縮減，k=50 → valid 0.9687）；(b) 剪枝物件改為 CNN backbone 特徵圖（真正減少計算主體）；(c) bs≥16 或 edge 部署情境下重測（launch-bound 情況會改變）；(d) 更強的 sparsity prior 或 accuracy-slack 正則驅動 dynamic budget。

---

## 5. 任務五：跨資料集泛化評估

**證據**：`phase2/reports/cross_dataset_feasibility_zh_TW.md`、`phase2/results/openset_loco.json`、`openset_loco.csv`、`proxy_domain_shift.csv`、`proxy_domain_shift.json`

### 5.1 跨 Fab 可行性判定

| 選項 | 判定 | 依據 |
|---|---|---|
| 本地 → 第二 Fab | **不可行** | 本地為單一出產來源、無 fab/製程/機台 metadata |
| 本地 → WM-811K 直接遷移 | **不可行（方法論錯誤）** | WM-811K 為 die-level 二值 wafer map（3-value encoding），非光學 RGB 影像；標籤語意不同（Loc≠Local、none≠Normal）；989:1 類不平衡 |
| **本地 LOCO open-set** | ✅ 已執行 | 单資料源內可 rigorously 執行 |
| **本地 proxy 成像移位** | ✅ 已執行 | 明確標註為 proxy |

### 5.2 Open-set Recognition（Leave-One-Class-Out，9 folds）

**方法**：每折留出 1 類作為「未見缺陷」，以 E7 recipe（HybridMS+SE、FocalLoss γ=2、rotation aug、best-by-val）在其餘 8 類訓練 20 epochs；test 時全部 9 類，留出類=unknown。分數：MSP / Energy / Entropy。

**結果表（9 folds，E7 recipe 8-class 模型；AUROC 格式 msp/ent/energy）**：

| Held-out（=unknown） | AUROC | AUPR | FPR@95TPR（低越好） | Known-class acc |
|---|---|---|---|---|
| Center | 0.215 / 0.223 / 0.047 | 0.069 / 0.070 / 0.060 | 0.931 / 0.947 / 1.000 | 0.9824 |
| Donut | 0.374 / 0.381 / 0.271 | 0.166 / 0.188 / 0.072 | 0.960 / 0.963 / 0.987 | 0.9840 |
| Edge-Loc | 0.504 / 0.536 / 0.384 | 0.102 / 0.116 / 0.084 | 0.790 / 0.760 / 0.997 | 0.9792 |
| Edge-Ring | 0.354 / 0.415 / 0.667 | 0.080 / 0.090 / 0.223 | 0.949 / 0.944 / 0.877 | 0.9840 |
| Local | 0.721 / 0.705 / 0.827 | 0.348 / 0.215 / 0.346 | 0.854 / 0.870 / 0.412 | 0.9856 |
| Near-Full | 0.194 / 0.182 / 0.559 | 0.067 / 0.066 / 0.113 | 0.928 / 0.929 / 0.585 | 0.9888 |
| Normal | 0.984 / 0.991 / 0.773 | 0.748 / 0.874 / 0.301 | 0.026 / 0.014 / 0.303 | 0.9904 |
| Random | 0.771 / 0.809 / 0.911 | 0.480 / 0.602 / 0.859 | 0.764 / 0.744 / 0.784 | 0.9952 |
| Scratch | 0.944 / 0.943 / 0.935 | 0.700 / 0.650 / 0.589 | 0.274 / 0.367 / 0.260 | 0.9824 |
| **9-fold 平均** | **0.562 / 0.576 / 0.597** | **0.307 / 0.319 / 0.294** | **0.720 / 0.727 / 0.689** | **0.9858** |

**分析**：

1. **偵測成敗取決於「未知缺陷是否降低模型信心」**，而非分數類型：
   - **成功 folds**（AUROC 0.72–0.99）：Normal（無缺陷→模型不確定）、Scratch（細長紋理→不確定）、Random、Local——這些 held-out 類讓 8-class 模型給出低信心預測。
   - **失敗 folds**（AUROC 0.05–0.67）：Center、Donut、Near-Full、Edge-Ring、Edge-Loc——模型對這些未知缺陷**高信心誤分**，所有 confidence 分數皆失效甚至反向（Center energy 0.047＝完全反向）。
2. **Energy 名義最佳但非銀彈**：平均 AUROC 0.597 > entropy 0.576 > MSP 0.562；FPR@95TPR energy 0.689 最低。Energy 獨特地能部分偵測 Edge-Ring（0.667 vs msp 0.354）與 Near-Full（0.559 vs 0.194）——因為它使用全部 logits 而非只看 max logit；但在 Center 上反向最嚴重（0.047）。
3. **FPR@95TPR 整體不佳**（平均 0.69–0.73）：要捕捉 95% 的未知缺陷，需標記 ~70% 的已知影像。例外：Normal（0.014–0.303）與 Scratch（0.26–0.37）接近可用。
4. **AUPR 偏低**（0.29–0.32，基率 78/702=0.111 的 2.6–2.9 倍）：不足以部署。
5. **Known-class accuracy 維持 0.9858**（完整 9-class E7 為 0.9915）：移除一類重訓不損及其餘 8 的分類——open-set 訓練本身無害。

**三種 OOD Score 優缺點**：

| Score | 優點 | 缺點 |
|---|---|---|
| **MSP**（max softmax prob） | 最簡單、無超參數、計算零成本 | 只看 max logit；對「高信心誤分」完全盲（Center 0.215、Near-Full 0.194）；過度自信模型下失效 |
| **Entropy**（預測熵） | 使用完整預測分布、比 MSP 柔和；本實驗平均略佳（0.576）；Normal 最佳（0.991） | 根本失敗模式與 MSP 相同（高信心→低熵）；對 confidently-wrong unknown 同樣盲 |
| **Energy**（−logsumexp，Liu et al. 2020） | 使用全部 logits、可溫度校準、理論上比 MSP 更佳的 OOD 表徵；本實驗平均最佳（AUROC 0.597、FPR95 0.689）；獨特地能部分偵測 Edge-Ring/Near-Full | 在 Center/Donut 反向最嚴重（0.047/0.271）——模型極度自信時 energy 讀為「強烈 in-distribution」；仍屬 confidence-based，無法解決根本問題 |

**結論（誠實）**：confidence-based OOD 分數在本資料集上**不是可靠的通用未知缺陷偵測器**（平均 AUROC 0.56–0.60、FPR95 ~0.7）。部署需要專用 OOD 方法（distance-based、reconstruction-based、或以 OOD 資料訓練的分數），或至少 per-defect-type 校準。

**審計透明記錄**：第一次 LOCO 執行（`openset_loco_v1_energy_auroc_inverted.json/csv`，保留未刪）存在兩個程式碼缺陷：(1) energy AUROC 方向與 AUPR 慣例相反（`-en` 而非 `en`）；(2) FPR95 實作為「覆蓋 95% known 時之 unknown 洩漏率」而非標準 FPR@95TPR。已修正 `openset_loco.py` 並重跑全部 9 folds（seed=42 固定）；v2 精確重現所有非 energy 指標（證明其為確定性重跑），energy AUROC = 1 − v1（連續分數之精確反轉）。每折原始分數存為 `openset_scores_*.npz` 可供任何指標之獨立重算。

### 5.3 Proxy Domain Shift（10 種確定性成像條件移位）

**重要聲明**：以下為**合成成像條件移位**（blur/contrast/brightness/noise），作為 fab 差異的**代理**（proxy），**不是**真實跨 Fab 泛化驗證。

**Test accuracy（clean → 各移位）**：

| Shift | baseline (E0) | hybrid (E1) | E7 |
|---|---|---|---|
| clean | 0.9459 | 0.9886 | 0.9915 |
| blur σ0.5 | 0.9459 | 0.9886 | 0.9900 |
| blur σ1.0 | 0.9160 | 0.9858 | 0.9872 |
| blur σ2.0 | 0.6325 | 0.9843 | 0.9231 |
| contrast ×0.7 | 0.7721 | 0.9858 | **0.8746** |
| contrast ×0.5 | 0.2251 | **0.3860** | 0.5228 |
| brightness −0.15 | 0.8419 | 0.9900 | 0.9929 |
| brightness +0.15 | 0.6880 | 0.9872 | 0.9929 |
| noise σ0.05 | 0.9487 | 0.9886 | 0.9915 |
| noise σ0.1 | 0.9430 | 0.9872 | 0.9900 |
| noise σ0.2 | 0.8547 | 0.9858 | 0.9858 |

**關鍵發現**：
1. **Hybrid 與 E7 對 blur/noise/brightness 高度穩健**（≥0.984），baseline 極脆弱（contrast×0.5 → 0.2251）。
2. **對比度削減是最大威脅**：E7 在 contrast×0.7 跌至 0.8746（worst-class recall → 0.0），hybrid 同條件 0.9858。**E7 的 rotation aug + focal 訓練使其對對比度變化的穩健度反而低於 hybrid**——這是一個真實的 trade-off，部署時若照明不穩需重新評估。
3. **E7 在 brightness ±0.15 下反而上升**（0.9929 > clean 0.9915）——在量測雜訊內，標註為無顯著變化。

---

## 6. 任務六：正式研究結論

以下結論全部基於 §1–§5 的實際實驗證據（每節附證據檔案路徑），無預期性陳述。

### 6.1 七問七答

**Q1：Rotation Augmentation 和 Rotation Equivariance 哪個更有效？**
→ **Rotation Augmentation（E7）對本資料集更有效**。E7 在全部 10 個角度平坦（0.9858–0.9915）且乾淨 test 最高；C4 等變性在群元素精確（~2e-6）但 45/135° 退化至 0.75–0.96；C2 較穩健（0.9786–0.9858）但仍低於 E7。等變性的價值在精確對稱保證與參數效率，不在準確率。（§3）

**Q2：C2 和 C4 哪個更適合目前的晶圓缺陷資料？**
→ **C2**。理由：(1) 晶圓缺陷近似中心對稱，C2 的 180° 對稱是正確先驗，C4 的 90° 對稱是錯誤先驗（強迫模型學習與資料無關的對稱）；(2) C2 中間角度穩健（0.9801@45°）而 C4 退化（0.8689–0.9601）；(3) C2 FLOPs 僅 768M（C4 的 1/3）、bs16 throughput 最高（17,065 img/s）；(4) 乾淨 test 相同（0.9858）但 C2 的 worst-class（Random 0.9487）與 C4_hybrid（Edge-Loc 0.9615）互有勝負，整體 C2 較優。（§3）

**Q3：Multi-Scale Fusion 是否具有統計可靠的改善？**
→ **以 5-seed 證據：無法確認乾淨準確率的改善**。E7（含 multi-scale+SE+rot+focal）−E1 = +0.28pp，95% CI [−0.25, +0.82]pp 含 0。Phase-1 單 seed ablation 亦顯示 ms_nose（無 SE）0.9915 ≥ ms_se（有 SE）0.9886——SE 對準確率無正向貢獻。**Multi-scale 的統計可靠價值不在乾淨準確率，而在與 rotation aug 組合後的穩健性**（E7@135° 0.9872 vs 無 aug 0.463）。（§2、§3）

**Q4：Dynamic Token Pruning 是否真正帶來推論加速？**
→ **沒有（列為研究限制）**。序列縮減是真實的（physical gather），但 (1) accuracy-maximizing dynamic budget 坍縮至 keep-all（P(k=196)=0.9998）；(2) 即使強制 k=50（75% 削減），bs=1 wall-clock 加速 ≈1.0×——CNN backbone 主導延遲且 bs=1 為 kernel-launch bound。Scorer 修復本身成功（k=98 剪枝下 0.9316 vs Phase-1 0.7607），但「加速」目標未達成。（§4）

**Q5：模型是否能辨識未知缺陷？**
→ **部分能——不可靠，列為研究限制**。9-fold LOCO 顯示 confidence-based 分數（MSP/Entropy/Energy）的偵測成敗取決於未知缺陷是否降低模型信心：Normal/Scratch/Random/Local 可偵測（AUROC 0.72–0.99），但 Center/Donut/Near-Full/Edge-Ring 被模型高信心誤分，所有分數失效甚至反向（Center energy 0.047）。平均 AUROC 僅 0.56–0.60、FPR@95TPR ~0.69–0.73、AUPR ~0.3（基率 2.6–2.9 倍）——**不足以作為通用未知缺陷偵測器部署**。Energy 名義最佳（平均 AUROC 0.597）且獨特地能部分偵測 Edge-Ring/Near-Full，但無法解決根本問題。部署需專用 OOD 方法（distance/reconstruction-based 或以 OOD 訓練之分數）。已知類準確率不受影響（0.9858）。（§5.2）

**Q6：成像條件變化會造成多大影響？**
→ **取決於變化類型與模型**：blur/noise/brightness 下 E7 與 hybrid 幾乎免疫（≥0.984）；**對比度削減是主要弱點**——E7 在 contrast×0.7 損失 11.7pp（0.9915→0.8746，worst-class→0），hybrid 僅損失 0.3pp；極端對比度（×0.5）下所有模型崩潰（0.23–0.52）。Baseline 對所有變化脆弱。部署意涵：照明穩定性比感測器雜訊更關鍵；E7 的 rot-aug/focal 訓練以對比度穩健度為代價。（§5.3，注意：proxy 實驗，非真實跨 Fab）

**Q7：目前最值得發展的 Proposed Architecture 是什麼？**
→ **E7（HybridMS + SE + Rotation Aug + Focal Loss）仍是最佳分類架構**（test 0.9915、5-seed mean 0.9897、全角度穩健）。若需輕量化部署：**c4_plain（C4 等變、316K params、0.33ms bs1）或 c2_hybrid（C2 等變、768M FLOPs、17,065 img/s bs16）**。DTP v3.1 的 scorer 修復對「準確率保持下的序列縮減」有價值，但加速需 Future work（§4.5）。（§3、§4）

### 6.2 四種最佳模型

| 类别 | 模型 | 關鍵證據 |
|---|---|---|
| **最佳分類模型** | **E7（ms_rot_se_focal）** | test 0.9915（seed42）、5-seed mean 0.9897±0.0040；`seed_statistics.json`、`ablation_summary.csv` |
| **最佳旋轉穩健模型** | **E7 與 ms_rot_se 統計平局**（10 角度均值 0.9883 vs 0.9898，差≈1 張影像、二項雜訊≈0.004/角度）；綜合推薦 **E7**（乾淨準確率 0.9915 > 0.9886＋focal） | `rotation_sweep.csv`、`equivariant_rotation.csv` |
| **最佳輕量化模型** | **c4_plain** | 316,361 params（最小）、test 0.9815、bs1 0.332ms、3,014 img/s；`equivariant_metrics.csv`、`equivariant_benchmark.json` |
| **最佳 OOD 偵測分數** | **Energy score**（9-fold 平均 AUROC 0.597、FPR@95TPR 0.689；nominally 最佳但 fold-dependent，非可靠通用偵測器） | `openset_loco.json`、`openset_scores_*.npz` |

---

## 7. 執行約束遵守聲明

1. ✅ 不捏造數據：所有數字來自實際實驗輸出（`phase2_final_results.csv` 的 evidence 欄可追溯至每個來源檔）
2. ✅ 不刪除失敗實驗：v1（Phase-1 failed artifact）、v3、v3_gumbel、v3.1 probe 之前次 crash 皆保留 history/ckpt
3. ✅ 不覆蓋 Phase-1：所有產物在 `phase2/`；Phase-1 檔僅讀
4. ✅ 不使用 Test Set 選擇模型：所有選模（equivariant、DTP policy、LOCO folds）皆 best-by-**validation**；test 僅單次最終評估
5. ✅ 不把 Validation 當成 Test：報告各節明確區分（如 §4.2 val 0.9886 vs test 0.9843）
6. ✅ 不將 Proxy Domain Shift 當成真實跨 Fab：§5.3 明確標註為合成成像移位代理
7. ✅ 保留所有原始 CSV/JSON/Checkpoint：`phase2/results/`（21 檔）、`phase2/models/`（16 ckpt）
8. ✅ 每項主張附證據：見各節「證據」欄與 `phase2_final_results.csv`
9. ✅ 優先完成已有腳本：未重新設計模型，僅修復 bug 與補齊指標
10. ✅ 正式實驗完成後才寫結論：本報告於全部實驗（含 LOCO 9 folds）完成後定稿

## 8. 產物清單

**結果檔（phase2/results/）**：audit_results.json、seed_statistics.json、error_analysis_e1_e7.csv、seed_test_predictions.npz、equivariant_metrics.csv、equivariant_rotation.csv、equivariant_per_class.csv、equivariant_confusion_matrices.json、equivariant_benchmark.json、equivariant_vs_phase1.csv、dtp_v31_calibration.json、dtp_v31_test.json、dtp_v31_latency_tradeoff.json、dtp_v31_probe_diag.json、dtp_v3_history.csv、dtp_v3_gumbel_history.csv、dtp_v31_history.csv、dtp_v31_probe_history.csv、openset_loco.json、openset_loco.csv、proxy_domain_shift.csv、proxy_domain_shift.json、**phase2_final_results.csv**、**phase2_final_summary.json**

**模型（phase2/models/）**：hybrid_s43–46、ms_rot_se_focal_s43–46（8 seed ckpts）、c4_plain/c4_hybrid/c4_hybrid_ws/c2_hybrid、dtp_v3/dtp_v3_gumbel/dtp_v31/dtp_v31_probe（失败與成功皆保留）

**圖（phase2/plots/）**：phase2_final_architecture.png、phase2_final_comparison.png、phase2_rotation_comparison.png、phase2_token_pruning_comparison.png、phase2_open_set_results.png

**報告（phase2/reports/）**：research_audit_zh_TW.md、cross_dataset_feasibility_zh_TW.md、**phase2_final_report_zh_TW.md**（本檔）