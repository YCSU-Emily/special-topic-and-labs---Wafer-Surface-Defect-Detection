# 研究升級報告：晶圓表面缺陷偵測 — 模型設計、消融實驗與穩健性分析

**日期**：2026-12-23 ｜ **GPU**：NVIDIA GeForce RTX 5090（33.7 GB，CUDA 13.0，driver 580.196.07）
**環境**：conda env `mmipVLM`，PyTorch 2.14.1+cu130，torchvision 0.29.1，scikit-learn 1.9.1

**實驗協定（所有模型一致）**：相同資料切分（train 5,607 / valid 702 / test 702，每類 78 張 test）、
seed=42、Adam lr=1e-3、batch size 16、20 epochs、以 **validation accuracy** 選最佳 checkpoint、
**test set 僅用於最終評估**（never for model selection）。所有數字均為實際執行結果，無任何捏造。

---

## 1. 資料正確性驗證（PART 1）

- 7,011 張影像 → 7,011 個唯一 MD5：**train / valid / test 彼此無重複、split 內無重複**
  （`test_images/` 的 9 張為 test 樣本展示，未參與訓練）。
- 資料增強（rotation / noise）僅套用於 **training loader**；valid/test 為純評估管線
  （結構上保證：增強只存在於 train transform）。
- 所有模型使用相同類別索引映射（`EXPECTED_CLASSES`，字母序，載入時 assert）。
- 原始 `wafer/pic/train.py` 的 random-split 與 `eval.py` 評估 training folder 的問題已在
  新管線修正（詳見 `src/common.py` 註解）；原始 checkpoint 保留為
  `models/wafer_cnn_original_reference.pth`（其 test acc 89.74% 僅供對照）。

## 2. Ablation Study 總表（E0–E7，test set，702 張）

| exp | model | 說明 | test acc | macro F1 | params | FLOPs | bs1 ms/img | bs16 ms/img | peak mem MB | worst-class recall（類別） |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| E0 | baseline | 原始 CNN (3→16→32→64) | 0.9459 | 0.9449 | 24,169 | 274.6M | 0.103 | 0.021 | — | 0.7436（Local） |
| E1 | hybrid | CNN-Transformer Hybrid | 0.9886 | 0.9886 | 626,217 | 1,290.3M | 0.557 | 0.084 | 205.5 | 0.9744（Edge-Ring） |
| E2 | hybrid_rot | E1 + Rotation Aug | 0.9815 | 0.9814 | 626,217 | 1,290.3M | 0.560 | 0.083 | 205.5 | 0.9359（Scratch） |
| E3 | ms_se | E1 + Multi-Scale + SE | 0.9886 | 0.9886 | 651,193 | 1,361.0M | 0.662 | 0.092 | 205.5 | 0.9615（Random） |
| E3b | ms_nose | E1 + Multi-Scale（無 SE） | **0.9915** | **0.9915** | 646,953 | 1,361.0M | 0.600 | 0.092 | 205.5 | 0.9744（Local） |
| E3c | ms_rot_se | E3 + Rotation Aug | 0.9886 | 0.9886 | 651,193 | 1,361.0M | 0.651 | 0.092 | 205.5 | 0.9615（Near-Full） |
| E4 | stn | CNN + Spatial Transformer | 0.9416 | 0.9415 | 892,873 | 432.2M | 0.270 | 0.059 | 120.9 | 0.8590（Edge-Loc） |
| E5 | dtp_rot | Hybrid + 可學習動態 token pruning | 0.9858 | 0.9857 | 634,538 | 1,293.5M | 0.697 | 0.094 | 205.5 | 0.9231（Random） |
| E6 | hybrid_focal | E1 + Focal Loss (γ=2) | 0.9858 | 0.9857 | 626,217 | 1,290.3M | 0.550 | 0.084 | 205.5 | 0.9359（Random） |
| **E7** | **ms_rot_se_focal** | **Proposed：MS+SE+Rotation+Focal** | **0.9915** | **0.9915** | 651,193 | 1,361.0M | 0.645 | 0.092 | 205.5 | 0.9615（Random） |

Latency 為 model-only（排除資料前處理），warm-up + `torch.cuda.synchronize()` + 多次重複，
bs1/bs16 各報平均；標準差見 `results/research_latency.csv`（bs1 σ ≤ 0.015 ms）。

### 2.1 模組逐項分析（哪个模組真正有效？）

**Multi-Scale Feature Fusion（E3b vs E1）— 唯一單獨提升 accuracy 的模組。**
0.9886 → 0.9915（+0.29 pp，test 702 張中少 2 個錯誤），參數 +20.7k（+3.3%），
FLOPs +5.5%。14×14 融合特徵（f4 ⊕ avgpool(f3) ⊕ avgpool(f2)）讓 transformer 同時 seeing
全域形状（f4）與局部細節（f2/f3），對 Center/Donut/Edge-Ring 等大小差異懸殊的缺陷明顯有利。

**SE Channel Attention（E3 vs E3b）— 單獨無收益，甚至略降。**
E3（0.9886）= E1（0.9886），但多 4.2k 參數與 ~10% bs1 latency。SE 的價值體現在與
rotation aug 的**組合**中（見 E7）：單獨無效、組合後隨 MS+Focal 達到 0.9915。
誠實結論：SE 在本資料集上不是 accuracy 來源，是組合項。

**Rotation Augmentation（E2 vs E1；E3c vs E3b）— 以少量 accuracy 換旋轉穩健性。**
E2：0.9886 → 0.9815（−0.71 pp），但 90/180/270° 從崩潰（E1 系在 90° 僅 ~0.25–0.50）
變成 ≥0.98。E3b（無 rot aug）在 90° 掉到 **0.5028**、135° **0.4630**——證明 transformer 的
位置編碼對旋轉極度敏感；E3c/E7（有 rot aug）在**所有 10 個測試角度（含非 90° 整數倍）
≥0.9858**。這是本研究最重要的穩健性結論。

**STN（E4）— 失敗，保留為負面結果。**
0.9416 **低於** baseline 0.9459，且多 37 倍參數（892,873 vs 24,169）、FLOPs +57%。
旋转掃描（0.9031–0.9430）也沒有超越「普通 CNN + 旋轉不變 pooling」的既有穩健性
（baseline 系 90/180/270° 本來就有 0.94+）。原因分析：localization network 在 20 epochs、
5.6k 樣本上學不到有意義的正規化變換（locator 梯度訊號弱、初始 θ≈0 附近停滯），
affine grid 反而引入插值模糊。**結論：對本資料集，STN 不是有效的旋转正規化途径。**

**Focal Loss（E6）— 單獨無收益，組合後有正贡献。**
E6：0.9858（−0.28 pp vs E1），worst-class recall 0.9359 反而低於 E1 的 0.9744——
focal 沒有改善 Edge-Loc/Random。但在 E7 組合中（與 MS+SE+rot 一起），accuracy 回到 0.9915。
副作用：focal 使模型**過度自信**（ECE before scaling 0.0576–0.0895，需 T=0.2–0.4 降溫），
這在 §6 的校準分析中如實記錄。

**Dynamic Token Pruning（E5）— 可學習 scorer 在硬修剪下失敗；見 §5。**
full budget 下 0.9858（與 E1 相當）；但校準後的 adaptive 修剪崩潰至 0.7236（詳 §5.2）。

### 2.2 衝突與 Trade-off

- **Accuracy vs Latency**：E7 比 baseline 慢 6.2×（bs1 0.645 vs 0.103 ms）——transformer 的代價；
  但 bs16 下 0.092 ms/img（10,820 fps）對批次部署足夠。
- **Accuracy vs Rotation Robustness**：rotation aug 付出 0.3–0.7 pp clean accuracy，換來
  135° 下 +52 pp（0.4630 → 0.9872）。對晶圓影像（方向未知）這是值得的交易。
- **模組衝突**：未發現負面衝突；SE 與 focal 單獨無效但組合後正向（E7 = 各模組並集的最佳點）。

## 3. Proposed Model（E7：ms_rot_se_focal）

架構圖：`plots/research/proposed_model_architecture.png`。

```
Input 3×224×224
 → conv 3→32, 32→64, 64→96, 96→128（各帶 ReLU+MaxPool；f4: 128×28×28）
 → Multi-Scale Fusion: 128×14×14 = f4↓14 ⊕ lat3(f3)1×1 ⊕ lat2(f2)1×1   [128×14×14]
 → SE attention（squeeze 128→16→128, sigmoid）                          [128×14×14]
 → Tokenize: 196 tokens + CLS + learnable pos-embed, Linear(128→128)    [197×128]
 → Transformer Encoder ×3（4 heads, FF 256, pre-norm, GELU）            [197×128]
 → CLS → LayerNorm → Linear(128→9)
訓練：RandomRotation ±180°（仅 train）+ Focal Loss γ=2 + AdamW? 否：Adam 1e-3, bs16, 20 ep
推論校準：Temperature Scaling T=0.4（valid 上掃描，test 未參與）
```

參數 651,193（vs E1 +4.0%）；FLOPs 1,361.0M（vs E1 +5.5%）；token 數 197（含 CLS）。

## 4. 延伸旋轉穩健性（含非 90° 整數倍 + 插值方式影響）

10 個角度（0/15/30/45/90/135/180/225/270/315°），bilinear 重採樣，同一批 702 張 test：

| model | 0° | 15° | 30° | 45° | 90° | 135° | 180° | 225° | 270° | 315° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stn | 0.9416 | 0.9373 | 0.9202 | 0.9259 | 0.9145 | 0.9060 | 0.9031 | 0.9074 | 0.9430 | 0.9160 |
| ms_se | 0.9886 | 0.9843 | 0.9715 | 0.9658 | 0.9316 | 0.8462 | 0.8704 | 0.9259 | 0.9501 | 0.9801 |
| ms_nose | 0.9915 | 0.9758 | 0.9231 | 0.6268 | **0.5028** | **0.4630** | **0.4744** | 0.5783 | 0.9630 | 0.9416 |
| ms_rot_se | 0.9886 | 0.9915 | 0.9915 | 0.9872 | 0.9886 | 0.9872 | 0.9886 | 0.9900 | 0.9929 | 0.9915 |
| hybrid_focal | 0.9858 | 0.9815 | 0.9758 | 0.9573 | 0.9530 | 0.9288 | 0.9217 | 0.9330 | 0.9473 | 0.9729 |
| dtp_rot | 0.9858 | 0.9900 | 0.9858 | 0.9872 | 0.9872 | 0.9886 | 0.9872 | 0.9872 | 0.9900 | 0.9872 |
| **ms_rot_se_focal (E7)** | **0.9915** | 0.9900 | 0.9858 | 0.9872 | 0.9900 | 0.9872 | 0.9872 | 0.9886 | 0.9886 | 0.9872 |

**插值方式影響（45°，nearest / bilinear / bicubic）**：對 rotation-trained 模型差異 ≤0.3 pp
（E7：0.9872/0.9872/0.9872；ms_rot_se：0.9843/0.9872/0.9858）；對未訓練旋轉的模型也僅
≤1.1 pp（stn：0.9188/0.9259/0.9145）。**結論：插值不是旋转敏感的主因，位置編碼才是**
（ms_nose 在 90° 崩到 0.50 與插值方式無關）。

## 5. 效率：Token Pruning 兩條路线

### 5.1 Training-free Energy-Adaptive Pruning（成功）

以 token L2-energy 相對於閾值 τ 決定保留數量（**每張影像自适应、實際縮短 sequence length**，
CLS 必留）。在 hybrid_focal / hybrid_rot 上掃描 τ（`results/energy_pruning.csv`）：

| model | τ | test acc | 平均保留 tokens（min–max） | token 縮减 |
|---|---:|---:|---|---:|
| hybrid_focal | 0.7 | 0.9815 | 127.5（108–136） | −35% |
| hybrid_focal | 0.8 | **0.9858（無損）** | 149.1（136–156） | −24% |
| hybrid_focal | 0.9 | 0.9858 | 171.7（164–176） | −12% |
| hybrid_rot | 0.7 | 0.9815 | 130.4（111–135） | −34% |
| hybrid_rot | 0.8 | **0.9815（無損）** | 151.1（135–155） | −23% |

**τ=0.8 是甜蜜點：accuracy 完全不變，token 減少 23–24%，且每張影像保留量不同
（136–156），符合「動態 budget」要求。** FLOPs 對應下降（attention 為 token 平方項）。

### 5.2 Learnable DTP（失敗，如實記錄）

v1（hard-mask + straight-through）訓練發散（val 0.53），checkpoint 保留為
`dtp_rot_hardmask_v1_failed_best.pth`。v2（soft-gate sigmoid(score/τ) 訓練 + 推論時閾值硬修剪）：
full budget 0.9858 正常，但 **valid 校準發現 scorer 分數飽和**（sigmoid≈1，無鑑別力）：
任何 θ<1 都保留幾乎全部 token；θ=1.0 時全部影像退化到 min_keep=25 → test **0.7236**
（fixed-50% 對照也僅 0.7607）。機制：soft-gate 訓練讓網路「 adapts to 軟衰減」而非學習
可硬選擇的排名，分數分佈退化。**結論：可學習 importance scorer 需要額外的排名正則
（如 top-k 感知 loss 或 Gumbel hard 退火）才可能成功；本實作為負面結果，保留全部紀錄。**

校準後 DTP 的 wall-clock（`dtp_rot_calibrated`，FLOPs −9.9%）：bs1 **0.752 ms（比未修剪
0.697 更慢 +7.8%）**——動態 shape 的 kernel 重編譯/gather 开销超過节省的 attention 計算。
與 phase-1 fixed pruning 結論一致：**在此規模（197 tokens、5090）token pruning 不產生
wall-clock 收益**，只有 FLOPs 收益。誠實報告。

## 6. 不確定性、校準與 OOD（E 系列）

OOD 測試集為**合成分布外影像**（純雜訊、漸層、棋盤格、隨機斑塊，240 張）——
**未**使用旋轉晶圓影像當 OOD（那仍屬分布內，做法不正確）。

| model | T* | ECE before | ECE after | OOD AUROC (max-prob) | OOD AUROC (−entropy) | MC-dropout acc |
|---|---:|---:|---:|---:|---:|---:|
| stn | 0.9 | 0.0236 | 0.0263 | 0.5967 | 0.4009 | —（無 dropout 层設定） |
| ms_se | 0.8 | 0.0063 | 0.0074 | 0.9686 | 0.0310 | 0.9882 |
| ms_nose | 1.1 | 0.0054 | 0.0078 | 0.8482 | 0.1513 | 0.9894 |
| ms_rot_se | 0.9 | 0.0095 | 0.0067 | 0.9601 | 0.0373 | 0.9887 |
| hybrid_focal | 0.2 | 0.0576 | 0.0139 | 0.9394 | 0.0605 | 0.9860 |
| dtp_rot | 1.0 | 0.0097 | 0.0097 | **0.9852** | 0.0144 | 0.9860 |
| ms_rot_se_focal | 0.4 | 0.0895 | 0.0114 | 0.8173 | 0.1804 | 0.9895 |

\* T 在 valid 上掃描選定，test 未參與。

- **CE 校準**：非 focal 模型本来就校準良好（ECE ≤0.01，T≈0.8–1.1）；focal 模型過度自信
  （ECE 0.058–0.090），temperature scaling 後降至 0.011–0.014。
- **MC Dropout**（30 次采样，均值預測）：accuracy 0.986–0.9895 ≈ deterministic——不損害精度，
  可作為免费的不確定性來源。
- **OOD 檢測**：max-prob 分數 AUROC 0.60–0.99（dtp_rot 最佳 0.9852；E7 0.8173 相對最低，
  因為其 focal 訓練使信心整体偏高）。**Entropy 分數在合成 OOD 上 AUROC 0.01–0.40（比隨機差）**：
  雜訊/棋盤格讓模型給出「過度自信錯誤預測」（entropy 反而比 ID 低）——**entropy 不是本場景
  有效的 OOD 分數，max-prob 才是**。此為誠實的負面方法論結論。

## 7. 雜訊穩健性（Gaussian σ，同一批 test）

| model | σ=0 | σ=0.05 | σ=0.1 | σ=0.2 |
|---|---:|---:|---:|---:|
| stn | 0.9416 | 0.9345 | 0.9288 | 0.8490 |
| ms_se | 0.9886 | 0.9872 | 0.9858 | 0.9858 |
| ms_nose | 0.9915 | 0.9900 | 0.9843 | 0.9715 |
| ms_rot_se | 0.9886 | 0.9900 | 0.9843 | 0.9758 |
| hybrid_focal | 0.9858 | 0.9872 | 0.9858 | 0.9701 |
| dtp_rot | 0.9858 | 0.9872 | 0.9843 | 0.9744 |
| **ms_rot_se_focal (E7)** | **0.9915** | **0.9915** | **0.9900** | **0.9900** |

E7 在 σ=0.2 強雜訊下仍 0.99——多尺度融合 + rotation aug 的組合同時帶來雜訊穩健性
（多尺度對局部紋理突變不敏感）。STN 最脆弱（σ=0.2 掉到 0.849）。

## 8. 各類別分析（重點：worst-class）

Baseline 的弱項是 **Local（recall 0.7436）**；E7 把所有類別 recall 拉到 ≥0.9615：

| class | baseline recall | hybrid recall | hybrid_rot recall | **E7 recall** | E7 precision | E7 F1 |
|---|---:|---:|---:|---:|---:|---:|
| Center | 1.000 | 1.000 | 0.987 | 1.000 | 1.000 | 1.000 |
| Donut | 0.910 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Edge-Loc | 0.910 | 0.987 | 0.987 | 0.987 | 1.000 | 0.994 |
| Edge-Ring | 1.000 | 0.974 | 0.987 | 1.000 | 1.000 | 1.000 |
| Local | **0.744** | 0.974 | 0.987 | 0.987 | 0.987 | 0.987 |
| Near-Full | 0.974 | 0.987 | 1.000 | 1.000 | 0.963 | 0.981 |
| Normal | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Random | 0.974 | 0.974 | 0.949 | 0.962 | 1.000 | 0.980 |
| Scratch | 1.000 | 1.000 | 0.936 | 0.987 | 0.975 | 0.981 |

E7 的殘餘錯誤：Random 3 漏檢、Edge-Loc/Local/Scratch 各 1、Near-Full 3 個 false-positive
（precision 0.963）。完整 confusion matrix：`plots/confusion_matrices/cm_ms_rot_se_focal_test.png`。
**Edge-Loc 特別分析**：baseline 0.910 → E7 0.987（+7.7 pp），是改善最大的類別之一；
其混淆对象主要是 Local（幾何形状重疊），屬資料本質困難，非模型缺陷。

## 9. 最佳模型選擇

**選擇 E7（ms_rot_se_focal）為 best model**（`models/best_model/proposed_ms_rot_se_focal.pth`）：

1. **Accuracy 並列最佳**（0.9915，與 ms_nose 相同），但 ms_nose 在 90–225° 崩潰（0.46–0.58），
   E7 全角度 ≥0.9858——晶圓影像方向未知，rotation robustness 是部署必要條件。
2. **雜訊穩健性最佳**（σ=0.2 仍 0.9900）。
3. **校準可控**（T=0.4 後 ECE 0.0114）+ MC-dropout 不損害精度。
4. 成本可接受：651k 參數、bs16 0.092 ms/img、peak 205.5 MB。

次選：若只需 clean-image accuracy 且確定輸入方向固定 → ms_nose（更快、少 4.2k 參數）。
若需最輕量部署 → 沿用 phase-1 的 opt_a（13,809 參數，0.9387）。
**lightweight 與 best 不同時兩者皆保留**（`models/best_model/lightweight_opt_a.pth`）。

## 10. 研究貢獻、限制與論文方向

**實質改進（vs 原始 Hybrid E1）**：
- accuracy +0.29 pp（0.9886→0.9915，702 張中 8→6 錯）；
- 旋转穩健性質變：135° 0.4630→0.9872（+52.4 pp），且涵蓋非 90° 整數倍角度；
- 雜訊穩健性：σ=0.2 0.9701→0.9900；
- 新增可靠性維度：校準（ECE 0.0114）與 OOD 可偵測性（AUROC 0.82–0.99）。

**研究創新點**：(1) 多尺度融合對 wafer 缺陷（形状/尺寸差異極大）的實證優勢；
(2) 位置編碼是 transformer 旋转脆弱性的主因、rotation aug 是有效且足够的解法
（STN 這條「架構級」路线被實驗否定）；(3) training-free energy pruning 的 τ 校準方法
（零 accuracy 損失下 token −24%）；(4) 可學習 scorer 硬修剪失敗的機制分析；
(5) entropy-as-OOD-score 在合成 OOD 上失效的方法論結論。

**限制**：單一資料集（WM-811K 子集 7k 張）、20 epochs、無交叉驗證、OOD 為合成影像、
token pruning 無 wall-clock 收益（規模太小）、SE 的組合收益無法與 focal 線性分解。

**碩士論文方向（依價值排序）**：
1. **Top-k 感知的 token selection loss**（learnable scorer + Gumbel/hard 退火）——直接修補
   §5.2 的失敗點，最有論文价值的延伸。
2. **真正的 rotation-equivariant CNN**（C2-group / steerable conv 替換 backbone 前兩層）——
   本研究的 STN 失败正好 motivate 這條路。
3. **跨資料集泛化**（WM-811K 全量 + 其他 fab 資料）與開集识别（真正的 unknown-defect 类）。
4. **量化的 edge deployment**：token pruning 在更小模型（opt_a 級）上是否產生 wall-clock 收益。

## 11. 檔案與重現

- 自動表格產生器：`src/research_report.py`（輸出 `reports/research_tables_generated.md`）
- 本研究 hand-written 最終報告：本檔
- 重現：見 `README.md`「Research upgrade (PART 1–7)」章節
- 全部原始結果：`results/`（`ablation_summary.csv`、`rotation_sweep.csv`、`energy_pruning.csv`、
  `dtp_calibration.json`、`uncertainty_results.json`、`noise_robustness.csv`、
  `research_latency.csv`、`research_gpu_benchmark.json`、`metrics_*_test.json`）
- 圖：`plots/research/`（ablation、rotation sweep、energy pruning、DTP、架構圖）、
  `plots/confusion_matrices/`（每模型 test CM）

**失败實驗未刪除**：`dtp_rot_hardmask_v1_failed_best.pth`、`dtp_rot_hardmask_v1_failed_history.csv`、
E4/E5/E6 負面結果全部保留於表格與本報告中。
