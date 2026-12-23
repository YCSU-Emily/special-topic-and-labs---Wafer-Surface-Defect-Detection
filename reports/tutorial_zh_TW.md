# 晶圆表面缺陷检测模型优化 — 完整教学指南（繁體中文）

> 本文件對應 `reports/final_report.md`（英文正式報告）。所有數字皆為
> 2026-12-23 在 RTX 5090 上實際執行之結果，无任何捏造。
> 環境：PyTorch 2.14.1+cu130、CUDA 13.0、conda env `mmipVLM`。

---

## 0. 專案結構與重現指令

```
project/
  data -> ../wafer/pic        # 原始資料集（符號連結，未修改）
  models/                    # 所有训练出的 checkpoints
  results/                    # metrics.csv, latency.csv, class_recall.csv,
                             # rotation_results.csv, token_pruning_results.csv,
                             # 每模型分類報告、混淆矩陣 JSON、訓練曲線 CSV、設定檔
  plots/                     # confusion_matrices/ training_curves/
                             # latency_comparison/ class_recall_comparison/
                             # token_retention_comparison/ rotation_comparison/
  reports/                   # final_report.md, experiment_summary.md, 本教學
  src/                       # 所有腳本
```

重現指令（依序執行）：

```bash
PY=/home/emily/miniconda3/envs/mmipVLM/bin/python
cd /home/emily/Wafer_Defect_Project/project/src

$PY train_baseline.py --epochs 20                 # 基線 CNN
$PY train_channel_reduction.py --epochs 20        # opt_a / opt_b / opt_c
$PY train_rotation.py --epochs 20                 # 旋轉增強模型
$PY train_hybrid.py --epochs 20 --with-rotation   # CNN-Transformer + TP checkpoints
$PY train_mixed.py --epochs 20                    # 混合實驗 A（通道削減+旋轉）

$PY evaluate_all.py                               # 全部模型在獨立 test/ 上評估
$PY token_pruning.py --model hybrid hybrid_rot    # Token pruning 評估
$PY rotation_evaluation.py                         # 0/90/180/270° 旋轉穩健性
$PY benchmark_gpu.py                               # GPU 延遲/FLOPs 基準測試
$PY compare_experiments.py                         # 彙整表格 + 目標達成檢查
$PY generate_report.py                             # 產生 final_report.md
```

---

## 1. 原始專案的問題與修正（Phase 1）

### 發現的問題
1. **`train.py` 用 `random_split` 隨機切分訓練集**，完全沒用到既有的
   `valid/` 資料夾 → 模型選擇（若有）會污染，且验证訊號不存在。
2. **`eval.py` 評估的是 `train/` 資料夾** → 訓練集上的準確率必然偏高，
   結果具誤導性。
3. 路徑寫死為 `/home/kevin/...`（原版作者的路徑）。
4. 無隨機種子 → 不可重現。
5. 只存最後一個 epoch 的模型，不是最佳模型。
6. 類別對映依赖資料夾順序，未驗證。

### 修正方式（全部写在 `src/common.py`）
- `build_datasets()`：train 用 `data/train/`、驗證用 `data/valid/`、
  測試只用 `data/test/`，且 `assert ds.classes == EXPECTED_CLASSES`
  保證九個模型用完全相同的 class-to-index 對映
  （Center=0, Donut=1, Edge-Loc=2, Edge-Ring=3, Local=4, Near-Full=5,
  Normal=6, Random=7, Scratch=8，即資料夾字母順序）。
- `set_seed(42)`：random / numpy / torch / cuda 全固定，
  `cudnn.deterministic=True`。
- `--data-root` 參數化所有路徑。
- trainer 每 epochs 記錄 validation accuracy，**只存最佳 checkpoint**。
- 原始 checkpoint 原封不動保留為 `models/wafer_cnn_original_reference.pth`。

### 為什麼重要
原本 flawed checkpoint 在 test 上只有 **89.74%**，修正後的基線是
**94.59%**——證明「用對的驗證流程」本身就值近 5 個百分點。
答辯時這點可以強調：我們不是換架構賺到的，是修好評估協議。

---

## 2. 基線 CNN（Phase 2）

### 架構（完全保留原樣，未偷換）
```
Input 3×224×224
→ Conv2d(3→16, 3×3, pad=1) + ReLU + MaxPool2d(2)   # 112×112
→ Conv2d(16→32, 3×3, pad=1) + ReLU + MaxPool2d(2)  # 56×56
→ Conv2d(32→64, 3×3, pad=1) + ReLU                  # 56×56（原碼無第三個 pool）
→ AdaptiveAvgPool2d(1×1)
→ Linear(64→9)
```
參數量 24,169；檔案大小 0.097 MB。

### 訓練協議（所有模型一致）
Adam lr=1e-3、CrossEntropyLoss、batch=16、20 epochs（原碼是 10，
基線在 epoch 20 時 val 還在上升，所以统一加到 20；**所有模型都用 20**，
這是文件化的偏離，不是偷偷改baseline）、seed=42、224×224、
Resize+ToTensor（無正規化，與原碼相同）。

### 結果（test，702 張，从未参与训练/選模）
| 指標 | 數值 |
|---|---|
| Accuracy | **0.9459** |
| Macro F1 | 0.9449 |
| Weighted F1 | 0.9449 |
| Validation acc | 0.9473 |

主要錯誤（混淆矩陣）：Local→Donut 14 次、Donut→Local 7 次、
Edge-Loc→Edge-Ring 5 次。**Local 是基线最弱的類**（recall 0.744）——
Local 缺陷特徵不明顯、與周围正常區域對比低，這在晶圆检测文獻中是公認難題。

---

## 3.  experiment A：通道削減（Phase 3）

三個变体，架構/協議/資料/種子與基線完全相同，只改通道數：

| 模型 | 通道 | 參數 | 參數削減 | Test acc | Δacc | Macro F1 | FLOPs |
|---|---|---|---|---|---|---|---|
| baseline | 16/32/64 | 24,169 | — | 0.9459 | — | 0.9449 | 274.6M |
| opt_a | 12/24/48 | 13,809 | **−42.9%** | 0.9387 | −0.72pp | 0.9379 | 162.6M |
| opt_b | 8/16/32 | 6,329 | **−73.8%** | 0.9145 | −3.14pp | 0.9135 | 79.5M |
| opt_c | 8/24/48 | 12,833 | −46.9% | 0.9245 | −2.14pp | 0.9238 | 130.1M |

**解讀**：opt_a 是最佳性價比——參數少 42.9%、FLOPs 少 40.8%，
準確率只掉 0.72pp（目標是 ≤2pp，達成）。opt_b 削太兇，掉 3.14pp
超標。注意 opt_c（8/24/48）比 opt_b（8/16/32）好：瓶頸在中間層寬度，
第一層砍到 8 還行、16→24 的回報比較大。

**延遲的诚实結論**：bs=1 時這些模型 <0.11 ms/張，瓶頸是 **kernel launch
overhead** 而非計算量，所以通道削減在 bs=1 只換到 0.6–8.8% 的墙鐘時間；
bs=16 時計算開始主導，opt_b 達 **−43.4%** 延遲（0.0205→0.0116 ms/img，
85,863 FPS）。FLOPs 與參數是「紙面上」的真削減，墙鐘延遲要看 batch。

---

## 4. 旋轉增強（Phase 4 / Experiment B）

### 方法
`transforms.RandomRotation(degrees=180)` → 每张訓練圖 uniformly 抽
[−180°, +180°] 旋轉。**只套用在 train**；valid/test 的 transform 走
同一個 `make_loader()`，但只有 root 是 train 时才允许 augmentation，
結構上杜絕洩漏。晶圆缺陷圖形大致是旋轉對稱的（Center/Donut/Random
轉了還是同一類），所以大幅旋轉是合理的增强。

### 結果
| | Baseline | Rotation model |
|---|---|---|
| Test acc | 0.9459 | **0.9487** |
| Macro F1 | 0.9449 | 0.9479 |

旋转模型在原始 test 上還小漲 0.28pp（正則化效果）。

### 旋转穩健性（同一批 test 圖用 `torch.rot90` 轉 0/90/180/270°，
两个模型吃完全相同的張量）
| 模型 | 0° | 90° | 180° | 270° |
|---|---|---|---|---|
| baseline | 0.9459 | 0.9473 | 0.9416 | 0.9444 |
| rotation | 0.9487 | **0.9530** | **0.9516** | **0.9573** |
| hybrid | 0.9886 | **0.2450** | **0.2336** | 0.9658 |
| hybrid_rot | 0.9815 | **0.9858** | **0.9872** | **0.9886** |

**重要發現（答辯好材料）**：CNN 本身對旋轉几乎免疫（卷積+maxpool 的
局部平移不變性），所以 baseline 四个角度都 ~94.5%。但 **CNN-Transformer
hybrid 在 90°/180° 崩到 24%**——因為 learnable positional embedding
綁定了「哪個空間位置對應哪個 token」，轉 90° 後位置語意全變。
加上旋轉增強訓練的 `hybrid_rot` 四個角度全部 ≥98%。**這证明位置編碼
是 Transformer 的旋轉脆弱來源，augmentation 可以修復它。**

---

## 5. CNN-Transformer Hybrid（Phase 4 / PART 4）

### 架構（`src/hybrid_model.py`）
```
224×224 → Conv(3→32)+ReLU+Pool → Conv(32→64)+Pool → Conv(64→96)+Pool
        → Conv(96→128)+ReLU → AdaptiveAvgPool(14×14)
        → 摊平成 196 個 token（每個 128 維）
        → Linear(128→128) 投影 + learnable positional embedding
        → 前面接一個 learnable CLS token（共 197 tokens）
        → 3 層 Transformer Encoder（4 heads, FF=256, pre-norm, GELU）
        → 用 CLS 輸出過 Linear(128→9) 分類
```
參數 626,217（比 CNN 大 26 倍——這是「額外加購的架構」，不是压缩手段，
報告裡 honest 標明）。

### 結果
**Test acc 0.9886 / Macro F1 0.9886**（valid 0.9900）——比基線高
4.3pp，只錯 8/702 張。全域 self-attention 讓模型能一次看到整張 wafer
map 的空間關係（例如「外環+中心」的組合型態），這是卷積的局部感受野
做不到的。

---

## 6. Token Pruning（Phase 5 / PART 5）

### 关键要求：「不是 masking，是真的縮短序列」
實作（`HybridCNNTransformer._prune`）：
1. Encoder **第 1 層跑完後**，對 196 個空間 token 算 **L2 feature
   magnitude** 分數（`tokens.norm(dim=-1)`）。
2. `torch.topk` 選出 retention 比例的 token（确定性、可重現）。
3. **CLS token 永遠保留**（分類要靠它）。
4. 保留下來的 token 依原本空間順序排列（positional 資訊保留）。
5. **剩餘 encoder 層只對縮短後的序列計算** —— attention 矩陣從
   197×197 變 k×k，是真實的計算量削減，不是遮罩。
6. `model.last_retained_tokens` 記錄实际保留數，報告的是量測值。

### 結果（hybrid，inference-time pruning，EViT/TDN 標準做法）
| Retention | 實際保留 tokens | Test acc | Macro F1 | FLOPs | bs1 ms/img |
|---|---|---|---|---|---|
| 100% | 197 | 0.9886 | 0.9886 | 1290.3M | 0.544 |
| 75% | 148 | **0.9900** | 0.9900 | 1247.3M | 0.665 |
| 50% | 99 | 0.9886 | 0.9886 | 1209.2M | 0.667 |
| 25% | 50 | 0.9872 | 0.9872 | 1176.1M | 0.674 |

**解讀（兩個 honest 結論）**：
- **辨識力几乎不掉**：砍到 25% token（50/197）accuracy 只掉 0.14pp。
  說明 wafer 缺陷的分類證據集中在少數高magnitude token 上。
- **但墙鐘延遲没變快反而微升**（bs1 0.544→0.674ms）：在 5090 上，
  這個規模的 attention 計算太小，topk+gather 的 overhead 超過省下的
  attention FLOPs。FLOPs 确实降了 9%（1290M→1176M），但墙鐘時間在
  這個尺度由 kernel launch 與 memory bound 主導。**Token pruning 的
  加速要到更大模型/更長序列才显現**——這是文獻共識，我們如实報告。
- 附帶踩到一個坑：`FlopCounterMode` 在 `inference_mode` 下看不到 fused
  TransformerEncoderLayer fast path（回報 0 FLOPs），必須用一般 forward
  量 FLOPs、用 inference_mode 量延遲。已写在 `benchmark_gpu.py` 註解裡。

---

## 7. 混合最佳化（Phase 7 / PART 7）

| 實驗 | 模型 | 結果 |
|---|---|---|
| A：通道削減+旋轉 | `mixed_cr_rot`（8/16/32 + rot） | acc 0.9131（≈opt_b，旋轉没補回削損） |
| B：hybrid + TP | `hybrid` + retention 變体 | 見上表，25% retention 仍 0.9872 |
| C：hybrid + TP + 旋轉 | `hybrid_rot` + `hybrid_rot_tp50` | acc 0.9815；TP50 仍 0.9815，且四角度 ≥98% |
| D：最佳實務組合 | **`hybrid_rot` + TP50**（= `combined_model.pth`） | 0.9815 acc、rotation-safe、FLOPs −6.3%、2.4MB |

**D 的推論**：若目標是「又準又穩又省」，选 hybrid_rot+TP50——准确率
98.15%（比基線高 3.6pp）、對旋轉完全免疫、FLOPs 比完整 hybrid 少。
若目標是「極致輕量部署」，選 **opt_a**（13.8k 參數、−42.9% 參數、
−0.72pp acc）或 mixed_cr_rot。沒有一个模型同時滿足所有目標，這本身就是
報告的重點結論之一。

---

## 8. GPU 基準測試方法（Phase 5 / PART 8）

为什么这样量：
- **Model-only timing**：測試圖先全部前處理好丢上 GPU（一次），计时區
  只包 forward → 排除資料載入/前處理噪音。端到端（磁碟+前處理+推論）
  另外量，分開報告（基線 ~2.8 ms/img，瓶頸完全在 I/O 與 CPU 前處理）。
- **Warm-up** 20+ batches 避開 cuDNN autotune/快取冷启动。
- **`torch.cuda.synchronize()`** 在每個计时區前後——GPU 是非同步的，
  不同步量到的是 launch 時間不是計算時間。
- **`torch.inference_mode()`** 关 autograd/version counter，比 no_grad
  更fast（部署就該這樣跑）。
- **5 次重複**取平均+std；同一片 5090、同一批 702 張、同 224×224、
  同 pre-processing，所有模型完全一致。
- **FLOPs** 用 `torch.utils.flop_counter.FlopCounterMode` 在真實
  batch-1 forward 上量（注意上面第 6 节的 inference_mode 陷阱）。

完整表格在 `results/latency.csv` 與報告 §9。

---

## 9. 类别平衡分析（PART 9 / Experiment E）

实际盤點：train 5,607（每類 623）、valid 702（每類 78）、
test 702（每類 78）——**九類完全平衡**。
所以 **不套用** class-weighted loss / WeightedRandomSampler：
資料平衡時加權只會引入不必要的偏差（題目也明禁止盲目平衡）。
但報告裡仍強調要看 **Macro F1 與 per-class recall**：晶圆检测中任何
一类漏检（尤其 Scratch/Local 這種会擴散的缺陷）都會造成良损失敗，
overall accuracy 会被多数类掩護。基线的 Local recall 只有 0.744 就是例子。

每類的 support / correct / missed / false positives 全在
`results/per_class_detail.csv`；混淆矩陣在 `plots/confusion_matrices/`。

---

## 10. 目標達成對照（PART 10，诚实報告）

| 目標 | 門檻 | 實測 | 結論 |
|---|---|---|---|
| 參數削減 | ≥20% | opt_b −73.8%（opt_a −42.9%） | ✅ 達成 |
| 延遲削減 | ≥20% | bs=1：最佳 −8.8%（kernel-launch bound）；bs=16：opt_b −43.4% | ⚠️ bs1 未達成、bs16 達成 |
| Accuracy 退化 | ≤2pp | 推薦模型 opt_a：−0.72pp | ✅ 達成 |
| Macro F1 退化 | ≤2pp | opt_a：−0.70pp | ✅ 達成 |
| 最差類別 recall 退化 | ≤3pp | opt_a 的 Edge-Loc：−14.1pp | ❌ 未達成（诚实報告） |

**為什麼 Edge-Loc 掉最多**：Edge-Loc 的訊號是「局部短條紋」，通道削到
12/24 後高頻细节特徵首先受損。hybrid（0.9872 Edge-Loc recall）没有這個
問題——再次說明「輕量化」與「某些缺陷類的辨識力」存在真實 trade-off。
Rotation 模型是所有指标都不退化甚至上升的例外（它沒削任何東两）。

---

## 11. 未完成/未來工作（不谎稱完成）

1. **Pruning-aware training**：本專案 TP 是 inference-time（訓練時
   retention=100%）。訓練時就加入 pruning（或 distillation）可進一步
   補回低 retention 的損失——列為未來工作。
2. **多种子重跑**：每個配置只有 seed=42 一次訓練，沒有 error bar。
3. **INT8/量化、TensorRT**：未要求，未執行。
4. bs=1 延遲的 <0.1ms 區間需要 CUDA graphs / 模型融合才能有意義優化，
   超出本專案範圍。

---

## 12. 答辯時被問到这些問題怎么答

**Q：为什么不用 random_split 切验证集？**
A：資料自带动 train/valid/test 三层且每類等量，随机切會造成相鄰圖洩漏
（同一 wafer 的圖可能同時出现在 train 和 val），用官方 split 才干净。

**Q：20 epochs 不是你们改的吗？基线公平吗？**
A：是，原碼 10 epochs，但基線 val accuracy 在 epoch 20 仍在上升
（0.9245→0.9473），10 epochs 会低估所有模型。我们對所有模型統一用
20 epochs，並把這個偏離写在 config 與報告裡。

**Q：Token pruning 为什么都没加速？**
A：模型太小（197 tokens、d=128），attention 計算在 5090 上只占幾十
微秒，topk/gather 的 overhead 大於省下的計算。FLOPs 確实降了 9%。
加速要在大模型長序列才显現（EViT 等在 ViT-base/L 上報告）。

**Q：Hybrid 参數比基線大 26 倍，算 optimization 吗？**
A：不算 compression，是 accuracy/robustness 研究；報告 §15 明确標註。
它與 TP 結合後 FLOPs 可調（−6~−9%），且是唯一對旋轉免疫还能保持
98%+ 的模型（hybrid_rot）。

**Q：为什摩 Local 類最難？**
A：Local 缺陷是「不明顯的局部异常」，与正常区域的对比低、形状不規則；
文獻（WM-811K 系列研究）同樣回報 Local/Edge-Loc 互混最高。我們的
混淆矩陣重現了這個現象（Local↔Donut 14+7 次）。

**Q：資料平衡为什么不做加權？**
A：每類 623/78/78 完全等量，加權没有正當性；用 Macro F1 + per-class
recall 监控即可，避免不必要的方法堆疊。
