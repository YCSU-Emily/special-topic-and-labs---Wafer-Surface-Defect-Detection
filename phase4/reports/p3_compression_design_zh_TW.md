# Phase 4 P3 — Model Compression & Quantization：設計與可行性分析

状态：**規劃文件（凍結候選，待審批）**。本文件只包含盤點、可行性分析與實驗設計；
**尚未執行任何量化、剪枝、訓練或新的 test evaluation**。所有數值來自實際 repository
盤點與既有 artifacts（唯讀），無猜測。

Git 基線（本文件撰寫時）：
- HEAD：`f89c4d9`（Phase 4 P2 Phase-3 results + post-audit + report）
- Working tree：tracked files 乾淨；僅 9 個 untracked `phase4/results/p2_feats_*.npz`
  feature cache（可再生，依慣例不入庫）。
- 完成本階段後預期新增：`phase4/reports/p3_compression_design_zh_TW.md`（本檔）＋
  後續執行階段的 `phase4/p3/**`。

---

## 1. Repository 現況盤點

### 1.1 目錄結構（實際盤點）

| 目錄 | 內容 | 狀態 |
|---|---|---|
| `src/` | Phase 1 原始程式碼（`common.py`、`research_models.py`、`research_eval.py` 等） | 唯讀基準 |
| `models/` | 29 個 legacy checkpoints（43 MB，含 symlink 與 0-byte 佔位） | 唯讀；非現行管線 |
| `data/` | ImageFolder：`train/`(277 MB)、`valid/`(35 MB)、`test/`(35 MB)，9 類 | 唯讀 |
| `phase1/` | 僅 README（Phase 1 artifacts 在 repo root，路徑依赖故不移動） | 唯讀 |
| `phase2/` | Phase 2 研究深化（`src/`、`models/` 16 個 ckpt、`results/`、`reports/`） | 唯讀 |
| `phase3/` | Phase 3（`src/`、`models/` 27 個 ckpt、`results/`、`reports/`） | 唯讀 |
| `phase4/` | P1 inference validation、P2 OOD reliability（Phase 1–3 全部完成） | 可寫（新檔限 `phase4/p3/` 與 `phase4/reports/`） |

### 1.2 模型架構（實際讀自 `src/research_models.py`）

**HybridMS（`model_type: hybrid_ms`）**——所有現行模型的共同架構：

- CNN backbone：`3→32→64→96→128`（3×3 conv + ReLU + MaxPool，b4 無 pool）→ 28×28
- FPN-style lateral：`lat2`(64→128, 1×1)、`lat3`(96→128, 1×1)；三尺度 fused map
  `pool(f4)+pool(lat3(f3))+pool(lat2(f2))` → (B,128,14,14)，可选 SE channel attention
- Tokenisation：196 tokens + cls token = 197；`proj` Linear(128→128) + learnable
  `pos_embed`(197×128)
- Transformer encoder：3 層、d_model=128、nhead=4、dim_feedforward=256、dropout=0.1、
  norm_first、GELU
- `norm`(LayerNorm) → `head` Linear(128→num_classes)
- **輸入尺寸：224×224×3**（`common.get_transforms`：Resize(224,224)+ToTensor，
  **無 normalization**）；`AdaptiveAvgPool2d(14)` 使任意輸入尺寸都固定 196 tokens
  （P1 input-sizes 實驗已 hook 驗證；非 224 為未訓練操作點）

**參數分佈（實測 `ms_nose_rot_caug_best.pth` state_dict，總計 646,953）：**

| 模組 | 參數量 | 佔比 |
|---|---|---|
| transformer_encoder（3 層） | 397,440 | 61.4% |
| cnn_backbone（b1–b4, lat2/3） | 206,240 | 31.9% |
| positional（pos_embed+cls_token） | 25,344 | 3.9% |
| token_proj | 16,512 | 2.6% |
| head | 1,161 | 0.2% |
| final_norm | 256 | 0.0% |

→ **Linear 可量化比例 ≈ 64.2%**（encoder+proj+head；`ms_nose` 無 SE）；
`use_se=True` 的模型（loco_v3 folds、e7_caug）另有 SE Linear 4,240 參數。
Conv 佔 31.9% —— 這決定了「只量化 Linear」與「conv+Linear 全量化」的差異。

### 1.3 既有 evaluation / benchmark 程式（可沿用）

| 程式 | 用途 | P3 沿用方式 |
|---|---|---|
| `phase4/src/p1_bench.py` | GPU latency/throughput/memory 矩陣（eager+4 compile modes × bs{1,8,16,32}，3 sessions，CUDA-event timing） | 直接復用協議，換 compressed model 路徑 |
| `phase4/src/p2_phase1.py` | `extract_multirep`（MultiRepHook：cls/penult/gap/concat 四表徵）、`fit_maha`、METRICS | OOD 表徵抽取與分數管線直接復用 |
| `phase4/src/p2_select.py` | loco_v3 fold ckpt 載入 + 快取管線 | fold 模型載入模式復用 |
| `src/research_eval.py` | `load_model`、`logits_of`、`sec_test_metrics`、`sec_peak_memory`、`ece`、`_auroc` | 分類/OOD 指標復用 |
| `src/common.py` | `build_model_from_ckpt`、`get_transforms`、`get_device` | 模型重建/前處理復用 |
| `phase3/src/openset_loco_v3.py` | LOCO v3 OOD 協議（分數定義、orientation、self-check） | OOD 基準定義引用 |

### 1.4 環境（實測）

| 項目 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 5090（32,607 MiB），driver 580.196.07 |
| PyTorch | 2.14.1+cu130（CUDA 13.0） |
| Python | 3.11.17（conda env `mmipVLM`） |
| seed | 42（所有既有模型） |
| 量化支援（import 級驗證） | `torch.ao.quantization.quantize_dynamic` 可用；新式 per-channel API 不存在於此版本 |
| 既有負面結果（Phase 3，影響 P3 預期） | fp16 alone 僅 1.01–1.02×；DTP token pruning 對 bs1 結構性無效（launch-bound）；early-exit 2.8–3.1× 但 −10pp；torch.compile(reduce-overhead) ≈ 1.99× bs1 |

### 1.5 資料切分（實際盤點）

| Split | 樣本數 | 用途（現行慣例） |
|---|---|---|
| train | 5,607（9 類 × 623） | 訓練；**P3 唯一允許的 calibration 來源** |
| valid | 702（9 類 × 78） | 模型/超參selection（rule-6）；P3 量化設定選擇 |
| test | 702（9 類 × 78） | 僅凍結後單次最終評估 |

---

## 2. 現有模型與 checkpoint 清單（實際盤點）

### 2.1 現行管線模型（P3 壓縮候選）

| Checkpoint | 架构变体 | Classes | 參數量 | 檔案大小 | SHA256（前16） | 角色 |
|---|---|---|---|---|---|---|
| `phase3/models/ms_nose_rot_caug_best.pth` | hybrid_ms, **use_se=False** | 9 | 646,953 | 2,610,079 B | `80560da85838042e` | **Phase 3 rule-6 選定之分類/部署模型**（P1 benchmark 所用） |
| `phase3/models/e7_caug_best.pth` | hybrid_ms, use_se=True | 9 | 651,193 | 2,627,833 B | `1b1a3b511069f08b` | high-accuracy 备选（clean 5-seed 0.9898） |
| `phase3/models/loco_v3_{Center,Donut,Edge-Loc,Edge-Ring,Local,Near-Full,Normal,Random,Scratch}_best.pth`（9 個） | hybrid_ms, use_se=True | **8/fold**（held-out 缺席） | 651,064/fold | 2,623,813–2,624,141 B | 見 §2.3 | **OOD 管線模型**（P2 Phase 1–3 全部以其特征為基準） |

loco_v3 各 fold SHA256（前 16 字元，執行前基線；P3.0 階段 will 完整重記）：

| Fold | SHA256[0:16] | Fold | SHA256[0:16] |
|---|---|---|---|
| Center | `b125efd45a98e4b5` | Near-Full | `0d60cf49acac08ab` |
| Donut | `1f077c0d565eae95` | Normal | `a6eebfb225f35077` |
| Edge-Loc | `9d63ee5c6d407cd5` | Random | `238634e7fe75e38a` |
| Edge-Ring | `32822cc3aac81b58` | Scratch | `0e73ad91a4e040b7` |
| Local | `06b5b8bfdb4daf11` | | |

Checkpoint 內部結構（實測）：`{state_dict(60 entries), model_type, model_kwargs,
num_classes, keep_classes, held_out, val_accuracy, T_star, seed}` —— 可精確重建，
压缩變體將以**獨立新檔**保存（§9）。

### 2.2 其他既有模型（不進 P3 矩陣，盤點記錄）

| 位置 | 內容 | 備註 |
|---|---|---|
| `models/`（root） | 29 個 legacy .pth（43 MB，含 symlink/0-byte 佔位）：baseline_best(24,169 params, ~100 KB)、hybrid 系列、ms_rot_se_focal_best(E7, test 0.9915)、stn_best(3.58 MB, 最大)、dtp/token_pruning 系列、channel_reduction opt_a/b/c、early 變體等 | Phase 1/2 研究迭代產物；唯讀 |
| `phase2/models/` | 16 個：c2/c4_hybrid、hybrid_s43–46、ms_rot_se_focal_s43–46、dtp_v3/v31/gumbel | Phase 2 实验；唯讀 |
| `phase3/models/` | 另含 e7_caug_s43–46、ms_nose_rot_caug_s43–46、ms_nose_rot_caug_styleaug(_s43–46)、ms_rot_se_caug、early_exit_linear(6.8 KB)/early_exit_mlp(73 KB) | 多种子/消融/early-exit；唯讀 |
| `data/wafer_cnn.pth` | 原始 reference checkpoint | 唯讀 |

**0-byte 檔案澄清**：`models/baseline/baseline_best.pth` 等「0 bytes」實為
**symlink**（→ `../baseline_best.pth` 等），非损坏檔案；真實於 root `models/`。

### 2.3 OOD feature extraction 現況（P2 管線）

- 特徵來源：loco_v3 9 個 fold ckpt，`MultiRepHook` 單次 forward 抽取
  **cls**（head 前，128-d）、**penult**（norm 前，128-d）、**gap**（SE 輸出 spatial mean，
  128-d）、**concat**（[cls;gap]，256-d）四表徵。
- 快取：`phase4/results/p2_feats_{9 folds}.npz`（train/valid/test × 4 reps + logits +
  labels）——**FP32 基準特徵，P3 唯讀引用**。
- 分數：class-conditional Gaussian + shared covariance（`fit_maha`，train known
  features 擬合）；基准：**maha on cls，mean AUROC 0.8798**（Phase 3 LOCO v3）。
- P2 Phase 1–3 已在此管線上建立 selection protocol 研究（D_MGN/C_WCR 為
  **selection protocol 研究結果，非部署配置**——P3 不得將其當作已驗證 OOD
  deployment method）。

---

## 3. 原始模型 Baseline（實際數字，全部来自既有 artifacts）

### 3.1 分類（ms_nose_rot_caug，9 類）

| 指標 | 值 | 來源 |
|---|---|---|
| Test Accuracy | **0.9858** | `p1_input_sizes.json` / Phase 3 |
| Test Macro F1 | **0.9857** | `p1_input_sizes.json` |
| Val Accuracy（ckpt meta） | 0.9886 | checkpoint |
| Contrast x0.7（5-seed） | 0.9875 | `phase3_final_summary.json` |
| Rotation 135° preserved | 0.9883 | 同上 |
| Worst-class recall | 0.962（E7 參考值） | README（Phase 1） |

备选 e7_caug：clean 5-seed 0.9898、x0.7 5-seed 0.9884（high-accuracy 推薦）。
E7（ms_rot_se_focal）：test 0.9915 / macro F1 0.9915（Phase 1；**不重新選型**——
Phase 3 已以 rule-6 multi-seed valid 選定 ms_nose_rot_caug 為標準，P3 沿用，
不得因 test 數字回头换型）。

### 3.2 OOD（loco_v3 9 folds，held-out = unknown）

| Score | Mean AUROC | AUPR | FPR95 | TPR@FPR5 |
|---|---|---|---|---|
| **maha（cls，基准）** | **0.8798** | 0.6125 | 0.3561 | 0.5954 |
| knn | 0.8185 | 0.5455 | 0.4790 | 0.5299 |
| energy | 0.5971 | 0.2942 | 0.6893 | 0.2564 |
| entropy | 0.5761 | 0.3190 | 0.7265 | 0.2849 |
| maxprob | 0.5623 | 0.3067 | 0.7195 | 0.2792 |
| feat_norm | 0.4959 | 0.1284 | 0.6546 | 0.0071 |
| logit_norm | 0.4508 | 0.1318 | 0.7375 | 0.0057 |

mean_known_class_accuracy = 0.9858。ECE：T1 0.0841 → T* 0.0107（calibration 與
detection 正交）。

### 3.3 Inference latency（P1 benchmark，RTX 5090，ms_nose_rot_caug）

| Mode | bs1 med (ms) | bs8 | bs16 | bs32 | Peak MiB (bs1→32) |
|---|---|---|---|---|---|
| eager | 0.6880 | 0.7638 | 1.4331 | 3.0120 | 453.8→851.3 |
| compile default | 0.5361 | 0.6606 | 1.1169 | 2.3062 | 449.2→754.4 |
| **compile reduce-overhead** | **0.2565** | 0.5910 | 1.0658 | 2.2430 | **409.5→427.3** |
| max-autotune-no-cudagraphs | 0.5057 | 0.7483 | 1.2108 | 2.4627 | 449.2→754.4 |
| max-autotune | 0.2536 | 0.6910 | 1.1480 | 2.3835 | 409.5→427.3 |

Throughput：eager bs1 1,452 img/s；reduce-overhead bs1 3,763 img/s；bs8 9,964–12,844 img/s。
Session CV ≤ 4.07%（3 sessions）。Phase 3 inference_opt 交叉驗證：fp16_eager
**1.012×（無效果）**、fp16_compile 1.448×、compile_overhead 1.987×、early_exit
0.233 ms 但 acc 0.886（−10pp）。

**結構性結論（制約 P3 方法選擇）**：模型在 bs1 是 **launch-bound**（encoder 佔
wall-clock 43–59%；DTP 剪枝因此無效；fp16 alone 無效）。→ **任何壓縮方法在
bs1 GPU latency 上的收益都必須以實測為準，不得假設**；壓縮的主要價值候選是
model size、memory、CPU 推論與部署弹性。

---

## 4. 可行壓縮方法比較（A–E）

| 方法 | 預期大小 | 參數/運算變化 | 推論速度（預期，需實測） | GPU/CPU 支援 | 實作難度 | 精度風險 | OOD 表徵影響 |
|---|---|---|---|---|---|---|---|
| **A. Dynamic Quant（INT8 Linear）** | ~1.3–1.6 MB（Linear 64% → INT8，conv 留 FP32） | 參數bytes ↓~40%；FLOPs 不變 | **CPU 有感**（Linear 為 encoder 主體）；GPU 無加速（dequant 開銷） | CPU ✓（oneDNN/fbgemm，`quantize_dynamic` 已驗證 import）；GPU ✗（不加速） | **低**（數行 API） | 低–中（Linear INT8 通常 <0.5pp） | cls/penult 特徵會位移 → 必須重測 OOD |
| **B. Static PTQ（INT8 conv+Linear，calibration）** | ~0.7–0.9 MB（全層 INT8） | bytes ↓~4×；conv FLOPs 理論 ↓ | CPU 有感（quantized conv+Linear）；**GPU 不確定**（Blackwell sm_120 + torch 2.14 的 INT8 kernel 支援須 probe） | CPU ✓（Fx graph mode）；GPU **须 probe**（E2c） | 中（calibration 管線 + observe/fuse/convert） | 中（conv INT8 對 activation outliers 敏感；此模型無 normalization 輸入，分佈未知） | 同 A，且 conv 量化對 backbone 特徵影響更直接 |
| **C. QAT** | 同 B（INT8 weights+activations 訓練感知） | 同 B；還原精度最佳 | 同 B | 同 B | **高**（需重新訓練；9 folds = 9×20 epochs） | 低（訓練補償） | 同 B，但可約束表徵漂移（附加 distillation loss 選項） |
| **D. Structured Pruning（channel/filter）** | 與剪枝率線性（50% channels ≈ 大小/FLOPs ~↓50–60%） | 參數與 FLOPs ↓；**bs1 latency 收益低**（launch-bound 實證） | GPU bs1 預期小幅（launch 開銷不變）；大 batch 或可有感 | 兩者皆可（純架構修改） | 中–高（無 retrain 之 magnitude pruning 精度風險大；有效需 fine-tune = 重新訓練成本） | **高**（無 fine-tune 時非線性掉點；Phase 3 DTP/early-exit -negative 為前例） | 特徵維度改變 → Mahalanobis bank 须以新維度重擬合；concat/cls 維度不一致會破坏 P2 快取可比性 |
| **E. Knowledge Distillation（小 student）** | 取決於 student（可額外在 0.2–1 MB） | 全新較小模型 | 取決於 student | 兩者 | **高**（從頭訓練 + 全套 OOD 重驗證） | 中（student 上限受限 teacher；此處 teacher 僅 0.9858） | student 表徵完全不同 → OOD 基准失去可比性，须重建 |

### 4.1 方法取捨（依實際架構、硬體與研究目標）

**建議採用：A + B（E2 主軸），E1（FP16/BF16）作為零風險.size 縮減對照，
D/E 不進主矩陣（理由如下），C 僅作 fallback。**

1. **模型只有 2.6 MB / 65 萬參數** —— 壓縮的意義在「部署弹性」而非急迫的
   體積問題；D（剪枝）與 E（蒸餾）的收益（更小/更快）在此規模下邊際，
   但它們的**成本與風險最高**（fine-tune/從頭訓練、OOD 表徵不可比、
   Phase 3 已有 two 個結構性 negative：DTP 對 bs1 無效、early-exit −10pp）。
2. **bs1 launch-bound 實證** 預示：GPU latency 上 INT8/fp16 alone 都不應期待
   大幅加速（fp16 已實測 1.01×）。因此 P3 的誠實價值主張 = **size ↓、
   memory ↓、CPU 推論可行、OOD 保持性驗證**，latency 如實回報。
3. **A（dynamic）是最低成本、最低風險的第一個實測點**；B（static PTQ）提供
   4× 大小縮減與 conv 量化（CPU 完整支援）；**B 的 GPU 路徑在 Blackwell 上
   必须先 probe**（E2c），不可假設可用。
4. **OOD 保持性是本案核心約束**：A/B 只改數值精度、不改架構與特徵維度 →
   P2 管線（cls/penult/gap/concat 128/256-d）完全沿用，可與 FP32 基準公平比較。
   D/E 改維度或改模型 → 破壞可比性，這是排除它們進入主矩陣的**方法學理由**
   （不只是成本）。
5. **C（QAT）**：僅當 B 在 valid 上未達 §13 驗收條件時才啟動，且先做
   单一模型（ms_nose_rot_caug），不做 9 folds（成本 9× 而邊際效益未知）。

---

## 5. 建議實驗矩陣

| Exp | Method | 對象 checkpoint | 目的 | 重新訓練? | Calibration 來源 | Valid 使用 | 影響原始模型? |
|---|---|---|---|---|---|---|---|
| **E0** | Original FP32（基準重測） | ms_nose_rot_caug + loco_v3×9 | 同 session 基準：latency/memory 重測 + OOD FP32 快取一致性確認 | 否 | — | — | 否（唯讀） |
| **E1** | FP16 / BF16（weight cast，GPU） | ms_nose_rot_caug（分類+latency）；loco_v3×9（OOD） | 大小 2×↓、memory↓；驗證 Phase 3「fp16 alone 無加速」於 compression 脈絡下再確認；精度/OOD 零風險對照 | 否 | — | 精度於 valid 確認 | 否（新檔） |
| **E2a** | INT8 Dynamic Quant（Linear only，CPU） | 同 E1 | CPU 推論可行 + 大小 ↓~40%；最低風險 PTQ | 否 | 無需 calibration（dynamic） | 設定選擇於 valid | 否 |
| **E2b** | INT8 Static PTQ（conv+Linear，CPU） | 同 E1 | 大小 ~4×↓；CPU 完整量化管線 | 否 | **train split**，class-balanced 1,026 張（9×114，seed 42，manifest 持久化） | 量化設定/後端選擇於 valid | 否 |
| **E2c** | Static PTQ GPU probe | ms_nose_rot_caug 单一 | **可行性 probe**：Blackwell+torch 2.14 的 INT8 GPU 路徑是否可用/加速；不可用則 E2 僅 CPU 軌 | 否 | 同 E2b | — | 否 |
| **E3**（optional，条件性） | Magnitude structured pruning（channel 50%/75%，無 fine-tune） | ms_nose_rot_caug | 描繪 size-vs-accuracy 曲線（no-retrain 探測）；**不進主比較**，僅当 E2 未達验收且使用者批准 fine-tune 時才升级 | 否（探測階段） | — | 曲线解讀於 valid | 否 |
| **E4**（conditional） | E3 最佳剪枝 + E2 最佳量化组合 | 同 E3 | 组合压缩 | 视 E3 | 视 E3 | 视 E3 | 否 |
| **E5** | QAT（fallback only） | ms_nose_rot_caug 单一 | 仅当 E2b 於 valid 未達 §13 驗收；9 folds 不做 | **是**（需批准） | train split | 是 | 否（新檔） |

**不纳入**：Knowledge Distillation / 新 student（§4.1 理由 4）；DTP/early-exit
類動態推理（Phase 3 已否決）；max-autotune compile modes（P1 已測，compile
cold 259 s，非压缩軸線——E0 重測僅用 eager/default/reduce-overhead 三模式，
**偏離處如实標記**，不與 P1 五模式矩陣直接比較）。

**每個實驗的可重現記錄**（沿用既有規則）：seed 42、環境（torch/CUDA/GPU/driver）、
git commit、完整 log、原始矩陣/分數持久化（不只 summary）、獨立 checkpoint 檔名
（`phase4/p3/models/<name>_<variant>.pth`）。

---

## 6. Classification Evaluation Protocol

**對象**：ms_nose_rot_caug（9 類）主；（可选）e7_caug。

| 指標 | 定義 | 資料 |
|---|---|---|
| Test Accuracy | top-1 | **test，僅凍結後單次** |
| Macro F1 | 9 類 unweighted mean | test，單次 |
| Per-class Recall | 9 類個別 | test，單次 |
| Worst-class Recall | min(per-class recall) | test，單次 |
| Confusion Matrix | 9×9 | test，單次 |

**Selection 階段（test 前）**：所有量化/剪枝設定（後端、obs 模式、calibration
子集大小、pruning ratio 若啟動）之選擇**只用 valid**（702 張）：accuracy、
macro F1、worst-class recall、以及 logit 層级與 FP32 的一致性（max |Δlogit|、
argmax 一致率）。FP32 對照數字**重用既有 artifacts**（0.9858/0.9857，同一資料、
同一 eval 程式碼路徑 → 公平），不重跑 FP32 test（避免冗餘 test 存取）。

**實作**：`research_eval.logits_of` + `sec_test_metrics` 路徑復用；compressed
模型以 `build_model_from_ckpt` 重建後 load 压缩 state_dict（或 wrapped 模型，
视 quantization backend 而定），前處理完全一致（Resize224+ToTensor，無
normalization）。FP16/BF16 变體：features/logits 以 **float32 記錄**（避免
存储精度污染下游比較），如實標記 compute dtype。

---

## 7. Inference Benchmark Protocol

**GPU 軌（沿用 P1 協議，標記偏離）**：
- Modes：eager、compile default、compile reduce-overhead（**不跑 max-autotune**：
  P1 已測且 compile cold 達 259 s；偏離处如实記錄，比較時僅對同 mode）。
- Batch sizes：1 / 8 / 16 / 32（與 P1 相同）。
- Timing：per-iteration CUDA events、zone C steady state（bs1:300、bs8/16:200、
  bs32:150 iters）、zone A/B warm-up 分開記錄、first-call compile 時間 separately。
- Peak GPU memory：`torch.cuda` stats per steady zone（與 P1 同）。
- Sessions：壓縮变體與 E0 基準**同 session 或相鄰 session** 重測（熱機/快照
  條件一致）；CV 門檻沿用 P1（<5%）。
- **禁止**跨 mode/bs/條件比較（用户規則：不可拿不同條件數據比較）。

**CPU 軌（新增，E2 必要）**：P1 無 CPU 數據 → CPU bs1（+bs8 参考）median/mean/p95，
warm-up 50 + 200 iters（Phase 3 inference_opt 慣例），eager only（compile on CPU
非本案軸線）。E0 的 FP32 CPU 基準**必須同軌重測**（新基準，標記為 P3-CPU 軌，
不與任何 GPU 數字混比）。

**FLOPs/MACs**：`torch.utils.flop_counter`（conv+transformer 全路徑，bs1）於
E0/E1/E2/E3 各变體実測記錄（解析公式不採用——實測可捕獲實際算子路徑）。

**Compression 指標**：params（logical）、stored bytes（checkpoint 檔大小 +
序列化後 in-memory state dict bytes）、compression ratio（vs FP32 2,610,079 B）、
peak memory（GPU/CPU）、FLOPs。

---

## 8. OOD Evaluation Protocol

**核心原則：與 FP32 基準公平比較；P2 原有基準全部保留；D_MGN/C_WCR 是
selection protocol 研究結果，不当作已驗證 deployment method。**

管線（完全沿用 P2，唯模型換成 compressed 变體）：

1. **表徵抽取**：loco_v3 9 個 fold ckpt 的 compressed 变體 → `MultiRepHook`
   cls/penult/gap/concat（維度不變：128/128/128/256）→ 存
   `phase4/p3/results/p3_ood_feats_{fold}_{variant}.npz`（float32）。
2. **分數**：`fit_maha`（class-conditional shared covariance，train known
   features 擬合，held-out class 不在 bank）→ **primary = maha on cls**
   （基准 0.8798）；secondary = penult/concat（ completeness）。
3. **指標**：per-fold + mean AUROC、AUPR、FPR95、TPR@FPR5；known-class
   accuracy；另報 per-class（pseudo-class）分解。
4. **漂移診斷**（压缩特有）：FP32 vs compressed 的 (a) 表徵 cosine similarity
   分布、(b) per-sample maha score 的 Spearman rank correlation、(c) score
   分布位移（mean/std）。**診斷只解釋機制，不作為 selection 依據**。
5. **隔離**：fold 結構、held-out class、train-only covariance 擬合——全部沿用
   P2 已建立原則；不引入任何 test 資訊進入分數計算。
6. FP32 對照：直接引用 `p2_feats_*.npz` 快取 + 既有結果（0.8798 等），
   E0 階段抽 1 fold 重抽驗證快取一致性（bit-identical 或记录微小数値差）。

**驗收（預登記，見 §13）**：mean maha AUROC ≥ 0.8798 − 0.010；TPR@FPR5 ≥
0.5954 − 0.020。未達 → 如实記錄負面結果 + 機制解释（規則 10），不調整協議。

---

## 9. Data Leakage Prevention 與檔案管理

| 規則 | 實作 |
|---|---|
| Calibration 只用 train split | E2b/E2c：train 9 類 × 114 = 1,026 張（class-balanced，seed 42）；**manifest（檔清單+sha256）持久化**；test/valid  Zero 存取 |
| QAT 只用 train（若啟動） | 同上；20 epochs、best-by-validation（Phase 3 慣例） |
| Hyperparameter/設定選擇只用 valid | 所有 quantization/pruning 設定決策點都在 valid；test 前凍結全部設定 |
| Test 僅凍結後單次 | 分類 test 指標 + OOD test 分數（若該变體通過 valid 验收）各跑一次；**不得依 test 結果回頭調整** |
| OOD 隔離 | P2 原則沿用（fold/held-out/train-only covariance） |
| 原始 checkpoints 唯讀 | §2.1 SHA256 表為執行前基線；P3.0 重記完整 sha256；執行後比對（post-audit 慣例） |
| P1/P2 原始結果唯讀 | `phase4/results/` 既有檔案零修改；新結果全在 `phase4/p3/results/` |
| 独立 checkpoint | `phase4/p3/models/ms_nose_rot_caug_{fp16,bf16,int8dyn,int8stat[,pruned*]}.pth`；loco 变體 `loco_v3_{fold}_{variant}.pth`；**绝不覆寫** `phase3/models/` |
| 目录 | 代碼 `phase4/p3/src/`、結果 `phase4/p3/results/`、模型 `phase4/p3/models/`、calibration manifest `phase4/p3/calibration/`、報告 `phase4/reports/p3_*_zh_TW.md` |
| 可追溯 | 每階段 git commit（HEAD 基線 `f89c4d9` 記錄於本檔）；環境/seed/參數/log 全記錄 |

---

## 10. 預期風險及解決方式

| # | 風險 | 緩解 |
|---|---|---|
| 1 | **GPU INT8 在 Blackwell（sm_120）+ torch 2.14 不可用或無加速** | E2c 先 probe（cheap）；不可用則 E2 僅 CPU 軌，GPU 收益如实記錄為不可用 |
| 2 | **OOD 表徵漂移 > 分類漂移**（maha 對特徵位移敏感；quantization 直接改 cls 特徵数値） | §8.4 漂移診斷先行；預登記 OOD 驗收閾值；未達 → 負面結果保留 + 機制解释；E1（fp16/bf16）漂移最小，作為安全底 |
| 3 | **bs1 GPU latency 無改善甚至退化**（launch-bound 實證；量化 dequant 開銷） | 不预设期待；同 condition 實測；退化 >5% 即記録為该变體限制 |
| 4 | torch.compile × quantization 交互（graph break/fallback） | 壓縮变體同時測 eager 與 compiled；結果分軌記録 |
| 5 | Calibration 分佈偏移（train vs valid/test 影像特性） | class-balanced、大子集（1,026）、valid 上验证 activation 覆盖；obs 模式比較於 valid |
| 6 | FP16/BF16 数値问题（LayerNorm/pos_embed 在低精度） | 既有 Phase 3 證據：fp16 test acc identical（0.9858）；bf16 動態範圍較安全；特徵以 float32 記録 |
| 7 | E3 magnitude pruning 無 fine-tune 掉點大 | 定位為曲線探測（non-blocking）；升级需另外批准 fine-tune |
| 8 | 9-fold OOD 重抽成本/一致性 | P2  precedent：全矩陣 0.3 min；抽取每 fold 秒級；E0 先驗證快取一致性 |
| 9 | 比较不公（不同 benchmark 條件） | 嚴格同 mode/bs/session 條件比較；CPU 軌独立標記；偏離 P1 處（無 max-autotune）明文記録 |

---

## 11. 計算資源與時間估計

| 工作 | 資源 | 估計 |
|---|---|---|
| P3.0 基線快照（sha256、環境、manifest） | CPU | ~5 min |
| E0 重測（GPU 3 modes × 4 bs × 1 model + CPU 軌 + OOD 快取一致性） | GPU | ~30–45 min（compile cold 为主要成本；無 max-autotune） |
| E1 fp16/bf16（cast + valid 確認 + benchmark + OOD 9 folds 抽取） | GPU | ~30 min |
| E2a/E2b PTQ 转换 + calibration 抽取 + CPU/GPU benchmark + valid 選擇 | CPU+GPU | ~1–1.5 h（轉換秒級；benchmark 為主） |
| E2c GPU probe | GPU | ~10 min |
| OOD 完整比较（所有通過 valid 的变體 × 9 folds × 4 reps + maha + 指標 + 漂移診斷） | GPU/CPU | ~30 min（P2 precedent 外推） |
| 凍結後單次 test 評估（分類 + OOD） | GPU | ~10 min |
| 報告 + commits | — | ~1 h（.agent 時間） |
| **總計** | | **GPU ~2–3 h、CPU ~2 h（不含 QAT fallback；QAT 若啟動：单一模型 20 epochs ≈ 數小時 × 批准後估计）** |

無長時間未批准实验：所有上述工作需在使用者批准本設計後才執行；E5/QAT 與
E3-fine-tune 為獨立批准點。

---

## 12. P3 執行順序

1. **P3.0 基線凍結**：完整 sha256（§2.1 的 11 個 ckpt + P2 相关 artifacts）、
   環境記錄、calibration manifest 生成（train 1,026 張）、`phase4/p3/` 目录建立、
   baseline hashes 檔持久化。
2. **P3.1 E0 基準重測**：GPU（eager/default/reduce-overhead × bs{1,8,16,32}）
   + CPU 軌 + FLOPs + OOD 快取一致性（1 fold 重抽驗證）。
3. **P3.2 E1**：fp16/bf16 变體 → 大小/參數/valid 精度 → benchmark → OOD 9 folds。
4. **P3.3 E2**：E2c probe → E2a dynamic → E2b static（calibration）→ valid 選擇
   最佳設定 → benchmark（CPU 主、GPU 依 probe 結果）→ OOD 9 folds。
5. **P3.4 凍結**：所有設定/变體凍結（git commit）→ **單次 test 評估**
   （分類 + OOD）→ 結果持久化。
6. **P3.5（条件性，需另外批准）**：E3 pruning 探測 / E4 組合 / E5 QAT fallback。
7. **P3.6 收尾**：post-audit（原始 artifacts 零修改比對、test 存取計數、
   可重算性驗證）＋ 最終報告 `phase4/reports/p3_compression_final_report_zh_TW.md`
   ＋ commits。

每階段完成即 commit（可追溯）；任何階段失败/未達验收 → 保留负面結果，
不删除、不回頭調整。

---

## 13. 每階段驗收條件（預登記，test 前凍結）

| 階段 | 驗收條件 |
|---|---|
| P3.0 | 11 個原始 ckpt sha256 記錄完成；calibration manifest 持久化；`phase4/p3/` 建立；git commit |
| P3.1 E0 | 重測 latency CV < 5%（同 P1 門檻）；OOD 快取一致性確認（bit-identical 或記録数値差）；FP32 基准数字與既有 artifacts 一致（0.9858/0.9857/0.8798/0.5954） |
| P3.2 E1 | 大小 ≈ 2×↓（實測記錄）；valid accuracy ≥ FP32 − 0.0005（Phase 3 證據 expect identical）；OOD mean AUROC ≥ 0.8698；latency 不如實記錄（無門檻，預期 ~1×） |
| P3.3 E2 | **分類**：test accuracy ≥ FP32 − 0.005（0.9808）、macro F1 ≥ −0.005、worst-class recall ≥ −0.01；**OOD**：mean maha AUROC ≥ 0.8698（0.8798−0.010）、TPR@FPR5 ≥ 0.5754（0.5954−0.020）；**大小** ≥ 1.5×↓（E2a）/ ≥ 2.5×↓（E2b 目標，未達如实記録）；**latency** 同條件下無 >5% 退化（CPU 軌應改善，如實記録）；E2c probe 結果（可用/不可用）如實記録 |
| P3.4 | 冻結 commit 存在；test 僅单次執行（存取計數 = 預期）；全部 raw 数据持久化（可獨立重算） |
| P3.6 | post-audit PASS（原始 artifacts sha256 零变化、無 test leakage、test 存取計数符合記錄）；報告完整（含负面結果） |

**未達验收的處理**：保留负面結果 + 機制解释（規則 10）；不调整协议、不
回頭修改閾值、不选择新的部署配置。

---

## 14. 禁止事項確認（本階段）

- [x] 未量化任何模型（僅 import 級 API 存在性驗證）
- [x] 未剪枝
- [x] 未重新訓練
- [x] 未覆寫任何 checkpoint（全部唯讀；SHA256 已記錄為基線）
- [x] 未修改 Phase 1–3
- [x] 未執行新的 test evaluation
- [x] 未選擇新的正式部署模型（ms_nose_rot_caug 為 Phase 3 既有 rule-6 選定，沿用）
- [x] 未啟動長時間實驗

## 15. 停止條件

本設計文件完成後：**停止，等待審閱與批准**。批准前不執行 P3.0 以后的任何
實驗步骤；E3-fine-tune / E5-QAT 為獨立批准點。

---

*文件生成：2026-12-25。盤點数据全部來自實際 repository 檢查（git `f89c4d9`、
既有 results/config artifacts、checkpoint state_dict 實測），無猜測数値。*