# Phase 3-D0：跨資料集可行性earch記錄（Priority 4 目標 1–3）

**日期**：2026-12-24
**目的**：Usage 規則「優先尋找真正不同來源的 RGB wafer surface defect
dataset」——記錄實際搜尋結果與判定，作為「進行 proxy domain shift」
替代方案的證據基础。
**方法**：web search（兩組查詢：RGB wafer surface defect classification /
public download），逐候選評估：模態、類別定義、可用性、與本專案
9 類體系的對應性。

## 候選資料集評估表

| 資料集 | 模態 | 類別 | 規模 | 可用性 | 判定 |
|---|---|---|---|---|---|
| **WM-811K**（Kaggle qingyi） | wafer **map**（die 級二元/三態分佈圖） | Center/Donut/Edge-Loc/Edge-Ring/Loc/Random/Scratch/Near-full/none（= 本專案 9 類體系的來源） | 811,457 maps | 公開（CC0） | ✗ 模態不符（map ≠ 表面影像）；Phase 2 已判定 |
| **Mixed-type Wafer Defect Datasets**（Donghua/Kaggle co1d7era/HF waferguard） | wafer **map**（52×52） | 38 種混合圖樣 | 38,015 | 公開（CC-BY） | ✗ 模態不符；類別體系不同 |
| **WaferVista**（HF JJ01X） | WM-811K 衍生的 64×64 密度視圖 | 16 類 wafer pattern | 30,332 | 公開（CC-BY） | ✗ 同源（WM-811K 衍生）＋模態不符 |
| **BenedictChannn/Wafer-classifier**（GitHub） | 名义 RGB，實為 **26×26 map 渲染** | 9 類（WM-811K 同名體系） | 14,366 | 公開 | ✗ 類別同名但影像本體是 map rendering，非表面 fotos；且極度不平衡（None 13,489 / Donut 1） |
| **TexWDS**（arXiv 2603.14282） | **真 RGB 表面影像** | 7 類（block etch/coating bad/particle/PI particle/PO contamination/scratch/SEZ brunt） | 4,531 | ✗ 不公開（"upon reasonable request"） | ✗ 類別體系不同（9→7 無對應）＋不可取得 |
| **ICME 2026 Grand Challenge**（arXiv 2607.04675） | 真 RGB 表面影像（high-res micrograph） | 7 類（Scratch/Dent/Particle/Damage/Stain/Bubble/Chipping） | 3,800+（pixel-level 標註） | 需報名参赛 | ✗ 僅 Scratch 重疊；任務是偵測/分割＋severity grading，非 9 類分類 |
| **ztao3243/Wafer-Datas**（CC-De-YOLO 論文） | 真 RGB 表面影像 | 6 類 | 4,330 | GitHub 公開 | ✗ 類別體系不同；偵測任務（bounding box） |
| **dennishilgert/wafer-surface-defect-detection**（GitHub） | 使用 Kaggle "Mixed-type Wafer Defect Dataset" | 6 類 | — | 公開 | ✗ 所引資料集實為 52×52 map；類別不符 |
| **ScratNet 資料集**（arXiv 2607.10214） | RGB scratch 影像 | 仅 scratch（分割） | 8,200 | 论文附屬 | ✗ 任務不符（二類分割） |

## 結論（誠實判定）

1. **本專案的 9 類體系（Center/Donut/Edge-Loc/Edge-Ring/Local/Near-Full/
   Normal/Random/Scratch）源自 WM-811K 的 wafer-map 分類傳統**；公開的
   真 RGB 表面影像資料集使用**完全不同的缺陷物理分類**
   （particle/scratch/stain/coating/etch…），兩套體系**無合法對應**。
2. 唯一 9 類同名的公開候選（BenedictChannn）實為 26×26 map rendering，
   與本專案的 224×224 表面影像模態不同——**不可當作相同分類任務**
   （使用者規則 1）。
3. 真 RGB 候選（TexWDS/ICME/ztao3243）要嘛不公開、要嘛需報名、要嘛
   任務/類別不符——**無一可作為 drop-in 的跨資料集測試集**。
4. ⇒ **真正 Cross-Fab / Cross-Dataset Evaluation 在可取得資料下客觀
   無法執行**。依使用者預備方案（目標 4），繼續進行**明確標註的
   proxy domain shift**（imaging-condition shifts：blur/contrast/
   brightness/noise + Phase 3-A 的 contrast 結果），並全程標註為
   proxy，**不描述成真正的 Cross-Fab Generalization**。

## 替代方案（本週期執行）

- **D0**：Phase 2 proxy suite（10 shifts + clean，與 Phase 2 完全相同
  的 deterministic 函數）重新評估 Phase 3-A 模型（ms_nose_rot_caug、
  e7_caug）——檢驗 contrast-aug 訓練是否也改善**其他** imaging shifts。
- **D1**：Style augmentation 訓練（Fourier 低頻振幅 jitter——illumination/
  optics style 的频域代理），在 ms_nose_rot_caug recipe 上加训
  （ms_nose_rot_caug_styleaug），與無 style aug 版本对照。
- **D2**：全部模型 × 全部 shifts 評估 → worst-domain accuracy、
  per-shift deltas；E1 Hybrid 对照保留（Phase 2 已有，量測协议一致）。
- **Feature Alignment（CORAL/FixStyle 配對交換）**：需要真实 target
  domain 才有定義；proxy shifts 下無合法 target → 列為限制，不實測
  （避免偽造跨域敘事）。

## 來源（search results, 2026-12-24）

- https://arxiv.org/html/2603.14282v1 （TexWDS, 4531 RGB, 7 類, 不公開）
- https://arxiv.org/html/2607.04675v1 （ICME 2026 Challenge, 3800+, 7 類, 報名制）
- https://github.com/BenedictChannn/Wafer-classifier （26×26 map rendering, 9 類同名）
- https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map （WM-811K, CC0）
- https://www.kaggle.com/datasets/co1d7era/mixedtype-wafer-defect-datasets （52×52 maps）
- https://huggingface.co/datasets/JJ01X/WaferVista （WM-811K 衍生）
- https://reference-global.com/download/article/10.2478/fcds-2024-0014.pdf （ztao3243/Wafer-Datas, 4330, 6 類偵測）
- https://github.com/dennishilgert/wafer-surface-defect-detection （引 map 資料集, 6 類）
- https://arxiv.org/pdf/2607.10214 （ScratNet, scratch 分割）