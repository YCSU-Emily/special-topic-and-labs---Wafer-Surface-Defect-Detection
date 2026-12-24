# Phase 3 研究計畫：未達標問題之根因分析與改善實驗

**日期**：2026-12-24
**狀態**：Step 1（Repository Audit）完成 → 本計畫為 Step 2 產物
**前提**：Phase 1 與 Phase 2 成果唯讀；所有新實驗產物位於 `phase3/`；不覆蓋、不刪除、不公開任何既有成果。

---

## 0. Repository Audit 摘要（實測，非推測）

### 0.1 環境與硬體

| 項目 | 狀態 |
|---|---|
| GPU | NVIDIA RTX 5090 32,607 MiB；目前仅使用 949 MiB（4% 利用率）→ 几乎全空闲 |
| 其他 GPU 程序 | pid 3051（504 MiB）——保留不动 |
| Python | `/home/emily/miniconda3/envs/mmipVLM/bin/python`（沿用，不另建環境） |
| 核心套件 | torch 2.14.1+cu130、torchvision 0.29.1、sklearn 1.9.1、numpy 2.4.6、scipy 1.17.1、matplotlib 3.11.2、PIL 12.3.0、**cv2 5.0.0（CLAHE 可用）**、pandas 3.0.6 |
| 未安裝 | torchprofile（不需要——FLOPs 沿用 Phase 1/2 的 `torch.utils.flop_counter.FlopCounterMode`）；git-lfs（若權重改 LFS 才需要） |
| 結論 | **無需安裝任何套件** |

### 0.2 專案結構與 Git

- Git repo 已存在（commit `c54f22f`，branch `main`，361 檔，工作樹乾淨）；GitHub 推送仍待使用者授權（本計畫期間僅本地 commit，不推送、不公開）。
- `phase3/` 尚未建立 → 本計畫建立 `phase3/{src,results,models,plots,reports}`。
- Phase 1：`src/`（20 支腳本）、`results/`（102 檔）、`models/`（29 .pth）、`plots/`（39 PNG）、`reports/`（6 檔）。
- Phase 2：`phase2/{src,results,models,plots,reports}`（119 檔；16 ckpt）。

### 0.3 資料切分（實測）

`data` symlink → 外部 dataset；train **5,607** / valid **702** / test **702**（每類 test 78 張）——與 Phase 1/2 協定完全一致，所有 Phase 3 實驗沿用相同切分與評估 protocol（規則 7）。

### 0.4 可直接使用的模型與程式

**Checkpoint（全部实測存在）**：

| 用途 | 檔案 |
|---|---|
| E0 baseline | `models/baseline_best.pth` |
| E1 hybrid | `models/hybrid_best.pth` |
| E3 ms_se / E3b ms_nose / E3c ms_rot_se | `models/ms_se_best.pth` / `ms_nose_best.pth` / `ms_rot_se_best.pth` |
| E6 hybrid_focal | `models/hybrid_focal_best.pth` |
| **E7 ms_rot_se_focal（現行最佳）** | `models/ms_rot_se_focal_best.pth`（651,193p、0.9915） |
| DTP v3.1 | `phase2/models/dtp_v31_best.pth` |
| 等變 CNN | `phase2/models/{c2_hybrid,c4_hybrid,c4_plain,c4_hybrid_ws}_best.pth` |
| 5-seed 複本 | `models/`（Phase 1 E7 seed42）+ `phase2/models/{hybrid,ms_rot_se_focal}_s43–46` |

**可沿用程式**：`src/{common,research_eval,research_models,hybrid_model,benchmark_gpu,trainer}.py`（模型註冊、指標、延遲benchmark）、`phase2/src/{proxy_domain_shift,openset_loco,diag_dtp_probe,dtp_v31_latency_tradeoff,stats_seed_reliability,trainer_p2}.py`（移位協議、LOCO 協議、延遲量測、訓練器）。`RE.load_model(name)` 由 checkpoint 中的 `model_type/model_kwargs` 重建模型——**七個模块對照模型（E0/E1/E3/E3b/E3c/E6/E7）全部可直接載入，無需重訓**。

### 0.5 四大待改善問題現況（皆為已验证的 Phase 2 實測結果）

| # | 問題 | 現況數據 | 證據檔 |
|---|---|---|---|
| P1 | Contrast 敏感 | E7 contrast×0.7：0.9915→**0.8746**（−11.7pp，worst-class recall→0.0）；hybrid 仅 −0.3pp；baseline 0.7721 | `phase2/results/proxy_domain_shift.csv` |
| P2 | Open-set 不可靠 | 9-fold LOCO：energy AUROC 均值 0.597、FPR95 0.689；Center/Donut/Near-Full 高信心誤分致失效（Center energy 0.047） | `phase2/results/openset_loco.json`、`openset_scores_*.npz` |
| P3 | DTP 無加速 | dynamic budget 坍縮 keep-all（P(k=196)=0.9998）；强制 k=50 之 bs1 延遲 ≈1.0×；scorer 修復本身成功（k=98：0.9316 vs Phase-1 0.7607） | `phase2/results/dtp_v31_{calibration,test,latency_tradeoff}.json` |
| P4 | 跨域不可行 | 單一出產來源、無 fab metadata；WM-811K 為不同模態；proxy shift 已做但 E7 對比度弱點暴露 | `phase2/reports/cross_dataset_feasibility_zh_TW.md` |

---

## 1. 四大問題根因分析（假設 ← 待實驗验证，非結論）

### 1.1 P1 Contrast 敏感：候選根因

**已知事實**：(a) 前處理为 `Resize(224)+ToTensor`，**無 normalization**，輸入分佈 [0,1]；(b) proxy shift 的 contrast 定義為「逐影像減均值→縮放→加回均值」，即**像素振幅分佈壓縮**；(c) E7 與 hybrid 的差異仅為 {multi-scale, SE, rotation-aug, focal} 四模块组合；(d) baseline（無任何模塊）在 contrast×0.7 也跌至 0.7721 → **對比度敏感非 E7 独有，但 E7 的退化幅度介於 hybrid（免疫）與 baseline（脆弱）之間，暗示某模塊组合加劇了敏感**。

**候選假設（H1–H4，待模塊歸因实验判别）**：
- **H1 分布偏移（所有模型共有）**：無 normalization → 訓練時看到的像素振幅分佈與 shifted 輸入不同；早期卷積对振幅敏感。預測：所有模型都受影响，hybrid 倖存可能因 Transformer 的 LayerNorm 吸收振幅变化。
- **H2 SE 模塊**：通道重校準依赖输入振幅统计；振幅压缩 → SE 权重重心偏移。預測：ms_se vs ms_nose 在 contrast 下差异显著。
- **H3 Rotation aug**：RandomRotation 双线性插值已轻微平滑图像；长期训练可能让模型对「对比度/清晰度变化」过拟合到训练分布。預測：ms_rot_se vs ms_rot_se_focal 差异显著。
- **H4 Focal loss**：focal 降低易样本权重 → 模型在低信心（低对比度=特征弱化=类似低信心）样本上训练不足。預測：hybrid_focal vs hybrid 在 contrast 下差异显著。

**判別实验（无需訓練）**：7 模型 × {clean, ×0.7, ×0.5} 模塊歸因 + 逐類 recall + logit/信心統計 + train-vs-test 像素统计对比。

### 1.2 P2 Open-set：候選根因

**已知事實**：confidence-based 分數（MSP/entropy/energy）本質上偵測「模型不確定」；Center/Donut/Near-Full 被 8-class 模型**高信心誤分**（例如 Center 影像被高信心分到某缺陷類）→ 所有 confidence 分數失效甚至反向。

**改善方向（文献支撑）**：
- **Mahalanobis distance**（Lee et al. 2018, NeurIPS）：以 training-time 特徵的 class-conditional Gaussian（共享 covariance）計算馬氏距離——專為緩解「高信心 OOD」設計，理論上對 confidently-wrong 有效。
- **Feature-space kNN / NPC score**：特徵空间 nearest-neighbor 距離，不依赖 logit 信心。
- **Class-wise vs global threshold**：每類独立校準阈值（validation 校準，test 仅评估一次）。
- **Calibration（temperature scaling）**：注意——溫度縮放不改变 ranking → AUROC 不变；它改善的是 ECE/阈值可 transferred 性，须誠實說明。
- **Logit norm / feature norm**：简单基線對照。

**工程需求**：Phase 2 LOCO 未存 fold 模型与訓練特徵 → 需扩展 `openset_loco.py`（存每折最佳模型 + train/valid 特徵 + test 特徵），重跑 9 folds（~3.5 min/fold）。**协议不变**（同 8-class 訓練、同 held-out=unknown、同 metrics），仅增加分數與存檔。

### 1.3 P3 DTP 加速：候選根因

**已知事實**：(a) bs=1 延遲對 token 數几乎不敏感（k=50 vs k=196 差 <2%，杂訊等級）→ bottleneck 不在 Transformer 序列長度；(b) CNN backbone 在剪枝前，占計算主體；(c) bs=1 為 kernel-launch bound（GPU 利用率低）。

**改善方向**：
- **Latency breakdown**（torch profiler / 分段计时）：量化 CNN backbone / patch-embed / attention / FFN / 各层占比 → 證據驱动決策。
- **torch.compile + CUDA graphs**：针对 launch-bound 的 bs=1 情境（编译成本计入评估）。
- **Early feature pruning**：在 backbone 早期（stage1/2）就减少空间分辨率/通道 → 真正减少 backbone 计算（需重訓，代价高，先做可行性分析）。
- **Early-exit / 动态深度**：简单样本提前退出。
- **比較对象**：fixed-k、dynamic-k（v3.1）、early-exit、channel-pruning baseline（Phase 1 opt_a/b/c 已证明 channel reduction 有效但伤精度）。
- **誠實原則**：若無實測加速，保留負面結果，轉向真正有效的輕量化方向（例如 c4_plain 已展示 0.33ms bs1 的等變輕量化路线）。

### 1.4 P4 Domain 稳健：现状与方向

**已知事实**：本地資料單一出產來源；WM-811K 模态不符（die-level binary map）；proxy shift 已量化成像条件敏感（對比度為最大弱點，與 P1 連动）。

**方向**：
- **先搜索真正相容的 RGB wafer surface dataset**（不同 fab/來源、9 類或可映射類別、光學影像）——web 调查 + 與使用者確認；**不得假設标签語意相同**。
- 若取得相容資料：真 cross-dataset 評估（E1 vs E7）。
- 若不可得：明确的 proxy _extensions——**style augmentation**（Fourier amplitude randomization、color jitter 扩展）、**feature alignment**（CORAL/MMD 正則）、对比度增强訓練（與 P1-C 連动，一石二鸟）。
- 所有結果明確標註：真跨資料集 / synthetic shift / proxy shift。

---

## 2. 實驗設計與執行順序

### Phase 3-A：Contrast Robustness（Priority 1）

| 步骤 | 内容 | 訓練？ | 產出 |
|---|---|---|---|
| **A1 模塊歸因诊断** | 7 模型（E0/E1/E3/E3b/E3c/E6/E7）× {clean, ×0.7, ×0.5}；逐類 recall、logit 統計、信心、train-vs-test 像素分布 | 否 | `contrast_diagnosis.csv/json` |
| **A2 Inference-time 前處理** | 對 shifted 输入套用：per-image variance restoration（stats-fix）、CLAHE（clip 2/4）、gamma（0.75/1.33）；E7+hybrid 評估 + 前處理延遲开销 | 否 | `contrast_preprocessing.csv/json` |
| **A3 Training-time contrast aug** | 若 A1/A2 顯示可改善：E7 recipe + RandomContrast/uniform-contrast-scale aug 重訓 20ep（~3 min/run）；對照：無 aug（既有 E7）、僅 CLAHE 前處理 | 是（2–3 runs） | `phase3/models/`、metrics、與 E7 完整对比 |
| **A4 驗證** | 最佳候选：original acc、contrast×0.7/×0.5、**rotation 135°**（不可牺牲）、macro F1、per-class recall、bs1 latency | 否 | 对比表 + 圖 |

**Baseline**：E7（既有，0.9915/0.8746/0.9872@135°）+ hybrid（0.9886/0.9858）。
**成功判準**：contrast×0.7 acc ≥ **0.95**（hybrid 水準）且 original ≥ 0.9886（不明顯退步）且 135° ≥ 0.9858（royation 稳健不牺牲）且 latency 增加 ≤ 10%。
**失敗判準**：仍 < 0.93，或 rotation/原始 accuracy 退步 → 如實列為限制 + 替代方案（部署端固定前處理）。

### Phase 3-B：Open-set / OOD（Priority 2）

| 步骤 | 内容 | 訓練？ |
|---|---|---|
| **B1 扩展 LOCO** | `openset_loco_v3.py`：存每折最佳模型 + train/valid/test 特徵；分數新增 **Mahalanobis、kNN、NPC、logit-norm**；保留 MSP/entropy/energy | 是（9 folds × ~3.5 min ≈ 32 min） |
| **B2 分析** | logit/confidence/energy/特徵分布 per held-out class；class-wise vs global threshold（**validation 校準、test 單次評估**）；temperature scaling 對 ECE 與 AUROC 的影响（誠實：AUROC 不变） | 否 |
| **B3 報告** | 全部 9 folds + 平均值（**不挑好 folds**）；與 Phase 2 v2 结果对比 | 否 |

**Baseline**：Phase 2 LOCO v2（energy AUROC 0.597 / FPR95 0.689）。
**成功判準**：mean AUROC ≥ **0.75** 或 ≥6/9 folds FPR95 ≤ 0.5，且 known-class acc ≥ 0.98。
**失敗判準**：Mahalanobis/feature 分數仍 < 0.65 → 列為限制，建議部署端专用 OOD 訓練。

### Phase 3-C：Practical Acceleration（Priority 3）

| 步骤 | 内容 | 訓練？ |
|---|---|---|
| **C1 Latency breakdown** | E7 与 DTP v3.1 分段计时 + torch profiler：CNN backbone / embed / attention / FFN / 输出层占比；bs ∈ {1, 16} | 否 |
| **C2 torch.compile / fusion** | `torch.compile` + CUDA graphs 對 E7/DTP 的 bs1/bs16 加速（含编译成本 amortization 分析） | 否 |
| **C3 方向評估** | 若 C1 显示 backbone 主導：early feature pruning 可行性分析（不重訓，僅計算理論加速比 + 文獻）；early-exit 原型评估；必要時以 c4_plain 路线（已实測 0.33ms）為替代輕量化方案 | 視結果 |
| **C4 誠實結論** | 實測 wall-clock speedup ≥1.2× 且 acc 损失 ≤0.5pp 才算成功；否則保留負面結果 + 转向 | 否 |

**Baseline**：E7 bs1 0.645ms / DTP v3.1 fixed_196 0.898ms（Phase 2 实測）。

### Phase 3-D：Domain Robustness（Priority 4）

| 步骤 | 内容 |
|---|---|
| **D1 資料搜索** | web 调查真正相容的 RGB wafer surface defect dataset（不同來源、类别可映射）；**先確認标注语义再決定**；與使用者確認取得方式 |
| **D2a 若可得** | 真 cross-dataset：E1 vs E7 零样本評估 + 微調對照（明確標註） |
| **D2b 若不可得** | Style augmentation（Fourier/color jitter）+ feature alignment（CORAL/MMD）訓練实验；E1 vs E7 在扩展 proxy shifts（含 P1 的對比度系列）下对比；全程標註 proxy |

---

## 3. 執行順序與依賴

```
A1（诊断，~10 min）→ A2（前處理，~15 min）→ A3/A4（訓練+驗證，~30 min）
        ↓ 結果决定 A3 是否執行
B1（LOCO v3，~35 min）→ B2/B3（分析，~20 min）
C1（breakdown，~15 min）→ C2（compile，~20 min）→ C3/C4
D1（搜索，與 A/B/C 并行）→ D2
```

總预估 GPU 時間：**~2.5–3.5 小時**（訓練仅 A3 與 B1）。GPU 目前几乎全空闲；每次訓練前檢查 `nvidia-smi`，避免与使用者程序冲突（規則 12）。

## 4. 實驗管理規則（使用者指定，逐項遵守）

1. Phase 1/2 原始結果不覆蓋（唯讀复用以路徑隔離實現）。
2. 所有新實驗统一在 `phase3/`。
3. 每個實驗記錄 config、seed、checkpoint、metrics（JSON 输出含完整 config）。
4. 每個模型記錄參數量、FLOPs、latency（沿用 FlopCounterMode + benchmark_gpu 协议）。
5. 保留完整訓練紀錄（history CSV + log，不只報最佳 epoch）。
6. 不用 Test Set 選擇超參數（所有选择 best-by-validation；test 單次最終評估）。
7. 相同資料切分（5,607/702/702）與評估 protocol。
8. 失敗實驗保留並解釋原因。
9. 所有數據来自實際執行。
10. 提高 Accuracy 時不得隱藏其他指標退步（完整指標表）。
11. 每個實驗有 Baseline 對照（E7 / hybrid / Phase 2 对应结果）。
12. 記錄 GPU 使用狀況，避免重複訓練（先检查 checkpoint 存量）。

## 5. 產物路径規劃

```
phase3/
├── src/        p3_paths.py, contrast_diagnosis.py, contrast_preprocessing.py,
│               train_contrast_aug.py, openset_loco_v3.py, latency_breakdown.py,
│               compile_bench.py, ...（逐步建立）
├── results/    contrast_diagnosis.{csv,json}, contrast_preprocessing.{csv,json},
│               openset_loco_v3.{csv,json}, latency_breakdown.json, ...,
│               phase3_final_results.csv, phase3_final_summary.json
├── models/     contrast-aug 訓練 ckpt（若 A3 執行）
├── plots/      各實驗圖 + phase3 最終圖
└── reports/    phase3_research_plan_zh_TW.md（本檔）、各實驗中文記錄、
                phase3_final_report_zh_TW.md
```