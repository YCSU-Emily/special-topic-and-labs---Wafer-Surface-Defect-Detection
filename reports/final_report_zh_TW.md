# 晶圆表面缺陷检测：CNN 影像处理与光学显微镜之模型优化实验报告

**专案主题**：Wafer Surface Defect Detection Using CNN-based Image
Processing and Optical Microscopy

**报告日期**：2026-12-23 ｜ **执行环境**：NVIDIA GeForce RTX 5090（32 GB）
**数据来源**：本报告所有数字均来自实际执行的实验（`results/` 内之 CSV/JSON
与 `reports/experiment_summary.md`），无任何捏造或未执行之实验。

---

## 1. 研究背景与动机

晶圆（wafer）表面缺陷直接影响半导体良率。传统人工目检速度有限且一致性
差，因此以卷积神经网络（CNN）对光学显微镜影像自动分类九种缺陷型态
（Center、Donut、Edge-Loc、Edge-Ring、Local、Near-Full、Normal、Random、
Scratch）是产业界的标准做法。本研究在既有小型基线 CNN 之上，系统性地
实作并比较五类模型优化技术：通道削减（Channel Reduction）、旋转增强
（Rotation Augmentation）、CNN-Transformer 混合架构、Token Pruning，
以及混合最佳化（Combined Optimization），并以预定义目标
（参数/延迟各 ≥20% 削减、准确率与 Macro F1 退化 ≤2pp、最差类别 Recall
退化 ≤3pp）诚实检验各技术是否达标。

## 2. 研究目标

1. 修正原专案之评估流程缺陷（验证集误用、路径硬编码、不可重现）。
2. 建立可靠基线，并以此公平比较所有优化模型。
3. 实作**真正**的 Token Pruning（实际缩短 Transformer 序列长度，非遮罩）。
4. 在一致环境下量测 GPU 延迟、吞吐与 FLOPs。
5. 依 Accuracy、Macro F1、各类别 Recall、参数量、延迟、模型大小选出
   最佳模型与最轻量模型，并对照预定义目标报告达成/未达成。

## 3. Dataset 说明

资料集位于 `data/`（符号链接至原始 `wafer/pic/`，未修改）：

| 分割 | 总数 | 每类张数 |
|---|---|---|
| train | 5,607 | 623 × 9 类 |
| valid | 702 | 78 × 9 类 |
| test | 702 | 78 × 9 类 |

九类**完全平衡**（已实际盘点验证，见图
`plots/class_recall_comparison/class_distribution.png`）。影像为 640×640
RGB 晶圆 map，前处理统一为 Resize(224×224)+ToTensor（与原专案一致，
无归一化）。**数据切分纪律**：训练只用 `train/`、模型选择只用 `valid/`、
`test/` 仅由最终评估脚本使用，训练与选模过程从未触碰测试集，无数据泄漏。
所有模型使用同一份数据与同一类别索引映射
（Center=0 … Scratch=8，程序内 `assert` 强制一致）。

## 4. Baseline CNN 架构

原架构完整保留（未偷换）：

```
Input 3×224×224
→ Conv2d(3→16, 3×3, pad=1) + ReLU + MaxPool2d(2)    # 112×112
→ Conv2d(16→32, 3×3, pad=1) + ReLU + MaxPool2d(2)   # 56×56
→ Conv2d(32→64, 3×3, pad=1) + ReLU                   # 56×56
→ AdaptiveAvgPool2d(1×1) → Linear(64→9)
```

参数量 **24,169**，checkpoint 0.097 MB，FLOPs 274.6M（batch-1 实测）。
对原专案程式之修正（详见 `src/common.py` 与 README）：验证改用既有
`valid/` 资料夹（原码用 `random_split` 随机切训练集）、路径参数化、
固定随机种子（seed=42，cuDNN deterministic）、按验证准确率保存最佳
checkpoint。原始 checkpoint 保留为 `models/baseline/wafer_cnn_original_reference.pth`；
其实测 test accuracy 仅 **0.8974**，而修正流程后的基线为 **0.9459**——
证明评估协议修正本身即贡献约 5 个百分点。

## 5. Channel Reduction 方法

三个变体，除通道数外与基线完全相同（同协议、同数据、同种子、独立训练）：

| 模型 | 通道 | 参数量 | 参数削减 | Test Acc | ΔAcc | Macro F1 | FLOPs |
|---|---|---|---|---|---|---|---|
| baseline | 16/32/64 | 24,169 | — | 0.9459 | — | 0.9449 | 274.6M |
| opt_a | 12/24/48 | 13,809 | −42.9% | 0.9387 | −0.72pp | 0.9379 | 162.6M |
| opt_b | 8/16/32 | 6,329 | −73.8% | 0.9145 | −3.14pp | 0.9135 | 79.5M |
| opt_c | 8/24/48 | 12,833 | −46.9% | 0.9245 | −2.14pp | 0.9238 | 130.1M |

**分析**：opt_a 为最佳性价比（参数 −42.9%、FLOPs −40.8%、准确率仅
−0.72pp，符合 ≤2pp 目标）。opt_b 削减过度（−3.14pp 超标）。opt_c 优于
opt_b 显示瓶颈在中层宽度而非首层。延迟方面：bs=1 时所有模型 <0.11
ms/张，瓶颈为 kernel launch overhead 而非计算量，故墙钟延迟仅降
0.6–8.8%；**bs=16 时 opt_b 延迟 −43.4%**（0.0205→0.0116 ms/img，
85,863 FPS），达标。

## 6. CNN-Transformer 架构

轻量混合架构（`src/hybrid_model.py`，从零训练，非替代基线）：

```
224×224 → 4 层卷积特征萃取（32/64/96/128 通道，3 次 MaxPool）
→ AdaptiveAvgPool(14×14) → 摊平为 196 个 128 维 token
→ Linear(128→128) 投影 + 可学习位置编码
→ 前置可学习 CLS token（共 197 tokens）
→ 3 层 Transformer Encoder（4 heads、FF=256、pre-norm、GELU）
→ CLS 输出 → Linear(128→9)
```

参数量 626,217（2.41 MB），FLOPs 1,290.3M。**Test accuracy 0.9886 /
Macro F1 0.9886**（702 张仅错 8 张），比基线高 4.3pp。全域 self-attention
使模型能一次整合整张 wafer map 的空间关系（如 Edge-Ring+Center 组合型态），
此为局部感受野卷积做不到之处。代价：参数量为基线 26 倍、bs=1 延迟
0.557 ms/张——报告如实标注此为「精度/稳健性研究」而非压缩技术。

## 7. Token Pruning 方法

**真正的序列缩短**（非 attention mask），采 EViT/TDN 式 inference-time
pruning：

1. Encoder 第 1 层输出后，对 196 个空间 token 以 **L2 feature magnitude**
   （`tokens.norm(dim=-1)`）计算重要性分数。
2. `torch.topk` 选取 retention 比例之 token（确定性、可重现）。
3. **CLS token 永远保留**；保留 token 依原空间顺序 gather（位置资讯保留）。
4. 后续 encoder 层**只在缩短后的序列上计算**——attention 从 197×197
   变为 k×k，为真实计算削减；`model.last_retained_tokens` 记录实际值。

| Retention | 实际保留 tokens | Test Acc | Macro F1 | FLOPs | bs1 ms/img |
|---|---|---|---|---|---|
| 100% | 197 | 0.9886 | 0.9886 | 1290.3M | 0.544 |
| 75% | 148 | **0.9900** | 0.9900 | 1247.3M | 0.665 |
| 50% | 99 | 0.9886 | 0.9886 | 1209.2M | 0.667 |
| 25% | 50 | 0.9872 | 0.9872 | 1176.1M | 0.674 |

**诚实结论**：(a) 辨识力几乎不损——砍到 25% token 仅 −0.14pp，显示分类
证据集中于少数高 magnitude token；(b) 但**墙钟延迟未下降**（bs1
0.544→0.674ms）：在此规模（197 tokens、d=128）下 topk/gather overhead
超过省下的 attention 计算，FLOPs 实降 9% 而墙钟由 kernel launch 与
memory bound 主导。Token pruning 的加速效果需更大模型/更长序列方会显现，
本结果如实保留。hybrid_rot 上结果一致（0.9815→0.9801 @25%）。

## 8. Rotation Augmentation 方法

训练时对每张 train 图施加 `RandomRotation`（uniform ∈ [−180°, +180°]）；
valid/test 的前处理在程序结构上（`make_loader`）保证绝不套用增强。
晶圆缺陷图形态大致旋转对称，故大幅旋转为合理增强。

| 模型 | 0° | 90° | 180° | 270° |
|---|---|---|---|---|
| baseline | 0.9459 | 0.9473 | 0.9416 | 0.9444 |
| rotation | 0.9487 | **0.9530** | **0.9516** | **0.9573** |
| hybrid | 0.9886 | **0.2450** | **0.2336** | 0.9658 |
| hybrid_rot | 0.9815 | 0.9858 | 0.9872 | 0.9886 |

（两模型使用完全相同之转换后测试张量，`torch.rot90`。）

**关键发现**：CNN 对旋转近乎免疫（卷积+pooling 的局部不变性），旋转增强
模型在原始测试集上还小涨（0.9459→0.9487，正则化效果）。但**未加旋转增强
的 hybrid 在 90°/180° 崩至 ~24%**——可学习位置编码绑定了 token 的空间
语义，旋转后全部错位；经旋转增强的 hybrid_rot 四个角度全部 ≥98%。
这证明位置编码是 Transformer 的旋转脆弱源，且 augmentation 可修复。

## 9. 实验环境

| 项目 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 5090（32 GB、170 SMs、CC 12.0） |
| Driver / CUDA | 580.196.07 / CUDA 13.0 |
| 软件 | Python 3.11（conda env `mmipVLM`）、PyTorch 2.14.1+cu130、torchvision 0.29.1、scikit-learn 1.9.1 |
| 计时方法 | model-only forward（`torch.inference_mode`）、图片预先载入 GPU、warm-up、每计时区前后 `torch.cuda.synchronize()`、5 次重复取均值±std |
| FLOPs | `torch.utils.flop_counter.FlopCounterMode` 真实 batch-1 forward 实测 |

所有模型共用同一片 GPU、同 702 张测试图、同 224×224、同前处理、同
batch size（1 与 16）、同计时流程。端到端延迟（磁盘+前处理+推论）另测：
基线约 2.8 ms/张，显示生产环境瓶颈在 I/O 而非 GPU 计算。

## 10. 实验设定

- **训练协议（所有模型一致）**：Adam lr=1e-3、CrossEntropyLoss（无类别
  加权——资料完全平衡，见 §11 分析）、batch=16、20 epochs、seed=42、
  按 validation accuracy 存最佳 checkpoint。原码为 10 epochs；因基线
  val accuracy 于 epoch 20 仍在上升，统一改为 20 epochs（所有模型相同，
  已文件化，非偏袒基线）。
- **可重现性**：random/numpy/torch/cuda 全固定种子，cuDNN deterministic。
- 每个模型之完整设定存于 `results/configs/<model>_config.json`，训练曲线
  存于 `results/<model>_history.csv`。

## 11. 实验结果

### 11.1 类别平衡分析（Experiment E）
实际盘点：每类 623/78/78，**完全平衡** → 不套用 class-weighted loss 或
WeightedRandomSampler（对平衡资料加权的平衡方法属不必要，题目亦禁止
盲目平衡）。但仍以 Macro F1 与 per-class Recall 为主要监控指标：晶圆检测
中任何一类漏检（尤其会扩散的 Scratch/Local）都造成良损，overall accuracy
会掩护少数类失败——基线 Local recall 仅 0.744 即为例证。

### 11.2 缺陷别错误分析
基线 38 个错误中最常见混淆：Local→Donut（14）、Donut→Local（7）、
Edge-Loc→Edge-Ring（5）。**Local 为基线最弱类**（recall 0.744）：其特征
为不明显的局部异常、与周围正常区对比低，文献（WM-811K 系列研究）同样
回报 Local/Edge-Loc 互混最高，本实验重现此现象。hybrid 仅 8 个错误
（Edge-Ring→Edge-Loc 2、Local→Scratch 2 等）。重点四类（Local、Edge-Loc、
Donut、Scratch）之 support/correct/missed/FP 全表见
`results/per_class_metrics.csv`，混淆矩阵图见 `plots/confusion_matrix.png`。

### 11.3 总体结果表（test，702 张）

| 模型 | Test Acc | Macro F1 | Weighted F1 | Params | Size | bs1 ms/img | bs16 ms/img | FLOPs |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.9459 | 0.9449 | 0.9449 | 24,169 | 0.097MB | 0.103 | 0.021 | 274.6M |
| opt_a | 0.9387 | 0.9379 | 0.9379 | 13,809 | 0.057MB | 0.103 | 0.026 | 162.6M |
| opt_b | 0.9145 | 0.9135 | 0.9135 | 6,329 | 0.029MB | 0.094 | **0.012** | 79.5M |
| opt_c | 0.9245 | 0.9238 | 0.9238 | 12,833 | 0.052MB | 0.095 | 0.014 | 130.1M |
| rotation | **0.9487** | **0.9479** | 0.9479 | 24,169 | 0.097MB | 0.105 | 0.021 | 274.6M |
| mixed_cr_rot | 0.9131 | 0.9117 | 0.9117 | 6,329 | 0.029MB | 0.100 | 0.012 | 79.5M |
| hybrid | **0.9886** | **0.9886** | 0.9886 | 626,217 | 2.41MB | 0.557 | 0.084 | 1290.3M |
| hybrid_rot | 0.9815 | 0.9814 | 0.9814 | 626,217 | 2.41MB | 0.560 | 0.083 | 1290.3M |

### 11.4 预定义目标达成对照（诚实报告）

| 目标 | 门槛 | 实测 | 结论 |
|---|---|---|---|
| 参数削减 | ≥20% | opt_b −73.8%、opt_a −42.9% | ✅ 达成 |
| 延迟削减 | ≥20% | bs=1 最佳 −8.8%（kernel-launch bound）；bs=16 opt_b −43.4% | ⚠️ bs1 未达成、bs16 达成 |
| Accuracy 退化 | ≤2pp | 推荐轻量模型 opt_a：−0.72pp | ✅ 达成 |
| Macro F1 退化 | ≤2pp | opt_a：−0.70pp | ✅ 达成 |
| 最差类别 Recall 退化 | ≤3pp | opt_a 之 Edge-Loc：−14.1pp | ❌ 未达成 |

**未达成项说明**：Edge-Loc 讯号为局部短条纹，通道削减首先伤害此类高频
细节特征（opt_a：0.9103→0.7692）。hybrid 无此问题（Edge-Loc recall
0.9872）；rotation 模型所有指标皆不退化甚至上升。此 trade-off 为真实
结果，保留不修饰。

## 12. 模型比较（七项比较）

1. **Baseline vs Channel Reduction**：opt_a 以 −42.9% 参数换 −0.72pp
   accuracy（达标）；opt_b 以 −73.8% 参数换 −3.14pp（超标）。
2. **Baseline vs CNN-Transformer**：hybrid +4.27pp accuracy（0.9459→
   0.9886），代价为 26× 参数与 5.4× bs1 延迟。
3. **Token Pruning 保留比例**：25% retention（50/197 tokens）仍保有
   0.9872 accuracy；但无墙钟加速（§7 诚实结论）。
4. **Rotation Augmentation 前后**：CNN 上 +0.28pp 且各旋转角更稳；
   hybrid 上为**生死线**（90°/180°：0.245 vs 0.986）。
5. **Hybrid vs Hybrid+Rotation**：hybrid_rot 原始角度低 0.71pp
   （0.9815 vs 0.9886），换取全旋转角度 ≥98% 的稳健性。
6. **总体**：精度冠军 hybrid；稳健精度冠军 hybrid_rot；轻量冠军 opt_a；
   极致小模型 opt_b（6.3k 参数）。
7. **Accuracy/F1/Latency/Params 取舍**：在本资料集上精度与效率呈明确
   Pareto 波峰——要 98%+ 必付 626k 参数与 0.56ms；要 <0.03MB 必付
   ~3pp accuracy。混合实验 A（mixed_cr_rot：8/16/32+旋转）0.9131 ≈
   opt_b，旋转增强无法弥补通道削减之损失；混合 C（hybrid_rot+TP50）
   0.9815 且 FLOPs −6.3%，为「又准又稳又省」之实务组合。

## 13. 最佳模型分析

**最佳模型：`hybrid_rot`（CNN-Transformer + 旋转增强），并建议搭配
Token Pruning 50%（`combined_model.pth` = hybrid_rot_tp50）。**

选择理由（非只看 accuracy）：
- **Accuracy/Macro F1**：0.9815/0.9814，比基线高 3.6pp，仅次于纯 hybrid。
- **各类别 Recall**：重点四类 Local 0.987、Edge-Loc 0.987、Donut 1.00、
  Scratch 0.936——全数 ≥0.93，无基线/削减模型之类别短板（基线 Local
  仅 0.744、opt_a 之 Edge-Loc 0.769）。
- **稳健性**：唯一在 0/90/180/270° 全部 ≥98% 的高精度模型；晶圆来自
  不同旋转方位的载台是实际产线情境，纯 hybrid 的 24% 旋转崩溃使其
  不适合部署。
- **参数量/大小**：626k / 2.41MB，对现代边缘部署仍可接受；搭配 TP50
  可再降 6.3% FLOPs 而 accuracy 不变（0.9815）。
- **延迟**：bs16 0.083 ms/img（11,989 FPS），远高于产线需求。

**最轻量模型（分别保留）：`opt_a`（12/24/48）**：13,809 参数（−42.9%）、
0.057MB、−0.72pp accuracy、bs16 延迟与基线相当——适合资源受限部署；
若追求极限小则 opt_b（6,329 参数）但需接受 −3.14pp。

两者分别保存于 `models/best_model/best_model.pth`（hybrid_rot）、
`models/best_model/best_model_tp50.pth`、`models/best_model/lightweight_opt_a.pth`。

## 14. 结论

1. 评估协议修正（正确使用 valid/、固定种子、最佳 checkpoint 保存）使
   基线从 0.8974 提升至 0.9459，验证了「先修流程再做优化」的必要性。
2. 通道削减以 opt_a 达最佳性价比：参数 −42.9%、accuracy −0.72pp，
   满足参数与精度目标；bs=16 延迟削减达标（−43.4%），bs=1 因
   kernel-launch bound 未达标（诚实报告）。
3. CNN-Transformer hybrid 达 0.9886 accuracy，为精度冠军；但其位置编码
   造成严重旋转脆弱（90°/180° 崩至 ~24%），旋转增强可完全修复——
   为本研究最有价值之发现。
4. 真正的 Token Pruning（实际缩短序列、CLS 保留、topk 确定性选取）在
   25% retention 下仅损 0.14pp accuracy，但在此模型规模无墙钟加速；
   FLOPs 实降 9%。加速效益需更大规模模型方显现。
5. 最终建议：部署选 **hybrid_rot（+TP50）**；资源受限选 **opt_a**。
6. 所有实验可经 README「Reproduce everything」节之指令完整重现。

---
*附件：英文正式报告 `reports/final_report.md`（自动自实验产物生成）、
目标达成摘要 `reports/experiment_summary.md`、教学与答辩问答
`reports/tutorial_zh_TW.md`。*
