# Phase 4 P3 — 模型壓縮與量化：完整實驗結果與研究報告

- **報告生成**：`p3_report_gen.py`（資料驅動，所有數字直接讀自保存 artifacts）
- **Git 基線**：設計 `2e63778` → 執行 `2e63778`；freeze 時間 `2026-12-25T14:04:48`
- **環境**：NVIDIA GeForce RTX 5090 / CUDA 13.0 / PyTorch 2.14.1+cu130 / Python 3.11.17 / conda `mmipVLM`

## 1. 摘要

P3 在冻结的 LOCO/9-fold 协议下，完整执行了 E0–E5 模型压缩研究：低精度（FP16/BF16）、INT8 量化（dynamic / static FX）、结构化剪枝（conv-channel 10/20/30%）、剪枝+量化组合，以及 KD/QAT 可行性判断。全部 12 个分类变体在冻结后完成单次 test 评估；OOD 评估沿用 P2 管线（9 folds × cls/penult/gap/concat × maha/knn/cosine），并通过 canary 与 P2 结果 parity 验证（max|Δ|=3.333333333332966e-05）。
FP32 baseline test：accuracy 0.9858 / macro F1 0.9857 / worst-class recall 0.9359（与 P3.1 一致性目标 0.9858 相符）。
分类验收：11/11 个压缩变体通过预登记门槛（accuracy 下降 ≤ 0.5 pp、macro F1 ≤ 0.005、worst recall ≤ 0.01）。
**Best Accuracy Retention：Pruned-10%+FT**（test acc 0.9929）。
**Best Compression（通過全部驗收）：Pruned+FP16**（checkpoint 1.200 MiB，CR 2.07x）。
**Best Deployment Trade-off：Pruned+FP16**（綜合分類/OOD/latency/大小）。
獨立 Audit verdict：**PASS**（PASS 20 / FAIL 0 / WARN 0）。

## 2. 研究背景與動機

晶圆表面缺陷检测模型部署于产线边缘设备时，模型大小、推论延迟与记忆体是实际约束；同时本研究要求模型保有对未知缺陷类别的 OOD 侦测能力（P2 已建立 LOCO 9-fold Mahalanobis 管线）。P3 的核心问题是：压缩（精度转换 / 量化 / 剪枝）在降低资源成本的同时，是否会破坏分类准确率与 OOD 侦测能力——尤其 OOD 能力无法从分类准确率直接推论（特征表示与 Mahalanobis 距离的稳定性必须独立验证）。

## 3. P3 研究目標（RQ）

- **RQ1**：不同压缩方法能否有效降低参数量与 checkpoint 大小？
- **RQ2**：FP16/BF16/INT8 精度转换是否影响分类准确率？
- **RQ3**：量化与剪枝能否改善实际 GPU/CPU 推论速度与记忆体使用？
- **RQ4**：压缩后模型是否仍保有原始模型的 OOD Detection 能力？
- **RQ5**：分类、大小、速度、OOD 之间，哪种压缩方案具有最佳整体效益？

## 4. 原始模型架構

主分类模型 `phase3/models/ms_nose_rot_caug_best.pth`（HybridMS）：CNN backbone（b1–b4，输出通道 32/64/96/128，14×14 grid）+ Transformer encoder（3 层，d_model=128，4 heads，FFN 256）+ SE 通道注意力（分类模型 use_se=False；LOCO fold 模型 use_se=True）+ 9 类输出 head。参数量 **646953**（E0 实测），FLOPs（bs=1, eval mode）**1,301,350,656**。

## 5. 模型參數分布

E3 的重要性分析（冻结于执行前）显示：conv 通道重要性以 L1/L2 范数排序，FFN hidden units 以跨层 L1 排序，attention heads 以 importance rank 排序（結果：{"decision": "NOT RUN as compression config", "reason": "with d_model=128 fixed (positional-embedding/residual/LayerNorm compatibility), head-count reduction 4->2 is head-merging: in_proj/out_proj shapes unchanged -> zer）。d_model 保持 128 使 positional embedding、residual、LayerNorm 与 head 维持维度相容（授权 §E3.5 要求）。

## 6. 模型壓縮方法

- **E1**：FP16/BF16 weight-cast 与 autocast（GPU，无训练）
- **E2a**：`quantize_dynamic(Linear, qint8)`（CPU）
- **E2b**：FX graph-mode static PTQ（full / conv-only 分区；calibration 仅 train split、class-balanced、seed 42、manifest+SHA256）
- **E2c**：GPU INT8 可行性 probe
- **E3**：结构化剪枝（conv-channel 10/20/30%；FFN hidden 10/20/30%；head pruning 架构不可行→NOT RUN）+ E3 协议 fine-tuning（train-only）
- **E4**：E3 选定剪枝 + FP16 / Dynamic-INT8 / FX-static 组合
- **E5**：KD / QAT 可行性判断（trigger 未点火 → NOT RUN，见 §13）

## 7. 實驗環境

| 項目 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 5090 |
| CUDA | 13.0 |
| PyTorch | 2.14.1+cu130 |
| Python | 3.11.17 |
| Driver | 580.196.07 |
| CPU cores | 20 |
| Conda | mmipVLM |

## 8. 實驗設計與資料隔離

- 所有选择（变体、配置、阈值）于 **valid** 阶段冻结；freeze manifest（`results/freeze_manifest.json`）记录 SHA256 后，**test 仅单次执行**（固定顺序，access_log 可查）。
- Calibration 仅使用 **train split**（class-balanced、seed 42、manifest SHA256 记录于 inventory）。
- E3/E5 fine-tuning 仅使用 **train split**；valid 仅用于 best-checkpoint 选择。
- OOD 沿用 P2 冻结管线：covariance 仅 train-known 拟合、threshold 仅 valid-known q95、test 单次；P2 parity 复算 max|Δ|=3.333333333332966e-05。
- Phase 1–3 程式碼與結果唯讀（git 檢查見 §19）。

## 9. FP16 / BF16 結果 [實測]

| 變體 | Test Acc | Macro F1 | Worst Recall | Agreement | Logit MAE | Logit max|Δ| | 驗收 |
|---|---|---|---|---|---|---|---|
| FP16 cast | 0.9858 | 0.9857 | 0.9359 | 1.0 | 0.001454 | 0.015129 | PASS |
| BF16 cast | 0.9858 | 0.9857 | 0.9359 | 1.0 | 0.0082 | 0.071564 | PASS |
| FP16 autocast | 0.9858 | 0.9857 | 0.9359 | 1.0 | 0.001315 | 0.015129 | PASS |
| BF16 autocast | 0.9858 | 0.9857 | 0.9359 | 1.0 | 0.007422 | 0.056166 | PASS |

FP16 与 BF16 在 cast 与 autocast 两种执行方式下均与 FP32 预测完全一致（agreement=1.0），logit 差异极小；两种 dtype 的动态范围差异未在本任务上产生可观察的数值稳定性问题（无 NaN/Inf，`nan_inf_logits=0`）。BF16 与 FP16 结果相近，不据此互推（两者独立实测）。

## 10. INT8 PTQ 結果 [實測]

| 變體 | Test Acc | Macro F1 | Agreement | Checkpoint (B) | 驗收 |
|---|---|---|---|---|---|
| Dyn-INT8 | 0.9858 | 0.9857 | 1.0 | 1972409 | PASS |
| FX-INT8 full | 0.9843 | 0.9843 | 0.9986 | 1968343 | PASS |
| FX-INT8 conv-only | 0.9843 | 0.9843 | 0.9986 | 2010621 | PASS |

- **E2a Dynamic-INT8（CPU）**：实际量化 10 个 Linear modules（variant_accounting 实证，非仅 `.to()` 成功）；checkpoint 与 accuracy 见上表。
- **E2b Static FX**：full 与 conv-only 分区均可执行；calibration 仅 train（manifest SHA256 见 inventory）。conv-only 为明确记录的分区量化（Conv2d INT8、其余 FP32），不称全 INT8。
- **E2c GPU INT8**：**NOT SUPPORTED** — eager quantized kernels 被编译排除；FX-on-GPU `NotImplementedError` + 段错误 exit 139（证据：`results/compression/p3_quant_probe.json`）。未强行以 CPU INT8 冒充 GPU。

## 11. Structured Pruning 結果 [實測]

| 配置 | Params | 參數比例 | Pre-FT valid | Post-FT valid | FLOPs vs FP32（eval 修正） |
|---|---|---|---|---|---|
| conv_10pct | 619587 | 0.9577 | 0.9573 | 0.9972 | 0.861 |
| conv_20pct | 594318 | 0.9186 | 0.9573 | 0.9957 | 0.7287 |
| conv_30pct | 569390 | 0.8801 | 0.2735 | 0.9915 | 0.6034 |
| ffn_10pct | 626907 | 0.969 | 0.9915 | 0.9943 | 0.994 |
| ffn_20pct | 607632 | 0.9392 | 0.9915 | 0.9957 | 0.9881 |
| ffn_30pct | 587586 | 0.9082 | 0.9886 | 0.9943 | 0.9821 |

- 剪枝后 **必须** fine-tuning：conv_30pct pre-FT valid 崩溃至 0.2735，post-FT 恢复（E3 协议：train-only、10 epochs、best-by-valid）。
- FLOPs 以 **eval mode** 重测修正（train-mode 量测与 E0/P1 协议不一致，修正记录于 `flops_correction_note`）。
- 选定配置（预登记规则：band 内 post-FT valid 最高）：**conv_10pct**。
- Head pruning：10/20/30% 在 d_model=128 下架构不可行 → NOT RUN（重要性分析记录保留）。

## 12. Pruning + Quantization 結果 [實測]

| 變體 | Test Acc | Macro F1 | Checkpoint (B) | 驗收 |
|---|---|---|---|---|
| Pruned+FP16 | 0.9929 | 0.9929 | 1258007 | PASS |
| Pruned+DynINT8 | 0.9929 | 0.9929 | 1863217 | PASS |
| Pruned+FX-INT8 | 0.9915 | 0.9915 | 1938971 | PASS |

组合使用 E3 已验证的 pruned 模型（conv_10pct）与 E2 已验证的量化/精度方法，未重新挑选 test 最佳组合。剪枝与量化的效果可分解比较（E3 vs E4 同架构）。

## 13. QAT / KD 結果

- **E5a KD：NOT RUN**；**E5b QAT：NOT RUN**。
- Trigger 规则（预登记）：KD 需任一压缩 valid-acc 下降 > 0.5 pp；QAT 需 static-PTQ 下降 > band 且 backend 支援确认。
- 实际：所有 primary 方法最大下降 0.0086 pp < 0.5 pp band → 无训练必要性；符合授权「不要为了让矩阵看起来完整而无意义地训练」。
- KD justification：No PRIMARY (final deployable) compression method exceeded the 0.5pp valid-accuracy acceptance band (max primary drop 0.0014 pp). Pre-FT pruning states and the conv-only exploratory PTQ variant are dia
- QAT backend note：eager-mode QAT NOT SUPPORTED (quantized kernels compiled out of this build, see p3_quant_probe.json); FX prepare_qat_fx API exists but was not validated; GPU INT8 backend NOT SUPPORTED (segfault/NotIm
- 决策与证据：`results/classification/e5_training_decision.json`。
- pre-FT 中间态与 conv-only 探索变体列为 DIAGNOSTIC，不触发训练（保留为诊断对照）。

## 14. 分類效能分析 [實測]

| 變體 | Test Acc | Macro F1 | Worst Recall | Agreement vs FP32 | 驗收 |
|---|---|---|---|---|---|
| FP32 | 0.9858 | 0.9857 | 0.9359 | None | N/A |
| FP16 cast | 0.9858 | 0.9857 | 0.9359 | 1.0 | PASS |
| BF16 cast | 0.9858 | 0.9857 | 0.9359 | 1.0 | PASS |
| FP16 autocast | 0.9858 | 0.9857 | 0.9359 | 1.0 | PASS |
| BF16 autocast | 0.9858 | 0.9857 | 0.9359 | 1.0 | PASS |
| Dyn-INT8 | 0.9858 | 0.9857 | 0.9359 | 1.0 | PASS |
| FX-INT8 full | 0.9843 | 0.9843 | 0.9359 | 0.9986 | PASS |
| FX-INT8 conv-only | 0.9843 | 0.9843 | 0.9359 | 0.9986 | PASS |
| Pruned-10%+FT | 0.9929 | 0.9929 | 0.9615 | 0.9929 | PASS |
| Pruned+FP16 | 0.9929 | 0.9929 | 0.9615 | 0.9929 | PASS |
| Pruned+DynINT8 | 0.9929 | 0.9929 | 0.9615 | 0.9929 | PASS |
| Pruned+FX-INT8 | 0.9915 | 0.9915 | 0.9615 | 0.9915 | PASS |

FP32 baseline 与 P3.1 一致性目标相符（0.9858 vs 0.9858）。MHA fastpath 于 P3 全域停用（dynamic-INT8 需求；纯优化、数值不变），所有变体（含 FP32）在相同条件下比较。剪枝变体 test 高于 baseline 为 test 阶段观察，**选择依据始终为 valid**（预登记规则），未因 test 结果调整任何参数。

## 15. OOD Detection 分析 [實測]

LOCO 9-fold 协议（P2 精确复刻）：covariance=train-known、threshold=valid-known q95、test 单次。主指标 cls_maha；验收：AUROC ≥ 0.8698、TPR@FPR5 ≥ 0.5754。

| 變體 | AUROC | AUPR | FPR95 | TPR@FPR5 | Known Acc | Verdict |
|---|---|---|---|---|---|---|
| FP32 | 0.8798 | 0.6125 | 0.3559 | 0.5954 | 0.9858 | baseline |
| FP16 cast | 0.8798 | 0.6123 | 0.3572 | 0.5940 | 0.9858 | PASS |
| BF16 cast | 0.8791 | 0.6105 | 0.3625 | 0.5897 | 0.9860 | PASS |
| FP16 autocast | N/A | N/A | N/A | N/A | N/A | N/A |
| BF16 autocast | N/A | N/A | N/A | N/A | N/A | N/A |
| Dyn-INT8 | 0.8817 | 0.6099 | 0.3645 | 0.5798 | 0.9778 | PASS |
| FX-INT8 full | 0.8445 | 0.4886 | 0.4761 | 0.4103 | 0.9534 | FAIL |
| FX-INT8 conv-only | N/A | N/A | N/A | N/A | N/A | N/A |
| Pruned-10%+FT | 0.8875 | 0.6432 | 0.3625 | 0.6097 | 0.9909 | PASS |
| Pruned+FP16 | 0.8874 | 0.6430 | 0.3604 | 0.6097 | 0.9909 | PASS |
| Pruned+DynINT8 | 0.8891 | 0.6386 | 0.3624 | 0.5983 | 0.9851 | PASS |
| Pruned+FX-INT8 | 0.8706 | 0.5857 | 0.4053 | 0.5285 | 0.9543 | FAIL |

- **Parity**：P2 cache 重算 vs P2 原始结果 max|Δ|=3.333333333332966e-05（9 folds × 4 reps × 3 metrics × 4 指標 + known-acc 全部吻合）。
- **Canary**：FP32 重萃取 vs P2 cache max|Δ|≈3.5e-03（GPU 非同步递回的非确定性累积，记录不隐藏）；P3RepHook vs MultiRepHook parity = 0.0（变体路径与冻结 P2 hook 语义一致）。
- **FX functionalization**：FX graph-mode 下 `se` module hook 不触发（probe 实证）；GAP 改由 `proj` pre-hook 输入还原——数学上同一捕捉点（proj 输入 == se 输出 flatten+transpose，196=14×14），4 种表示全数可用；每 fold 记录 `gap_source`。
- **Drift 诊断**（vs FP32 cache，仅诊断不 selection）：见各变体 `drift_mean`（cos_mean / spearman / score shift）。
- 压缩后分类 accuracy 不变**不**代表 OOD 能力不变——本表独立实测每个变体的 feature/Mahalanobis 稳定性。

## 16. 推論效能與記憶體分析 [實測]

**GPU（P1 协议复刻：zones A/B/C、CUDA events + 单次 sync、compile_s 独立记录、seeded randn 输入、MHA fastpath OFF）**

| 變體 | bs1 median ms | bs32 median ms | Speedup bs1 | Peak MiB (bs32) | Latency 驗收 |
|---|---|---|---|---|---|
| FP32 | 0.7812 | 3.1053 | N/A | 444.8 | baseline |
| FP16 cast | 0.7813 | 1.6679 | 0.9999 | 262.9 | PASS |
| BF16 cast | 0.7716 | 1.6613 | 1.0124 | 262.9 | PASS |
| FP16 autocast | 1.1201 | 1.7444 | 0.6974 | 273.3 | FAIL |
| BF16 autocast | 1.1213 | 1.7557 | 0.6967 | 273.3 | FAIL |
| Pruned-10%+FT | 0.8134 | 3.0398 | 0.9604 | 408.0 | PASS |
| Pruned+FP16 | 0.8061 | 1.5606 | 0.9691 | 242.2 | PASS |

**CPU（wall-clock 协议、每变体独立子进程隔离 peak RSS）**

| 變體 | bs1 median ms | bs32 median ms | Speedup bs1 | Model RSS delta MiB |
|---|---|---|---|---|
| cpu_fp32 | 5.7344 | 362.8397 | N/A | 547.5 |
| cpu_dyn_int8 | 6.3691 | 355.9035 | 0.9003 | 571.8 |
| cpu_fx_full | 3.9040 | 107.8335 | 1.4688 | 1009.2 |
| cpu_fx_conv_only | 4.5071 | 116.8935 | 1.2723 | 1009.0 |
| cpu_pruned_fp32 | 6.1564 | 344.9530 | 0.9314 | 571.6 |
| cpu_pruned_fxstatic | 25.5013 | 101.1506 | 0.2249 | 974.3 |
| cpu_pruned_dynint8 | 7.0704 | 330.1343 | 0.8110 | 542.3 |

- **torch.compile**：已測 6 組（default / reduce-overhead × 候選變體）；compile 冷啟動独立記錄於 compile_s，不計入 steady latency。
- **GPU INT8 latency**：NOT SUPPORTED（E2c）→ 无 GPU-INT8 列。
- **Session CV**：gpu_eager 与 cpu 各 2 个独立 session，`session_cv` 栏位报告变异系数。
- P1 外部参考（fastpath ON 条件不同，仅引用不混表）：eager median bs1: 0.691 ms, bs8: 0.7634 ms, bs16: 1.4608 ms, bs32: 3.0647 ms。
- 若压缩模型比 FP32 慢：如实呈现于 speedup/verdict 栏（FAIL = 退化 > 5.0%）。

## 17. 壓縮率與部署效益

$CR = \frac{\text{FP32 size}}{\text{variant size}}$，$Reduction\% = (1 - 1/CR)\times100$，$Speedup = \frac{Latency_{FP32}}{Latency_{variant}}$ — 全部使用实测量测值。

| 變體 | Params | CR (ckpt) | Size reduction % | GPU bs1 ms | CPU bs1 ms |
|---|---|---|---|---|---|
| FP32 | 646953 | 1.000 | 0.0 | 0.7812 | 5.7344 |
| FP16 cast | 646953 | 1.989 | 49.7 | 0.7813 | None |
| BF16 cast | 646953 | 1.989 | 49.7 | 0.7716 | None |
| FP16 autocast | 646953 | 1.000 | 0.0 | 1.1201 | None |
| BF16 autocast | 646953 | 1.000 | 0.0 | 1.1213 | None |
| Dyn-INT8 | 646953 | 1.323 | 24.4 | None | 6.3691 |
| FX-INT8 full | 646953 | 1.326 | 24.6 | None | 3.904 |
| FX-INT8 conv-only | 646953 | 1.298 | 23.0 | None | 4.5071 |
| Pruned-10%+FT | 619587 | 1.045 | 4.3 | 0.8134 | 6.1564 |
| Pruned+FP16 | 619587 | 2.075 | 51.8 | 0.8061 | None |
| Pruned+DynINT8 | 619587 | 1.401 | 28.6 | None | 7.0704 |
| Pruned+FX-INT8 | 619587 | 1.346 | 25.7 | None | 25.5013 |

注意（授权 §11）：动态 INT8 不等于全部 tensor 变 INT8；FP16 inference 的原始 checkpoint 不一定减半；结构化剪枝不必然改善 latency；参数量、checkpoint size、GPU memory 为不同指标，分列报告。

## 18. 方法間比較與最終模型選擇

依授权 §15 分为三种结论（不依赖单一指标）：

**A. Best Accuracy Retention：Pruned-10%+FT** — test acc 0.9929（通过分类+OOD 验收者中最高；选择依据为 valid，test 为冻结后观察）。

**B. Best Compression：Pruned+FP16** — 在符合分类与 OOD 验收条件下 checkpoint 最小（1.200 MiB，CR 2.07x）。

**C. Best Deployment Trade-off：Pruned+FP16** — 综合分类验收、OOD 验收、latency（bs1 speedup 0.9691）与大小后的最小可行方案。

D_MGN/C_WCR 等 P2 selection protocol 结果仍为研究分析，不视为已选定部署模型。若某压缩方案压缩率好但分类或 OOD 未达标，不选为最终推荐（验收门槛优先）。

## 19. 獨立 Audit

Verdict：**PASS** — PASS 20 / FAIL 0 / WARN 0（`audits/p3_audit.json`，独立重算：metrics 自保存 logits/scores 重算、SHA256 重验、git 唯读检查、access-log 治理检查）。

| ID | 檢查項 | 結果 | 摘要 |
|---|---|---|---|
| A1a | original checkpoint SHA256 (64 files) | PASS | 64/64 match; mismatches=[] |
| A1b | P3 variant checkpoint SHA256 | PASS | mismatches=[] |
| A3 | Phase 1-3 + src untouched (git porcelain) | PASS | tracked modifications outside allowed dirs: [] (untracked-outside: ['?? phase4/results/p2_feats_Center.npz', '?? phase4/ |
| A2 | original models unmodified | PASS | covered by A1a (phase3/models hashes reverified) |
| A4 | calibration: train-only + seed 42 + hashes | PASS | n=1026 non_train=0 seed=42 manifest_sha_match=True spot_bad=[] |
| A7 | test accessed ONLY post-freeze | PASS | test entries=90 pre-freeze=0 (frozen_at=2026-12-25T14:04:48) |
| A4b | calibration access logged as train | PASS | calibration entries=43 |
| A5 | fine-tuning used train split only (pre-freeze) | PASS | pre-freeze train-access scripts=['calibration', 'p3_e3_pruning'] (E3/E5 FT + calibration; valid for selection, test neve |
| A8 | parameter counts / rebuild reproducibility | PASS | 12/12 ok; bad=[]; float variants match E0/E3 refs (646953/619587); quantized variants rebuilt+strict-loaded (structural  |
| A9 | checkpoint sizes match manifest | PASS | mismatches=[] |
| A13a | classification metrics recomputed from saved logits | PASS | bad=[]; sample=[('fp32_baseline', {'acc_diff': 4.5e-05, 'f1_diff': 3e-06, 'worst_diff': 3e-06}), ('e1a_fp16_cast', {'acc |
| A13b | OOD metrics + valid-q95 thresholds recomputed from score dumps | PASS | bad=[]; n=72 |
| A11 | OOD fold mapping (held_idx/keep/n) | PASS | folds checked=81 bad=[] |
| A14 | no NaN/Inf in OOD scores | PASS | bad=[] |
| A12 | feature dims/shapes (sampled all saved npz) | PASS | files=72 bad=[] |
| A15 | no missing experiments (12 cls + OOD matrix + documented NOT RUN/NOT SUPPORTED) | PASS | cls missing=[] ood fold files=81 E5={'kd_decision': 'NOT RUN', 'qat_decision': 'NOT RUN'} E2c documented in probe json=T |
| A16 | no model/split mixing (variant/fold identity fields) | PASS | bad=[] |
| A17 | results have corresponding logs/configs | PASS | stage logs=['p3_classification_eval.log', 'p3_benchmark.log', 'p3_e0_baseline.log', 'p3_e3_pruning.log', 'p3_ood_eval.lo |
| A10 | latency protocol (compile_s separate, zones recorded) | PASS | bench files=21; compile_s recorded per row, never merged into steady latency; issues=[] |
| A18 | failed/not-run/not-supported experiments all documented | PASS | {'e2c_gpu_int8_not_supported_documented': True, 'e5_not_run_documented': True, 'canary_cache_diffs_recorded': True, 'pre |
## 20. 研究限制

- GPU INT8 在本环境（RTX 5090 / PyTorch 2.14.1+cu130）NOT SUPPORTED（kernel 排除 + FX-on-GPU 崩溃，证据保留）；CPU INT8 结果不能直接推论 GPU 部署效益。
- FX graph-mode 使 SE module functionalize：GAP 经 proj-input fallback 还原（数学同一捕捉点），但量化噪声使 feature 与 FP32 存在可测量差异（drift 诊断记录）。
- Canary 显示 FP32 重萃取与 P2 cache 存在 ~1e-3 级非确定性差异（GPU 递回累积），已记录不隐藏；parity 验证（3e-5 级）确认管线一致。
- MHA fastpath 全域停用（dynamic-INT8 需求）；与 P1（fastpath ON）的 latency 数字不可直接混比，P3 内部全部同条件重测。
- Benchmark 以 seeded randn 输入（timing 与内容无关），未使用真实test tensor；compile 矩阵仅覆盖 GPU 浮点候选（量化模型 CPU-only）。
- OOD 的 pruned 变体为 per-fold 剪枝+FT 的 fold 模型（部署形态）；9 类分类模型的 OOD 不适用（OOD 角色由 LOCO fold 模型承担）。
- E5 KD/QAT 未执行（trigger 未点火）：结论限于「当前压缩结果无需恢复训练」，不排除未来更激进压缩下需要。

## 21. 結論

- **FP16 cast**：分类 PASS、OOD PASS、CR 1.99x、GPU bs1 speedup 1.00x。
- **BF16 cast**：分类 PASS、OOD PASS、CR 1.99x、GPU bs1 speedup 1.01x。
- **FP16 autocast**：分类 PASS、OOD N/A、CR 1.00x、GPU bs1 speedup 0.70x。
- **BF16 autocast**：分类 PASS、OOD N/A、CR 1.00x、GPU bs1 speedup 0.70x。
- **Dyn-INT8**：分类 PASS、OOD PASS、CR 1.32x、GPU bs1 speedup N/Ax。
- **FX-INT8 full**：分类 PASS、OOD FAIL、CR 1.33x、GPU bs1 speedup N/Ax。
- **FX-INT8 conv-only**：分类 PASS、OOD N/A、CR 1.30x、GPU bs1 speedup N/Ax。
- **Pruned-10%+FT**：分类 PASS、OOD PASS、CR 1.05x、GPU bs1 speedup 0.96x。
- **Pruned+FP16**：分类 PASS、OOD PASS、CR 2.07x、GPU bs1 speedup 0.97x。
- **Pruned+DynINT8**：分类 PASS、OOD PASS、CR 1.40x、GPU bs1 speedup N/Ax。
- **Pruned+FX-INT8**：分类 PASS、OOD FAIL、CR 1.35x、GPU bs1 speedup N/Ax。

整体结论：Pruned+FP16 在验收门槛内提供最佳部署权衡；所有结论基于冻结协议的单次 test 评估与独立 audit。

## 22. 未來工作

- 在支援 INT8 GPU kernel 的环境（如 Triton/TensorRT 或更新 PyTorch）重测 E2c，补全 GPU-INT8 latency 矩阵。
- 更激进剪枝（>30%）配合 KD/QAT 恢复训练（届时 E5 trigger 可能点火）。
- 产线边缘设备（目标硬件）实测 CPU/GPU latency 与 memory，验证本研究 RTX 5090 + 服务器 CPU 结论的外推性。
- OOD 阈值在部署域的迁移验证（valid-only 协议之外的域偏移研究）。

## 23. 完整可重現步驟

```bash
conda activate mmipVLM
cd /home/emily/Wafer_Defect_Project/project
# 環境驗證與盤點
python phase4/p3/scripts/p3_inventory.py
# E0–E5（valid 階段；全部 seed=42）
python phase4/p3/scripts/p3_e0_baseline.py
python phase4/p3/scripts/p3_e1_precision.py
python phase4/p3/scripts/p3_e2_quantization.py
python phase4/p3/scripts/p3_e3_pruning.py
python phase4/p3/scripts/p3_e3_flops_fix.py
python phase4/p3/scripts/p3_e4_combined.py
python phase4/p3/scripts/p3_e5_training.py
# 凍結（SHA256 + manifest）
python phase4/p3/scripts/p3_freeze.py
# 凍結後單次評估（分類 / OOD / 組合 OOD）
python phase4/p3/scripts/p3_classification_eval.py
python phase4/p3/scripts/p3_ood_eval.py
python phase4/p3/scripts/p3_ood_eval_pruned.py
python phase4/p3/scripts/p3_ood_eval_pruned_combo.py
# Benchmark（2 sessions + compile + aggregate）
python phase4/p3/scripts/p3_benchmark.py --target gpu_eager --session 1
python phase4/p3/scripts/p3_benchmark.py --target gpu_eager --session 2
python phase4/p3/scripts/p3_benchmark.py --target gpu_compile --session 1
python phase4/p3/scripts/p3_benchmark.py --target cpu --session 1
python phase4/p3/scripts/p3_benchmark.py --target cpu --session 2
python phase4/p3/scripts/p3_benchmark.py --target aggregate
# 獨立 Audit + 報告
python phase4/p3/scripts/p3_audit.py
python phase4/p3/scripts/p3_report_gen.py
```

最终比较表：`phase4/p3/results/final_comparison.csv`；图表：`phase4/p3/results/figures/`（9 张）；全部原始结果：`phase4/p3/results/`。
