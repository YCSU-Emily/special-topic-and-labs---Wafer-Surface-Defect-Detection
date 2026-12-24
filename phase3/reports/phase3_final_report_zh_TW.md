# Phase 3 最終報告 — Research Improvement & Unmet Goals

**日期**：2026-12-24
**範圍**：Phase 2 發現之四大未達標問題（Priority 1–4）之研究改善
**狀態**：四項_priority 全部完成实际实验_；Step 4 模型比較與 Step 5
交付物完成
**語言**：繁體中文（所有數據來自實際執行；完整訓練紀錄、成敗實驗均保留）

---

## 1. 執行摘要

| Priority | 問題 | 结果 | 状态 |
|---|---|---|---|
| **P1 Contrast 韌性** | E7 @×0.7 损失 ~11.7pp | **修复**：ms_nose_rot_caug 5-seed ×0.7 = 0.9875±0.0015（E7 0.8983±0.0769），paired Δ 5/5 seeds 正向，P(Δ≤0)=0；clean 无退步；rot135 保留 0.9883±0.0040 | ✅ 成功标准全达成 |
| **P2 Open-set/OOD** | Energy AUROC 0.597；Center/Donut/Near-Full 失效 | **Mahalanobis（cls-token 特征）mean AUROC 0.8798**、FPR95 0.3561、TPR@FPR5 0.5954；修复全部 v2 失效折；校準（T-scaling）ECE 0.084→0.011 但與偵測正交 | ✅ 主要突破＋诚实弱点保留 |
| **P3 实际加速** | DTP token pruning 无实际加速（keep-all 坍缩） | **诊断**：bs1 为 kernel-launch-bound（encoder 占 43–59% wall-clock）→ pruning 结构性无效；**真正有效**：torch.compile(reduce-overhead) **~2x 无损**（0.347ms）；early-exit 2.8–3.1x 但 −10pp（仅 pre-filter） | ✅ DTP 负面结果量化保留 |
| **P4 Domain 韌性** | 无真正 cross-fab 资料 | **D0 实搜 9 个候选**：无相容公开 RGB 资料集（客观限制）→ 明确标注 PROXY suite；style aug 5-seed 验证**不成立**（负面保留）；Phase 3 模型 worst-domain ≥0.97 vs E7 0.52 / hybrid 0.39 | ⚠️ 客观受限；proxy 路径完成 |

**最终选择（Step 4）**：**ms_nose_rot_caug**（rule-6 多 seed valid 选择，
0.9900±0.0026）+ torch.compile(reduce-overhead) 部署 + Mahalanobis OOD
分数。e7_caug 记录为 high-accuracy 替代（test 略强、valid 较低，不据
test 改选）。

---

## 2. 方法與協議遵守（12 規則）

1. **Phase 1/2 零覆盖**：所有新实验在 `phase3/`；LOCO v3 仅唯读 import
   Phase 2 `train_fold`；Phase 2 proxy shift 代码复制未修改。
2. **统一 phase3/**：src/models/results/plots/reports 五目录。
3. **config/seed/ckpt/metrics**：每 run 有 `configs/*_config.json`、
   `*_history.csv`（全 epoch）、checkpoint、结果 CSV/JSON。
4. **参数量/FLOPs/latency**：A4（params/FLOPs）、C1（分段 latency）、
   C2（bs1/bs8 实测）记录于 final CSV。
5. **完整训练纪录**：所有 history CSV 保留（含失败 run）。
6. **不用 Test 选超参/模型**：A 週期选择用多 seed **valid**（A6 协议
   pre-declared）；D 週期 styleaug 同样以 valid 验证——s44 test clean
   0.9929 全场最高但 valid 较低，**未**据此挑选（协议正常运作实例）。
7. **相同切分与评估 protocol**：train 5607/valid 702/test 702（78/类）、
   同一评估代码路径；proxy shift 函数与 Phase 2 逐字相同（deterministic）。
8. **失败实验保留**：见 §8 索引（11 项负面结果全部留档）。
9. **数据全部实际执行**：每个数字可追溯至 log/CSV（finalize_p3.py 机器
   汇编，无手工转录）。
10. **不隐藏退步**：selected model clean 5-seed 0.9883 vs E7 0.9898
    （−0.15pp，paired CI 跨 0 = 无显著退步）如实记录；early-exit
    −10pp、styleaug 负面、fp16 无增益均明示。
11. **Baseline 对照**：每週期含 E7/hybrid/baseline 对照（D 週期 proxy
    suite 6 模型含 3 个 control）。
12. **GPU 记录**：测量前 nvidia-smi 检查；co-tenant 进程（rtl_studio
    ~504MB）记录于各 log；latency 以中位数+p95 降低噪声。

---

## 3. Priority 1 — Contrast Robustness（A 週期）

**归因（A1）**：E7 敏感主因 = 训练无对比度变化 + 测试分布振幅偏移
（test std 0.275→0.193@×0.7→0.138@×0.5）+ 模块放大（SE −8.4pp、
rot-aug −4.1pp、focal −14.5pp）；受害最重 = Normal（E7 @×0.7 recall
0.000）。详见 `phase3A_contrast_report_zh_TW.md` §2。

**干预与结果（5-seed，test）**：

| 模型 | clean | ×0.7 | ×0.5 | rot135 | valid sel |
|---|---|---|---|---|---|
| **ms_nose_rot_caug（SELECTED）** | 0.9883±0.0023 | **0.9875±0.0015** | 0.9843（单seed） | 0.9883±0.0040 | **0.9900±0.0026** |
| e7_caug（alternative） | 0.9898±0.0019 | 0.9889±0.0024 | 0.9858 | 0.9903±0.0012 | 0.9875±0.0042 |
| ms_rot_se_focal（E7 control） | 0.9898±0.0040 | 0.8983±0.0769 | 0.6311±0.2623 | 0.9881 | — |

- **Paired Δ（×0.7，selected vs E7）**：5/5 seeds 正向，P(Δ≤0)=0.0。
- **Clean 无退步**：paired Δ −0.0014，CI 跨 0（ns）。
- **Rot135 保留**：0.9883±0.0040 vs E7 0.9881±0.0022（统计持平；未以
  旋转稳健性换取对比度——成功标准 3 达成）。
- **部署配方**：R1 纯 aug（零推理开销）；R2 aug+stats_fix（极端对比
  保险，+0.072ms/img）；R3 = e7_caug high-accuracy 变体。
- 前处理比较（A2/A4b）：CLAHE 有效但太慢（~30ms/img）不部署；gamma<1
  失败；stats_fix 轻量有效。

## 4. Priority 2 — Open-set / OOD Detection（B 週期）

**协议**：原 9-fold LOCO（每折 8-class 训练，held-out class 为 unknown；
全部 9 folds 报告，无挑选）。Self-check：msp/entropy/energy 精确重现
Phase 2 v2（0 mismatch）→ 协议同一性确认。

**Mean AUROC（9 folds）**：

| Score | AUROC | FPR95 | TPR@FPR5 |
|---|---|---|---|
| **Mahalanobis（cls-token）** | **0.8798** | **0.3561** | **0.5954** |
| kNN（特征空间） | 0.8185 | 0.4790 | 0.5299 |
| Energy（v2 基线） | 0.5971 | 0.6893 | 0.2564 |
| Entropy | 0.5761 | 0.7265 | 0.2849 |
| MSP | 0.5623 | 0.7195 | 0.2792 |
| logit_norm / feat_norm | 0.4508 / 0.4959 | 0.74 / 0.65 | ~0.006 / 0.007 |

- **修复全部 v2 失效折**：Center 0.047→0.912、Donut 0.271→0.967、
  Near-Full 0.559→0.947（known/unknown 特征距离分离 3.0–7.3×）。
- **诚实弱点（不挑选 folds）**：Edge-Ring TPR@FPR5 仅 0.026；Normal 折
  maha 0.636（该折 msp/entropy 0.984/0.991 互补）；kNN@Normal 反向
  0.251；Random 折 FPR95 0.883（重尾）。6/9 folds FPR95≤0.5。
- **Class-wise vs global threshold**：class-wise TPR@FPR5 0.6481 > global
  0.5954（maha）——class-wise 较优但需 known-class 标签，部署建议
  global + per-class 监控。
- **校準（T-scaling，valid 拟合 T*，test 评估）**：ECE@T1 0.0841 →
  ECE@T* **0.0107**（8× 改善）；mean conf 0.9039 < acc 0.9858（模型
  underconfident，T*<1）；**T* 不改善侦测 AUROC → 校準與偵測正交**
  （降低高信心错误分类的「信心」但不改变排序）。
- **ECE bug 记录**：v3 首跑 ECE 栏位无效（known-mask 9→8 类标签未
  remap，虚高 0.4376/0.4918）；修复 + 用已存 fold 模型重算（9/9 npz
  energy 精确重现验证）→ `openset_v3_ece_corrected.json`。
- **部署建议**：Mahalanobis on cls-token features（full 9-class train
  特征 bank 为 follow-up——本週期 bank 为 8-class 折内拟合）。

## 5. Priority 3 — Practical Acceleration（C 週期）

**C1 Latency breakdown（CUDA events，bs1，200 timed）**：

| 模型 | 总 latency | backbone conv | SE | Transformer encoder |
|---|---|---|---|---|
| E7 | 1.194ms | 18.1% | 6.5% | **42.7%** |
| ms_nose_rot_caug | 1.088ms | ~21% | — | **46.8%** |
| hybrid (E1) | 0.835ms | 21.1%（cnn） | — | **58.6%** |

→ **bs1 成本为 kernel-launch-bound**：backbone 占 ~82% FLOPs 却仅
18–21% wall-clock；encoder tokens 少但 kernel 多。**这量化解释了 DTP
失败**：token pruning 减少 compute/tokens，不减少 kernel 数与 launch
开销 → 强制 k=50 仍 ~1.0×；dynamic budget 坍缩 keep-all
（P(k=196)=0.9998）。

**C2 推理最佳化（bs1 median，test acc 验证）**：

| 变体 | ms_nose_rot_caug | E7 |
|---|---|---|
| eager | 0.6895ms | 0.7533ms |
| compile(default) | 0.5196（1.33×） | 0.5517（1.37×） |
| **compile(reduce-overhead)** | **0.3471（1.99×）** | **0.3599（2.09×）** |
| fp16 eager | 0.6812（1.01×） | — |
| fp16+compile | 0.4761（1.45×） | 0.8155（**0.92×**，dtype recompile） |

→ **compile(reduce-overhead) ~2x 无损**（accuracy 完全相同 0.9858/
0.9915）为推荐部署路径；compile 时间 1.6–4.6s（一次性）。RTX 5090 上
fp16 无独立增益（launch-bound 非 compute-bound）；fp16+compile 对 E7
反而变慢（dynamo recompile limit，负面保留）。

**C3 Early-exit（frozen backbone + trained head，15ep）**：linear
0.2096ms（3.09×）acc 0.8120；MLP 0.2331ms（2.78×）acc **0.8860** vs
完整模型 0.6477ms/0.9858。→ 真实加速但 −10pp：**仅适用于容忍度高的
pre-filter 层级**，非部署首选（诚实 trade-off）。

**DTP 最终判定**：token pruning 不适合此架构（结构性诊断 + 实测
1.0×）；研究重点转向 compile/early-exit——两者均已实测验证。负面
结果与诊断全保留（`latency_breakdown.{csv,json}`、Phase 2 DTP 档案未动）。

## 6. Priority 4 — Domain Robustness（D 週期，PROXY）

**D0 跨资料集可行性（实际 web 搜索 9 候选）**：本专案 9 类体系源自
WM-811K **wafer map** 分类传统；公开真 RGB 表面资料集（TexWDS、ICME
Challenge、ztao3243）使用不同缺陷物理分类、无合法类别对应；唯一
9 类同名候选（BenedictChannn）实为 26×26 map rendering（模态不符）。
→ **真正 Cross-Fab Evaluation 客观无法执行**；依用户预备方案进行
**明确标注的 proxy domain shift**。Feature alignment 需真实 target
domain → 不伪做，列为限制。详见 `domain_dataset_search_zh_TW.md`。

**D1 Style augmentation（Fourier 低频振幅 jitter）**：训练时随机化
低频振幅（相位保留），仅 train set。Recipe 与基础模型完全一致
（唯一差异 = +style jitter）。训练成功（val 0.9886@ep13）。

**D2 Proxy suite（11 条件 × 6 模型，Phase 2 相同 deterministic shift
函数）**：

| 模型 | clean | worst-domain | mean（10 shifts） |
|---|---|---|---|
| ms_nose_rot_caug_styleaug（单seed） | 0.9900 | 0.9772（blur_s2.0） | 0.9879 |
| e7_caug | 0.9915 | 0.9444（blur_s2.0） | 0.9832 |
| ms_nose_rot_caug | 0.9858 | 0.9701（blur_s2.0） | 0.9828 |
| E7（P2 cited） | 0.9915 | 0.5228（×0.5） | 0.9251 |
| hybrid（P2 cited） | 0.9886 | 0.3860（×0.5） | 0.9269 |
| baseline（P2 cited） | 0.9459 | 0.2251（×0.5） | 0.7768 |

- **Contrast 韧性全面确认**：Phase 3 模型 ×0.5 ≥0.977 vs E7 0.52 /
  hybrid 0.39 / baseline 0.23。
- **Style aug 5-seed 验证：不 promoted**（valid 0.9854±0.0054 < 基础
  0.9900±0.0026；test 三条件全面稍差）——单 seed 领先为噪声，负面
  结果保留（D 报告 §8 附录）。
- **blur_s2.0 为所有模型共同 hardest shift**（0.944–0.977）——未修复，
  如实记录；列未来方向（blur aug / deblur 前处理）。
- **E1 vs E7（用户目标 6）**：两者共同弱点为 contrast 崩溃；hybrid
  的 Transformer 在对比度崩溃时更差（worst 0.386 vs 0.523）。

## 7. Step 4 — 最终模型比较与选择

**不预设 E7 永远最佳**。依 rule-6（valid 选择）+ 全指标比较：

| 指标 | ms_nose_rot_caug | e7_caug | E7 | styleaug |
|---|---|---|---|---|
| valid sel（5-seed） | **0.9900±0.0026** | 0.9875±0.0042 | — | 0.9854±0.0054 |
| test clean（5-seed） | 0.9883±0.0023 | 0.9898±0.0019 | 0.9898±0.0040 | 0.9895 |
| test ×0.7（5-seed） | 0.9875±0.0015 | 0.9889±0.0024 | 0.8983±0.0769 | 0.9892 |
| test rot135（5-seed） | 0.9883±0.0040 | **0.9903±0.0012** | 0.9881 | — |
| proxy worst-domain | 0.9701 | 0.9444 | 0.5228 | 0.9772（单seed） |
| bs1 eager / compiled | 0.690 / **0.347ms** | — / 0.360ms | 0.753 / 0.360ms | — |
| params | **646,953** | 651,193 | 651,193 | 646,953 |

**选择与 trade-off（明示）**：
- **SELECTED = ms_nose_rot_caug**：valid 选择最高（0.9900±0.0026，std
  最小）；×0.7 修复确认；rot135 保留；最小 params。
- **Trade-off 1**：test clean 比 E7/e7_caug 低 0.15pp（paired CI 跨 0，
  ns）——如实记录，不为 accuracy 隐藏。
- **Trade-off 2**：e7_caug test 略强（clean 0.9898、rot135 0.9903）但
  valid 较低（0.9875±0.0042）——依 rule-6 不改选；记录为
  high-accuracy 替代（R3 配方）。
- **OOD**：Mahalanobis 分数跨模型通用（特征来自同架构 backbone）；
  fold 模型已存 9 个 checkpoint。
- **部署栈（标准）**：ms_nose_rot_caug + compile(reduce-overhead)
  （0.347ms，2×）+ Mahalanobis OOD + 可选 stats_fix（极端对比保险）。
- **极端延迟场景**：early_exit_mlp pre-filter（0.233ms，acc 0.886，
  仅容忍度高阶层）。

## 8. 负面结果与失败实验索引（规则 8/10）

| # | 负面结果 | 证据 |
|---|---|---|
| 1 | DTP token pruning 无实际加速（keep-all 坍缩 P(k=196)=0.9998；强制 k=50 ~1.0×） | Phase 2 v3.1 + C1 诊断 |
| 2 | bs1 为 kernel-launch-bound（encoder 43–59% wall-clock vs backbone 18–21%） | `latency_breakdown.csv` |
| 3 | fp16 无独立增益（1.01–1.02×）；fp16+compile 对 E7 反而 0.92×（dtype recompile） | `inference_opt_results.csv` |
| 4 | Early-exit −10pp（linear 0.812 / MLP 0.886） | `early_exit_results.json` |
| 5 | logit_norm / feat_norm OOD 无效（AUROC 0.45/0.50） | `openset_loco_v3.csv` |
| 6 | E7 ×0.7 seed 不稳定（std 0.077）；×0.5 universal floor（0.6311±0.2623） | `seed_stats_e7caug.csv` |
| 7 | E7 seed 不稳定 ×0.7 | 同上 |
| 8 | CLAHE 有效但太慢（~30ms/img）；gamma<1 失败 | A2/A4b 结果 |
| 9 | LOCO v3 ECE bug（标签未 remap，虚高 0.44/0.49）→ 修复重算 | `openset_v3_ece_corrected.json` |
| 10 | StyleAmpJitter 4D broadcast bug → collate 崩溃 → 修复（单元测试验证） | D 报告 §2 |
| 11 | Style aug 5-seed 验证不成立（valid 0.9854 < 0.9900） | `styleaug_seeds.json` + D 报告 §8 |
| 12 | 真正 cross-fab 资料客观不可得（9 候选全评估） | `domain_dataset_search_zh_TW.md` |

## 9. 限制与未来工作

1. **PROXY ≠ Cross-Fab**：imaging-condition shifts 不代表真实 fab 差异。
2. **OOD bank**：Mahalanobis bank 为折内 8-class 拟合；部署需 full
   9-class train 特征 bank（follow-up，无需重训）。
3. **blur_s2.0 未修复**：所有模型共同弱点；blur aug / deblur 前处理
   为未来方向。
4. **Style aug 超参未扫描**（避免 test 调参）；配对式 FixStyle、更大
   频带/强度未尝试。
5. **e7_caug ×0.5 仅单 seed**（0.9858）；selected model ×0.5 同。
6. **Early-exit head 未与 backbone 联合微调**（冻结训练为快速验证）。
7. **compile 可移植性**：~2× 于 RTX 5090/torch 2.14 实测；其他硬件需
   重测（一致性测量环境原则）。
8. **Latency 绝对值受 co-tenant 影响**：以中位数+p95 与同环境对照
   缓解；跨研究比较以相对 speedup 为准。

## 10. 交付物清单与重现指令

```
phase3/
├── src/     25 支脚本（trainer_p3、A/B/C/D 全週期、finalize_p3、
│            make_plots×4、eval 系列）
├── models/  selected + 替代 + 对照 + 9 LOCO fold + early-exit×2 +
│            styleaug×5（全部 checkpoint，含失败 run）
├── results/ 全部 CSV/JSON/log/configs/histories +
│            phase3_final_results.csv + phase3_final_summary.json
├── plots/   10 张正式图（p3a×2、p3b×3、p3c×3、p3d×2）
└── reports/ research_plan、A/B/C/D 四份周期报告、
            domain_dataset_search、phase3_final_report（本档）
```

**重现（核心路径）**：
```bash
cd phase3/src
PY=/home/emily/miniconda3/envs/mmipVLM/bin/python
$PY train_contrast_aug.py            # A3（selected + e7_caug）
$PY train_seeds_p3.py && $PY train_seeds_e7caug.py   # A5/A5b 5-seed
$PY eval_multi_seed_valid.py         # A6 rule-6 选择
$PY openset_loco_v3.py               # B1 9-fold（~50 min）
$PY eval_ece_corrected.py            # B2 校準重算
$PY latency_breakdown.py             # C1
$PY eval_inference_opt.py             # C2 compile/fp16
$PY train_early_exit.py              # C3
$PY train_style_aug.py && $PY train_seeds_styleaug.py   # D1 + 验证
$PY eval_proxy_shift_suite.py        # D0/D2
$PY make_plots.py && make_plots_c.py && make_plots_d.py
$PY finalize_p3.py                   # Step 5 汇编
```

**所有数字均可追溯至上述 results/ 档案与 log；无任何预测或编造数据。**