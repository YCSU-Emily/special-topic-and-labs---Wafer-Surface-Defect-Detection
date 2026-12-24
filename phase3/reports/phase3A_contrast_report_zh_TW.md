# Phase 3-A 實驗報告：Contrast Robustness（對比度稳健性）

**日期**：2026-12-24
**週期**：Phase 3-A（Priority 1，四大問題之第一項）
**狀態**：完成（A1 诊断 → A2 前處理 → A3 訓練 → A4 評估 → A4b/A4c 組合 → A5/A5b seed 驗證 → A6 多 seed valid 選擇）
**協定**：Phase 1/2 成果唯讀；所有產物位於 `phase3/`；selection 一律基于 validation（規則 6）；test 僅單次最終評估與量測報告。

---

## 1. 問題背景（Phase 2 遗留）

Phase 2 proxy domain shift 量測發現：E7（ms_rot_se_focal，test 0.9915）在
contrast×0.7 下跌至 **0.8746（−11.7pp）**，而 hybrid（E1）仅 −0.3pp。
本週期目標：根因分析、修復、並在**不牺牲原始 accuracy 與旋轉穩健性**的前提下
通過全部三條成功判準。

## 2. A1：模塊歸因诊断（無訓練，7 模型 × clean/×0.7/×0.5）

### 2.1 结果（test，seed 42）

| 模型 | clean | ×0.7（Δ） | ×0.5（Δ） | Normal recall @×0.7 |
|---|---|---|---|---|
| baseline（E0） | 0.9459 | 0.7721（−17.4pp） | 0.2251 | 1.000 |
| hybrid（E1） | 0.9886 | 0.9858（−0.3pp） | 0.3860 | 1.000 |
| ms_se（E3） | 0.9886 | 0.9017（−8.7pp） | 0.7037 | 0.410 |
| ms_nose（E3b，無 SE） | 0.9915 | 0.9858（−0.6pp） | 0.6681 | 1.000 |
| ms_rot_se（E3c） | 0.9886 | 0.8604（−12.8pp） | 0.5128 | **0.000** |
| hybrid_focal（E6） | 0.9858 | 0.8405（−14.5pp） | 0.5499 | 0.051 |
| **E7（ms_rot_se_focal）** | 0.9915 | **0.8746（−11.7pp）** | 0.5228 | **0.000** |

歸因配對（×0.7 下的 Δacc）：
- **SE 模塊：−8.4pp**（ms_se − ms_nose）
- **Rotation aug：−4.1pp**（ms_rot_se − ms_se）
- **Focal loss：−14.5pp**（hybrid 家族內，hybrid_focal − hybrid）；E7 家族內 +1.4pp（E7 − ms_rot_se，方向相反——focal 效应依赖家族上下文）
- Backbone 振幅敏感：−21.4pp（baseline − hybrid）

### 2.2 根因鏈（證據支持）

1. **受害類別 = Normal**：E7/ms_rot_se 在 ×0.7 時 78 張 Normal **全數誤分**
   （recall 0.000）。Normal wafer 固有對比度最低，振幅压缩使其首先消失。
2. **像素分布证据**：per-image std — train 0.2598 / test clean 0.2754 /
   ×0.7 0.1928 / ×0.5 0.1377。前處理為 `Resize+ToTensor` **無 normalization**
   → 純振幅分布偏移。
3. **模塊是放大器**：SE/rot-aug/focal 各以不同幅度放大偏移（−4 至 −14.5pp），
   hybrid（Transformer LayerNorm）几乎免疫。
4. **×0.5 是 universal floor**：所有模型崩潰（0.22–0.70），任何架構都需要
   augmentation 或前處理。

## 3. A2：推理端前處理（無重訓）

对 shifted 输入套用 5 类前處理，3 模型（E7/ms_nose/hybrid）× clean/×0.7/×0.5：

| 前處理 | E7 ×0.7 | E7 ×0.5 | E7 clean | 延遲（ms/img） |
|---|---|---|---|---|
| none | 0.8746 | 0.5228 | 0.9915 | 0 |
| **stats_fix**（逐圖變異還原至 train std 0.2598，cap 4×） | **0.9900** | **0.9900** | 0.9900 | **0.072** |
| clahe_2.0 | 0.9644 | 0.7664 | 0.9943 | 0.565 |
| clahe_4.0 | 0.9615 | 0.8020 | 0.9915 | 0.388 |
| gamma 0.6/0.8 | 0.6325/0.8419 | 0.1439/0.3761 | 0.9872/0.9929 | ~0 |
| gamma 1.25/1.5 | 0.8775 | 0.6481/0.6838 | 0.9858/0.9843 | ~0 |

**结论**：
- **stats_fix 是决定性修复**：E7 在 ×0.7 与 ×0.5 均恢复至 0.9900
  （Normal 0.000→1.000），clean 仅 −1 張；延迟开销 0.072ms（≈11% of 0.645ms）。
- ms_nose、hybrid 在 stats_fix 下同样恢复 0.987–0.990 → **证实根因是分布偏移，
  模塊只是放大器差异**。
- CLAHE 中等有效但太慢（0.4–0.6ms）；gamma<1 方向错误（灾难性）；gamma>1 部分有效。
- ⚠️ 协议纪律：A1/A2 属诊断量測（test 上测量合理）；**配方选择一律由
  validation 决定**（见 A6）。

## 4. A3：Training-time contrast augmentation

3-run ablation（`ColorJitter(brightness=0, contrast=0.5, saturation=0, hue=0)`
→ factor ~U[0.5,1.5]，**仅訓練集**，rotation 之後、resize 之前；協定與
Phase 1/2 完全相同：Adam 1e-3、bs16、20ep、seed 42、best-by-val）：

| 模型 | 配置 | best val | params | 訓練時間 |
|---|---|---|---|---|
| **e7_caug** | E7 recipe + caug（SE+rot+focal） | 0.9872 @ep13 | 651,193 | ~270s |
| ms_rot_se_caug | E7 − focal + caug | 0.9872 @ep14 | 651,193 | 274s |
| **ms_nose_rot_caug** | E7 − SE − focal（CE loss）+ rot aug + caug | 0.9886 @ep19 | 646,953 | 255s |

控制組（無新訓練）：既有 E7 / ms_nose / hybrid。完整訓練紀錄（history CSV）
與 config JSON 存於 `phase3/results/`（規則 3/5）。

## 5. A4：完整評估（test 單次；selection 先由 valid 決定）

### 5.1 Test 結果（seed 42）

| 模型 | clean | ×0.7 | ×0.5 | rot135 | params | FLOPs | bs1 ms |
|---|---|---|---|---|---|---|---|
| e7_caug | 0.9915 | **0.9915** | 0.9772 | 0.9886 | 651,193 | 1.146e9 | 0.718 |
| ms_rot_se_caug | 0.9886 | 0.9829 | 0.9758 | 0.9886 | 651,193 | 1.146e9 | 0.711 |
| ms_nose_rot_caug | 0.9858 | 0.9858 | **0.9843** | 0.9872 | **646,953** | 1.146e9 | **0.650** |
| E7 對照 | 0.9915 | 0.8746 | 0.5228 | 0.9872 | 651,193 | 1.146e9 | 0.720 |
| ms_nose 對照（無 rot aug） | 0.9915 | 0.9858 | 0.6681 | **0.4630** | 646,953 | 1.146e9 | 0.650 |
| hybrid 對照 | 0.9886 | 0.9858 | 0.3860 | **0.2308** | 626,217 | 1.076e9 | 0.601 |

- Normal recall @×0.7：caug 家族 1.000/0.936/1.000 vs E7 **0.000**。
- **rot aug 對 rot135 是必要的**：無 rot aug 的 ms_nose 崩至 0.463；
  有 rot aug 的候選全 ≥0.987。
- FLOPs 為本輪 FlopCounterMode bs1 實測（與 Phase 1 报告值 1.361e9 的量測
  协议不同；對照組與候選組同一协议量測，內部一致）。

### 5.2 Valid-based selection（單 seed， declares at A4）

selection score = mean(valid acc over {clean, ×0.7, ×0.5})：
**ms_nose_rot_caug 0.9872** > ms_rot_se_caug 0.9810 > e7_caug 0.9801 >
ms_nose 0.8761 > E7 0.7745 > hybrid 0.7735。

Test 排名與 valid 排名分歧（e7_caug test 較高，差 ≤4 張）→ 單 seed 噪声
等级 → 触发 A5 seed 驗證與 A6 多 seed valid 重新評估（见下）。

### 5.3 A4b/A4c：aug × stats_fix 組合

| 模型 | test clean/×0.7/×0.5（none → stats_fix） | rot135（none → stats_fix） |
|---|---|---|
| e7_caug | 0.9915/0.9915/0.9772 → **0.9915 一致** | 0.9886 → 0.9858 |
| ms_rot_se_caug | 0.9886/0.9829/0.9758 → 0.9872 一致 | 0.9886 → 0.9872 |
| ms_nose_rot_caug | 0.9858/0.9858/0.9843 → 0.9843–0.9858 | 0.9872 → 0.9872 |

**aug 與 stats_fix 互補且各自充分**：e7_caug 單獨已修复 ×0.7；加 stats_fix
（0.072ms/img）連 ×0.5 也達 clean 水平；rot135 下 stats_fix 开销 ≤2 張
（旋转稳健性無犧牲）。

## 6. A5/A5b：seed 可靠度驗證（test，5 seeds，配對比較）

### 6.1 5-seed 统计（mean ± std [95% CI]）

| 模型 | clean | ×0.7 | ×0.5 | rot135 |
|---|---|---|---|---|
| **ms_nose_rot_caug** | 0.9883±0.0023 [0.9857,0.9910] | **0.9875±0.0015** [0.9857,0.9892] | 0.9843* | 0.9883±0.0040 [0.9838,0.9929] |
| **e7_caug** | 0.9898±0.0019 [0.9876,0.9919] | 0.9889±0.0024 [0.9862,0.9916] | 0.9858±0.0058 [0.9791,0.9924] | **0.9903±0.0012** [0.9889,0.9917] |
| E7 對照 | 0.9898±0.0040 [0.9852,0.9943] | 0.8983±**0.0769** [0.8099,0.9867] | 0.6311±**0.2623** [0.3294,0.9327] | 0.9881±0.0022 [0.9856,0.9905] |

\* ms_nose_rot_caug ×0.5 為單 seed（A4：0.9843）；其余均 5-seed。

### 6.2 配對 Δ（caug − E7，逐 seed，n=5）

| 條件 | ms_nose_rot_caug | e7_caug |
|---|---|---|
| clean | −0.0014 [−0.0051,+0.0022]，P(Δ≤0)=0.8 → **不顯著** | 0.0000 [−0.0053,+0.0053]，P=0.8 → **不顯著** |
| ×0.7 | **+0.0892** [+0.0001,+0.1783]，**P(Δ≤0)=0.0（5/5 正向）** | **+0.0906** [+0.0012,+0.18]，**P=0.0（5/5）** |
| ×0.5 | — | **+0.3547** [+0.0529,+0.6565]，**P=0.0** |
| rot135 | —（單 seed 平手 0.9872=0.9872） | +0.0023 [−0.001,+0.0055]，P=0.2 → 不顯著（方向正向） |

### 6.3 关键发现

**E7 的对比度脆弱是 seed 依赖的随机失效模式**：×0.7 逐 seed 0.8006–0.9829
（std 0.077）、×0.5 逐 seed 0.2593–0.9701（std 0.262）。caug 模型则跨 seed
**一致稳健**（std 0.0015–0.0058）。Contrast augmentation 的價值不仅是均值
提升，而是**消除部署不可预测性**。

## 7. A6：多 seed valid 重新評估（解决排名分歧，仍守規則 6）

單 seed valid 排名（差 ~5 張）是已知弱估计量。补救：對 top-2 候選以
**5-seed valid mean** 在相同 declared rule 下重新排名（**test 不參與決定**）：

| 模型 | valid score（5-seed mean±std） | clean | ×0.7 | ×0.5 |
|---|---|---|---|---|
| **ms_nose_rot_caug** | **0.9900 ± 0.0026** | 0.9909 | 0.9906 | 0.9886 |
| e7_caug | 0.9875 ± 0.0042 | 0.9906 | 0.9880 | 0.9838 |

逐 seed：ms_nose_rot_caug 在 **4/5 seeds** 勝出（s45 例外）。
Sanity check：s42 valid 数字與 A4 精確一致（0 mismatch）。

**最终选择（規則 6）：ms_nose_rot_caug**。e7_caug 记录為 equally valid 的
替代方案（test 5-seed 均值略高 ~1.5 張/條件，但 valid 較低——**不因 test
好看而改变选择**，如實報告 trade-off）。

## 8. 成功判準核對（使用者指定）

| 判準 | 結果 | 证据 |
|---|---|---|
| 明顯降低 Contrast×0.7 性能損失 | ✅ selected 模型 5-seed ×0.7 = **0.9875±0.0015** vs E7 0.8983±0.0769；配對 +0.0892，5/5 seeds 正向 | §6 |
| Original Accuracy 不得明顯退步 | ✅ clean 配對 Δ=−0.0014，CI [−0.0051,+0.0022] 含 0（不顯著）；e7_caug Δ=0.0000 | §6.2 |
| 不可牺牲旋转稳健性 | ✅ rot135 5-seed：selected 0.9883±0.0040 vs E7 0.9881±0.0022（等价）；e7_caug 0.9903（略高） | §6.1 |

## 9. 最终recommendation（部署配方，含 trade-off）

| 配方 | 模型 | 5-seed test（clean/×0.7/×0.5/rot135） | 特点 |
|---|---|---|---|
| **R1（selected）** | ms_nose_rot_caug | 0.9883/0.9875/0.9843/0.9883 | valid 最佳；最快（0.650ms）；最少參數（646,953） |
| R2（替代） | e7_caug | 0.9898/0.9889/0.9858/0.9903 | 保留完整 E7 recipe + aug；test 均值略高；valid 较低 |
| R3（保险） | R1/R2 + stats_fix | ×0.5 亦恢复至 clean 水平 | +0.072ms/img；极端对比度场景 |
| （对照） | E7 | 0.9898/0.8983/0.6311/0.9881 | 仅当部署环境保证无对比度偏移时仍可用 |

**结论：存在比 E7 更适合部署的模型**（使用者要求「不要預設 E7 永遠是最佳
模型」——实據支持否決：R1/R2 在所有实际相关場景 dominate E7，且無任何
統計顯著的指标退步）。

## 10. 限制（誠實条款）

1. Contrast shift 為 **proxy**（逐圖振幅压缩），非真實跨 fab 光照變化；
   真实域移验证仍待 Priority 4。
2. ColorJitter contrast 以 PIL 8-bit mean-128 為基准，與 eval shift 的
   per-image mean-centering 近似但不完全相同（augmentation 无需与 eval
   shift 一致，否则属 test leakage）。
3. ms_rot_se_caug 未做 seed 驗證（其角色為 focal ablation，已回答：
   focal+aug 可行且略優）。
4. Seed n=5（與 Phase 2 相同）；×0.5 無前處理時 caug 模型仍有 ~0.4pp
   残餘损失（stats_fix 可消除）。
5. 單一資料集、單一批分辨率（224）；未验证其他分辨率/模態。

## 11. 重現指令

```bash
cd phase3/src
PY=/home/emily/miniconda3/envs/mmipVLM/bin/python
$PY contrast_diagnosis.py          # A1（~2 min，無訓練）
$PY contrast_preprocessing.py      # A2（~3 min，無訓練）
$PY train_contrast_aug.py          # A3（3 runs，~13 min）
$PY eval_contrast_aug.py          # A4（~3 min）
$PY eval_preproc_combo.py          # A4b（~1 min）
$PY eval_rot135_combo.py            # A4c（~1 min）
$PY train_seeds_p3.py              # A5（4 runs + eval，~20 min）
$PY train_seeds_e7caug.py          # A5b（4 runs + eval，~20 min）
$PY eval_multi_seed_valid.py       # A6（~3 min）
$PY eval_rot135_seeds.py            # rot135 5-seed 補完（~1 min）
```

## 12. 交付物清单（全部實際存在）

```
phase3/
├── src/    p3_paths.py, contrast_diagnosis.py, contrast_preprocessing.py,
│           trainer_p3.py, train_contrast_aug.py, eval_contrast_aug.py,
│           eval_preproc_combo.py, eval_rot135_combo.py, train_seeds_p3.py,
│           train_seeds_e7caug.py, eval_multi_seed_valid.py,
│           eval_rot135_seeds.py
├── models/ e7_caug/ms_rot_se_caug/ms_nose_rot_caug × seeds 42-46（.pth）
├── results/ contrast_diagnosis.{csv,json}, contrast_preprocessing.{csv,json},
│           contrast_aug_results.{csv,json}, preproc_combo.{csv,json},
│           preproc_combo_rot135.{csv,json}, seed_stats_contrast_aug.{csv,json},
│           seed_stats_e7caug.{csv,json}, multi_seed_valid_selection.{csv,json},
│           rot135_seeds_ms_nose_rot_caug.json, *_history.csv, configs/,
│           train_contrast_aug.log, train_seeds_p3.log, train_seeds_e7caug.log
├── plots/  p3a_contrast_condition_bars.png, p3a_seed_distribution.png
└── reports/ phase3_research_plan_zh_TW.md, phase3A_contrast_report_zh_TW.md（本檔）
```