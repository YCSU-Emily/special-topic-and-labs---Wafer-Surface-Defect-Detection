# Phase 3-D 實驗報告：Domain Robustness（Proxy Domain Shift + Style Augmentation）

**日期**：2026-12-24
**週期**：Phase 3-D（Priority 4，四大問題之第四項）
**狀態**：D0 搜尋記錄 + D1 訓練 + D2 評估完成；seed 驗證進行中（附錄待補）
**⚠️ 全程標註**：所有結果為 **PROXY imaging-condition shifts**——
**不是**真正的 Cross-Fab / Cross-Dataset 實驗（使用者規則）。

---

## 1. D0：跨資料集可行性（Priority 4 目標 1–3）

實際 web 搜尋 9 個候選資料集（完整評估表見
`domain_dataset_search_zh_TW.md`）。結論：

- 本專案 9 類體系源自 WM-811K **wafer map** 分類傳統；公開的**真 RGB
  表面影像**資料集（TexWDS 4531 張/7 類、ICME Challenge 3800+/7 類、
  ztao3243 4330 張/6 類）使用**不同的缺陷物理分類**，無合法對應。
- 唯一 9 類同名的公開候選（BenedictChannn）實為 26×26 map rendering
  ——模態不符，**不可當作相同分類任務**（規則 1）。
- ⇒ **真正 Cross-Fab Evaluation 在可取得資料下客觀無法執行**；依
  使用者預備方案（目標 4）繼續明確標註的 proxy domain shift。
- Feature Alignment（CORAL/FixStyle 配對交換）需要真實 target domain
  才有定義——proxy 下無合法 target，**不實測**（避免偽造跨域敘事），
  列為限制。

## 2. D1：Style Augmentation（Fourier 低頻振幅 jitter）

**設計**（`style_aug.py`）：illumination/optics/sensor 的「風格」差異
主要作用於頻譜**低頻振幅**；高頻結構承載類別訊號。訓練時以概率
p=0.5 對每張圖：rFFT2 → 低頻帶（半徑 ≤ 0.25×H，含 DC wrap）振幅乘以
exp(σ·u)，σ~U[0, 0.3]、u~N(0,1) per (channel, bin) → 相位保留 → iFFT2。
**仅訓練集**；valid/test 全程 plain pipeline。

**與 FixStyle 的差異（誠實）**：文獻標準做法是配對交換兩圖的低頻振幅；
本製作為**單圖 jitter**（无需配對、可獨立應用於既有 augmentation 鏈），
覆盖相同物理直覺（低頻風格随机化），但非嚴格配對交換——列為設計限制。

**訓練**（`ms_nose_rot_caug_styleaug`）：recipe = ms_nose_rot_caug
**完全相同**（config 驗證：hybrid_ms、use_se=False、CE、rot180、
contrast_jitter 0.5、20ep、bs16、Adam 1e-3、seed42、best-by-val），
**唯一差異 = +StyleAmpJitter**。結果：best val **0.9886@ep13**（與基礎
模型相同）、params 646,953、~15s/epoch（FFT 开销可忽略）。

**Bug 记录（規則 8）**：首次訓練崩潰——lowpass mask 形状 (1,1,H,Wf)
與 u (3,H,Wf) 广播产生 4D 输出 → collate stack 失败。单元测试定位
（forced-jitter 路径输出 (1,3,224,224)）→ mask 降为 (1,H,Wf) 修复 →
验证通过（形状/range/非恒等）→ 重训成功。修复前無任何结果被使用。
原始 traceback 存檔：`results/train_style_aug_crashed_run_traceback.txt`
（首次 run 的 log 被成功重跑的 tee 覆盖，故从进程记录保留）。

## 3. D2：Proxy Shift Suite（Phase 2 协议，11 条件 × 6 模型）

Shift 函數與 `phase2/src/proxy_domain_shift.py` **完全相同**
（deterministic；noise seed 123）→ 跨 phase 直接可比。Phase 2 已量測的
baseline/hybrid/E7 以 **cited** 方式并入（同协议，不重複量測）；Phase 3
模型 re-run。

### 3.1 结果（test，702 張）

| 模型 | clean | worst-domain（shift） | mean（10 shifts） | mean Δ vs clean |
|---|---|---|---|---|
| **ms_nose_rot_caug_styleaug** | **0.9900** | **0.9772**（blur_s2.0） | **0.9879** | **−0.0021** |
| e7_caug | 0.9915 | 0.9444（blur_s2.0） | 0.9832 | −0.0083 |
| ms_nose_rot_caug | 0.9858 | 0.9701（blur_s2.0） | 0.9828 | −0.0030 |
| ms_rot_se_focal（E7，P2 cited） | 0.9915 | 0.5228（contrast_x0.5） | 0.9251 | −0.0664 |
| hybrid（E1，P2 cited） | 0.9886 | 0.3860（contrast_x0.5） | 0.9269 | −0.0617 |
| baseline（E0，P2 cited） | 0.9459 | 0.2251（contrast_x0.5） | 0.7768 | −0.1691 |

### 3.2 發現

1. **Contrast 韌性全面確認**：三個 Phase 3 模型在 contrast×0.7 ≥ 0.9858、
   ×0.5 ≥ 0.9772——對比 E7 0.5228 / hybrid 0.3860 / baseline 0.2251。
   A 週期的 contrast-aug 修復在完整 shift suite 下成立。
2. **Style augmentation 初始正向但驗證後不成立**：styleaug 單 seed 在
   所有彙總軸優於基礎模型——但 **s43–46 5-seed 驗證（rule-6 协议）顯示
   未達提升標準**：valid selection score 0.9854±0.0054 **低於**基礎模型
   0.9900±0.0026，test 三條件亦全面稍差（見 §8 附錄）。單 seed 領先
   屬噪声。**不 promoted；A 週期選擇維持不變**。此為誠實負面結果
   （規則 8/10）：單圖、未配對、未掃超參的 Fourier style jitter 在此
   任務上無可驗證增益。
3. **blur_s2.0 是所有 Phase 3 模型的共同 hardest shift**（0.944–0.977；
   e7_caug 在 blur_s2.0 的 worst-class recall 跌至 0.6923）。contrast/
   style aug 不覆盖強 blur——列為未来方向（blur aug 或 deblur 前處理），
   不隐藏此弱點。
4. **E1 Hybrid vs E7（使用者目標 6）**：两者在 proxy suite 均被 Phase 3
   模型大幅超越（mean 0.9251/0.9269 vs 0.9828–0.9879）；两者的共同
   弱點都是 contrast（x0.5 崩潰），差異在 worst-domain（E7 0.5228 vs
   hybrid 0.3860——hybrid 的 Transformer 在對比度崩潰時更差）。

## 4. 成功標準核對（Priority 4）

| 要求 | 遵守情况 |
|---|---|
| 不可將 WM-811K 當成相同分類任務 | ✅ D0 判定（模態不符）；未使用任何 map 資料 |
| 優先寻找真正不同來源 RGB 資料集 | ✅ D0 實際搜尋 9 候選，記錄於報告 |
| 確認類別定義/來源/標註對應 | ✅ D0 評估表（無合法對應） |
| 無相容資料 → 明確標註 proxy shift | ✅ 本報告全程標註 PROXY |
| 嘗試 DG/Style Aug/Feature Alignment | ✅ Style aug 實測（D1/D2）；DG 以 aug 形式覆盖；Feature Alignment 需真实 target → 限制条款 |
| 比較 E1 Hybrid 與 E7 | ✅ §3.2.4（含 Phase 3 模型对照） |
| 不可把代理實驗描述成真正 Cross-Fab | ✅ 標題/內文/圖註全程 PROXY 標註 |

## 5. 限制（誠實条款）

1. **PROXY ≠ Cross-Fab**：imaging-condition shifts 不代表真實 fab 差異
   （光源光譜、機台光學、sensor noise correlation 均未模型化）。
2. Style jitter 為單圖版本（非配對交換）；σ/band/p 未做超參掃描
   （避免 test 調參——rule 6；值取自文獻常用範圍）。
3. D2 為單 seed（styleaug）；multi-seed 驗證進行中（附錄待補）。
4. blur_s2.0 弱點未修復（如實記錄）。
5. Phase 2 cited 數據與 Phase 3 re-run 假設環境一致（同 GPU、同
   deterministic 协议）；E7 clean 0.9915 兩邊一致間接驗證。

## 6. 重現指令

```bash
cd phase3/src
PY=/home/emily/miniconda3/envs/mmipVLM/bin/python
$PY train_style_aug.py          # D1（~5 min）
$PY eval_proxy_shift_suite.py    # D0/D2（~2 min）
$PY train_seeds_styleaug.py     # seed 驗證（~25 min，進行中）
$PY make_plots_d.py              # 2 張 D 週期圖
```

## 7. 交付物清单

```
phase3/
├── src/    style_aug.py, train_style_aug.py, eval_proxy_shift_suite.py,
│           train_seeds_styleaug.py, make_plots_d.py（trainer_p3.py 加
│           style_jitter 可选参数，additive）
├── models/ ms_nose_rot_caug_styleaug_best.pth + _s43–s46_best.pth
├── results/ proxy_shift_suite.{csv,json,log}, styleaug_seeds.{csv,json},
│           train_style_aug.log, train_seeds_styleaug.log,
│           configs/ms_nose_rot_caug_styleaug_config.json,
│           ms_nose_rot_caug_styleaug_history.csv（+ s43–46 histories）
├── plots/  p3d_proxy_shift_lines.png, p3d_worst_domain_summary.png
└── reports/ domain_dataset_search_zh_TW.md, phase3D_domain_report_zh_TW.md（本檔）
```

## 8. 附錄：Style-Aug Seed 驗證（5 seeds，rule-6 协议）

**协议**（與 A6 相同，pre-declared）：selection score = VALID mean over
{clean, contrast×0.7, contrast×0.5}；test 僅於選擇後報告。訓練 recipe
與 D1 完全相同（仅 seed 不同）。

| seed | valid selection | test clean | test ×0.7 | test ×0.5 |
|---|---|---|---|---|
| 42 | 0.9805 | 0.9900 | 0.9900 | 0.9843 |
| 43 | 0.9905 | 0.9872 | 0.9915 | 0.9886 |
| 44 | 0.9853 | 0.9929 | 0.9886 | 0.9744 |
| 45 | 0.9796 | 0.9886 | 0.9872 | 0.9758 |
| 46 | 0.9910 | 0.9886 | 0.9886 | 0.9858 |
| **mean±std** | **0.9854±0.0054** | 0.9895 | 0.9892 | 0.9818 |

**對照（A6，ms_nose_rot_caug 5 seeds）**：valid selection **0.9900±0.0026**、
clean 0.9909、×0.7 0.9906、×0.5 0.9886。

**結論**：styleaug 在 valid selection（−0.0046，std 為基礎模型 2.1 倍）
與全部三個 test 條件（−0.0014 / −0.0014 / −0.0068）均**稍差或持平**；
D2 單 seed 的 worst-domain 領先（0.9772）為 s42 特有，未在多 seed 下
重現。**不 promoted**。可能原因（假設，未驗證）：單圖振幅 jitter 的
風格扰動範圍小於 contrast jitter（既有），邊際資訊重叠；配對式
FixStyle 或更大頻帶/強度掃描仍未嘗試——列為未来工作，不在本週期
聲稱任何 DG 增益。

**附帶觀察（协议正常運作例）**：s44 valid 0.9853 但 test clean 0.9929
（全 seed 最高）——若用 test 選擇會挑中 s44；rule-6 下依 valid 選擇
不會。這正是禁止 test-based selection 的具體意義。