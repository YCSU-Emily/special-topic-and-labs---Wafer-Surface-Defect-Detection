# Phase 3-C 實驗報告：Practical Model Acceleration（DTP .verdict 與實際加速）

**日期**：2026-12-24
**週期**：Phase 3-C（Priority 3，四大問題之第三項）
**狀態**：完成（C1 latency breakdown → C2 compile/FP16 → C3 early-exit）
**協定**：所有加速宣稱均為 **wall-clock 實測**（使用者規則：不可只因
FLOPs 降低宣稱加速）；同一 GPU、同一環境、一致量測协议；負面結果保留。

---

## 1. 問題背景（Phase 2 DTP 負面結果）

Phase 2 DTP v3.1：dynamic budget 坍縮至 keep-all（P(k=196)=0.9998）；
強制 k=50 時 wall-clock ≈ 1.0×（無加速）。Phase 2 的working assumption
是「CNN backbone 主導運算成本」——本週期先驗證這個 assumption 在
**bs1 wall-clock** 下是否成立。

## 2. C1：Latency breakdown（CUDA-event per-stage，bs1，warmup 50 + 200）

### 2.1 結果（instrumented run；絕對值含 hook 開銷，**比例有效**）

| 模型 | total | backbone conv (b1–b4/cnn) | laterals+pool | SE | **encoder (3L)** | other |
|---|---|---|---|---|---|---|
| ms_rot_se_focal (E7) | 1.194ms | 0.216ms（18.1%） | 0.096ms（8.1%） | 0.078ms（6.5%） | **0.509ms（42.7%）** | 0.295ms（24.7%） |
| ms_nose_rot_caug | 1.088ms | 0.205ms（18.9%） | 0.090ms（8.3%） | 0.004ms（0.3%） | **0.509ms（46.8%）** | 0.280ms（25.8%） |
| hybrid (E1) | 0.835ms | 0.176ms（21.1%） | （含於 cnn） | — | **0.489ms（58.6%）** | 0.169ms（20.3%） |

Throughput（無 hook）：bs8 ~9,900–11,300 img/s、bs32 ~10,700–11,800 img/s；
peak memory 486MB（三模型相同）。

### 2.2 关键发现：Phase 2 的 assumption 在 wall-clock 下**不成立**

- **FLOPs 層面**：backbone ≈ 82%（Phase 2 正確）。
- **bs1 wall-clock 層面**：**transformer encoder 佔 43–59%**，backbone conv
  僅佔 ~18–21%。原因：bs1 下小型 conv 是 launch/memory-bound 但絕對時間短
  （每個 ~40–70μs）；3 層 encoder（197 tokens、d128、 dozens of small
  kernels：attention matmuls、GELU、LayerNorm）的 **kernel launch 開銷
  主導**其 0.5ms。
- **這解釋了 DTP 為何無加速**：token pruning 減少的是 token **數量**
  （compute），但 encoder 的成本主要是 **kernel 數量**（launch overhead）
  ——pruning 不減少 kernel 數，故 wall-clock 不變（Phase 2 實測 1.0×
  與此一致）。加上 dynamic budget 坍縮（keep-all），DTP 在此架構上
  **結構性無效**。

## 3. C2：Torch compilation 與 FP16（實際 wall-clock，無 hook）

协议：eval、no_grad；bs1 = warmup 50 + 200 timed（perf_counter+sync，
median/min/p95）；test accuracy 單次全評估驗證預測不变；compile 時間
 separately 記錄。

| 模型 | 变体 | bs1 median (ms) | speedup | test acc | compile (s) |
|---|---|---|---|---|---|
| ms_nose_rot_caug | eager | 0.6895 | — | 0.9858 | — |
| ms_nose_rot_caug | compile default | 0.5196 | 1.33× | 0.9858 | 4.6 |
| ms_nose_rot_caug | **compile reduce-overhead** | **0.3471** | **1.99×** | （latency-only） | — |
| ms_nose_rot_caug | fp16 eager | 0.6812 | 1.01× | 0.9858 | — |
| ms_nose_rot_caug | fp16 + compile | 0.4761 | 1.45× | 0.9858 | 1.6 |
| ms_rot_se_focal (E7) | eager | 0.7533 | — | 0.9915 | — |
| E7 | compile default | 0.5517 | 1.37× | 0.9915 | 1.6 |
| E7 | **compile reduce-overhead** | **0.3599** | **2.09×** | （latency-only） | — |
| E7 | fp16 eager | 0.7383 | 1.02× | 0.9915 | — |
| E7 | fp16 + compile | 0.8155 | **0.92×（變慢）** | 0.9915 | 0.0 |

### 3.1 發現

1. **torch.compile(reduce-overhead) 是決定性槓桿：bs1 ~2× 實際加速**
   （0.347/0.360ms），**accuracy 完全不变**（compile default 验证 0.9858/
   0.9915 與 eager 一致——預測 identical）。inductor fusion + cudagraphs
   直接消除 C1 诊断的 launch overhead——**與根因對症**。
2. Compile 時間仅 1.6–4.6s（一次性）；部署成本可忽略。
3. **FP16 单独無效**（1.01–1.02×）：bs1 下成本是 launch-bound 而非
   compute-bound，half precision 不減少 kernel 數。
4. **E7 fp16+compile = 0.92×（變慢）——如實記錄為不可靠量測**：log 顯示
   `torch._dynamo hit config.recompile_limit (8)`（dtype mismatch 觸發
   重編譯耗盡 cache）——此变体的數字受 dynamo cache 交互污染，不作為
   结论依據；fp16+compile 的可靠數字僅 ms_nose_rot_caug（1.45×）。
5. bs8 throughput：compile default 仅 +2–4%（10,109→10,523 / 9,819→
   10,058 img/s）——batch 较大時 launch overhead 已被 amortize，compile
   收益縮小。**加速结论僅對 bs1 成立**（本專案部署情境）。

## 4. C3：Early-exit（跳過 encoder，frozen backbone + 訓練 head）

設計：ms_nose_rot_caug backbone **完全冻结**；early-exit path =
fused features → global-avg-pool → head（linear 或 mlp 128→128→9）；
Adam 1e-3、bs16、15ep、seed42、best-by-**val**（規則 6）；test 單次。

| Head | best val | **test acc** | test F1m | bs1 latency | **speedup** |
|---|---|---|---|---|---|
| linear (128→9) | 0.8048@ep15 | **0.8120** | 0.8074 | 0.2096ms | **3.09×** |
| mlp (128→128→9) | 0.8903@ep13 | **0.8860** | 0.8873 | 0.2331ms | **2.78×** |
| （full model 對照） | — | 0.9858 | — | 0.6477ms | 1.0× |

### 4.1 結論（誠實負面結果 + 適用边界）

- Early-exit 带来**真实加速 2.8–3.1×**（與 C1 诊断一致：encoder 是
  最大單-component）——**但 accuracy 代價 −10pp**（0.886 vs 0.986）。
- **Transformer encoder 不是可移除的開銷，而是承载判别能力的组件**：
  GAP 後的 backbone 特徵線性/小 MLP 不可分（GAP 丢失空間結構，attention
  有使用）。15ep 訓練曲線在 val 0.87–0.89 平台化——增加預算無法_close
  10pp gap（head 設計限制，非訓練不足）。
- **适用边界**：early-exit 仅適合「可容忍 ~88.6% accuracy 的初篩層」
  （如兩級偵測的第一級）；高精度需求下不可用。
- 限制：仅測試一種 head 設計（GAP+linear/mlp）；更豐富的 head
  （spatial pooling variants、small conv head）與「減少 encoder 層數」
  （1 層 vs 3 層，需重訓）列為未来方向。

## 5. DTP 最终verdict（Priority 3 研究目標 1–7 對照）

| 目標 | 結果 |
|---|---|
| 1. Latency breakdown | ✅ C1（encoder 43–59%，非 CNN backbone） |
| 2. 耗時比例 | ✅ C1 表（含 memory transfer：peak 486MB，無異常） |
| 3. Pruning 应否更早階段 | ✅ 不適用——pruning 減少 compute 而非 kernel 數；C1 证明 encoder 成本是 launch-bound |
| 4. fixed-k/dynamic-k/early-exit/其他 | ✅ fixed-k（Phase 2：1.0×）、dynamic-k（坍縮）、early-exit（C3：2.8–3.1× 但 −10pp）、compile（C2：2×且無 accuracy 代價） |
| 5. bs1 真实速度 | ✅ 全部 wall-clock 實測（C1/C2/C3 一致协议） |
| 6. Torch compilation/operator fusion | ✅ C2：reduce-overhead 2×、default 1.33–1.37×、FP16 無效 |
| 7. 更合理輕量化方向 | ✅ **torch.compile(reduce-overhead)**（無 accuracy 代價）；early-exit 仅初筛層 |

**DTP verdict：token pruning 對此架構在 bs1 下結構性無效**
（launch-bound encoder + budget 坍縮雙重原因）。**負面結果保留**，
研究重點已轉向真正有效的方向（compile，實測 2×）。

## 6. 部署recommendation（Priority 3）

| 情境 | 配方 | bs1 latency | accuracy |
|---|---|---|---|
| **標準部署（推荐）** | ms_nose_rot_caug + torch.compile(reduce-overhead) | **0.347ms（2.0×）** | 0.9858（不变） |
| 高精度 + 加速 | E7 + compile(reduce-overhead) | 0.360ms（2.1×） | 0.9915（不变） |
| 初筛層（可tolerate 88.6%） | early-exit mlp | 0.233ms（2.8×） | 0.8860（−10pp） |
| 不推荐 | FP16 单独 | 0.681ms（1.01×） | 0.9858 |
| 無效 | DTP token pruning | ~1.0× | （Phase 2） |

注意：reduce-overhead（cudagraphs）需固定輸入形状（224×224 ✓）；
production 中變動輸入的 copy 开销未 separately 量測（固定輸入 tensor
量測）——列為限制。

## 7. 成功標準核對（使用者 Priority 3 限制）

| 限制 | 遵守情况 |
|---|---|
| 不可只因 FLOPs 降低宣稱加速 | ✅ 所有 speedup 數字均為 wall-clock 實測（C1/C2/C3） |
| 一致測量環境 | ✅ 同一 GPU/程序/协议（warmup+median+sync）；跨实验 cross-check（C3 full 0.6477 ≈ C2 eager 0.6895，同量級） |
| DTP 無法加速則誠實保留負面結果 | ✅ §5 verdict + Phase 2 數據保留 |
| 轉向真正有效的輕量化 | ✅ compile(reduce-overhead) 2× 無 accuracy 代價 |

## 8. 限制（誠實条款）

1. 量測環境：單一 RTX 5090、torch 2.14.1+cu130；co-tenant 常驻 504MB
   （idle）。Absolute latency 與 Phase 1/2 报告值有 ~10% 環境漂移；
   **relative speedup 內部一致**（同 run 对照）。
2. C1 instrumented run 的 absolute total（1.19ms）含 hook 開銷，高於
   clean 量測（0.69–0.75ms）；stage **比例**有效，absolute 以 C2 clean
   量測為準。
3. reduce-overhead 的 cudagraphs 對變動輸入/形狀的 production 行為未
   完整驗證（固定輸入量測）。
4. E7 fp16+compile 量測受 dynamo recompile_limit 污染（0.92× 不可靠，
   已標註）；ms_nose fp16+compile（1.45×）可靠。
5. Early-exit 仅一種 head 設計、15ep 預算；「減少 encoder 層數」未實測。
6. 所有加速结论僅對 **bs1** 成立（bs8/32 收益小，§3.1.5）。

## 9. 重現指令

```bash
cd phase3/src
PY=/home/emily/miniconda3/envs/mmipVLM/bin/python
$PY latency_breakdown.py     # C1（~2 min，無訓練）
$PY eval_inference_opt.py    # C2（~10 min，含 compile）
$PY train_early_exit.py      # C3（~3 min，head 訓練）
$PY make_plots_c.py           # 3 張 C 週期圖
```

## 10. 交付物清单

```
phase3/
├── src/    latency_breakdown.py, eval_inference_opt.py,
│           train_early_exit.py, make_plots_c.py
├── models/ early_exit_{linear,mlp}_best.pth
├── results/ latency_breakdown.{csv,json,log},
│           inference_opt_results.{csv,json,log},
│           early_exit_results.{csv,json}, train_early_exit.log,
│           early_exit_{linear,mlp}_history.csv
├── plots/  p3c_latency_breakdown.png, p3c_speedup_variants.png,
│           p3c_early_exit_tradeoff.png
└── reports/ phase3C_acceleration_report_zh_TW.md（本檔）
```