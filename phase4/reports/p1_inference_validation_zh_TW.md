# Phase 4 — P1 Inference Performance Validation 正式報告

**日期**：2026-12-24
**模型**：`ms_nose_rot_caug`（Phase 3 selected，seed 42，646,953 params）
**環境**：NVIDIA GeForce RTX 5090（32,607 MiB）／driver 580.196.07／Python 3.11.17／PyTorch 2.14.1+cu130／CUDA 13.0／conda env `mmipVLM`
**資料**：WAfer test split 702 張（9 類 × 78）；train 5,607／valid 702（仅 consistency 與 input-size 用到 test；無任何 test-based 選擇）
**產出位置**：全部寫入 `phase4/`；Phase 1–3 唯讀未修改（git 驗證）

---

## 0. 摘要（Verdicts）

| 判定項 | 結果 |
|---|---|
| ~2× 加速目標（bs1） | **PASS — 2.713×**（eager 0.688 ms → max-autotune 0.2536 ms；reduce-overhead 2.682×） |
| 三 session 穩定性（20 cells） | **PASS — 全部 CV < 5%**（最高 ma-no-cg bs1 4.99%；max-autotune bs1 CV = 0.00%） |
| Eager vs compiled 一致性 | **PASS — 4 modes 全部 decision-lossless**（0 flips、acc/F1 不变、per-class agreement 1.0）；logits 非 bitwise 相同（浮點運算順序差異，如实標註） |
| Bench 錯誤 | **0 errors × 3 sessions × 20 cells = 60 cells 全成功** |
| 可變輸入尺寸支援 | **原架构原生支援**（pool 恒 14×14、token 恒 196，hook 实证）；**但大尺寸無 accuracy 提升**（如实記錄，§5） |
| P2 可安全開始 | **是**（§10） |

---

## 1. 量測協議（三 session 一致）

- **計時**：per-iteration CUDA events（`torch.cuda.Event(enable_timing=True)`），每個 zone 尾单次 `torch.cuda.synchronize()`；非 wall-clock 單点计时。
- **三階段分離記錄**（用戶補充檢查 item 1）：
  - **compile time**：首次呼叫（含编译）wall time，独立欄位 `compile_s`；
  - **warm-up**：zone A（iter 1–10）、zone B（iter 11–50）分别记录 mean（`warmup_a_mean_ms`／`warmup_b_mean_ms`）；
  - **steady-state**：zone C（bs1: 300 iters；bs8/16: 200；bs32: 150），记录 mean／median／P95／std／min／throughput。
- **三個獨立 session**：`p1_bench.py --session 1/2/3`，各自独立进程（inductor/autotune 快取跨进程保留——如实標註 cold/warm，§7）。
- **GPU 狀態記錄**（item 3）：每 session 起訖记录 GPU 型號、driver、SM clock、溫度、起始 memory；utilization 取样线程每 ~0.5s 记录 (util%, mem_MiB, clock, temp) raw samples。
- **固定輸入**：所有 mode／session 使用同一批 test 影像前 32 張循环（同影像、同分辨率、同前处理），排除資料搬运变因。
- **統計**：每 cell 记录 mean／median／P95／CV；跨 session 以 median 的 mean±std 与 CV 評估穩定性；各 session raw data 保存於 `p1_session{1,2,3}_latency.json`（item 4）。

## 2. 各 compile mode 實際速度比較（3-session median 平均，ms）

| mode | bs1 | bs8 | bs16 | bs32 |
|---|---|---|---|---|
| eager | 0.6880 | 0.7638 | 1.4331 | 3.0120 |
| default | 0.5361（1.28×） | 0.6606（1.16×） | 1.1169（1.28×） | 2.3062（1.31×） |
| reduce-overhead | 0.2565（2.68×） | **0.5910（1.29×）** | **1.0658（1.35×）** | **2.2430（1.34×）** |
| max-autotune-no-cudagraphs | 0.5057（1.36×） | 0.7483（1.02×） | 1.2108（1.18×） | 2.4627（1.22×） |
| max-autotune | **0.2536（2.71×）** | 0.6910（1.11×） | 1.1480（1.25×） | 2.3835（1.26×） |

（括號內為對 eager 的 speedup；粗體為該 bs 最佳 compiled mode。）

**各 batch size 的最佳 mode（item 2——不假設 reduce-overhead 全勝）**：

| bs | 最佳 mode | median | runner-up | speedup vs eager |
|---|---|---|---|---|
| 1 | max-autotune | 0.2536 | reduce-overhead（差 1.1%） | **2.713×** |
| 8 | reduce-overhead | 0.5910 | default | 1.292× |
| 16 | reduce-overhead | 1.0658 | default | 1.345× |
| 32 | reduce-overhead | 2.2430 | default | 1.343× |

**機制解讀**：bs1 時 kernel launch 與 Python overhead 主導 → cudagraph 类 mode（ro／max-autotune）消除 launch 开销，達成 2.7×；batch 变大後 GPU 計算成為瓶頸（eager bs32 utilization 95–98%），launch overhead 占比下降 → 加速收敛至 1.26–1.35×。max-autotune 與 reduce-overhead 在 bs1 几乎相同（0.2536 vs 0.2565，差 1.1%）——autotuned kernel 未帶來超出 cudagraph 的額外收益，但 cold compile 貴 ~115×（§7）。max-autotune-no-cudagraphs 在 bs1 僅 1.36×：無 cudagraph 時 launch overhead 仍在，autotune 只优化 kernel 本体。

**Throughput（img/s，session 1 representative；3-session 值見 aggregate JSON）**：eager bs1 1,461 → ro bs1 3,774（2.58×）；全矩陣峰值 ro bs16 14,511；eager bs32 10,446 → ro bs32 14,065。

## 3. 三 session 穩定性（item 4）

20 cells（5 modes × 4 bs）跨 3 session 的 median CV **全部 < 5%**：

- 最穩定：max-autotune bs1（CV 0.00%——三 session 完全相同 0.2536 ms，cudagraph replay 计时确定）、default bs8（0.06%）、ro bs8（0.07%）、ma-no-cg bs8（0.11%）。
- 临界通過：ma-no-cg bs1 CV 4.99%（0.5328／0.5014／0.4829——無 cudagraph 稳定器、autotuned kernel 的 run-to-run 噪声；如实記錄，未超阈）。
- bs32 各 mode CV 3.8–4.3%：session 3 溫度最低（47→55°C）導致 bs32 median 略低（如 eager 2.86 vs 3.06/3.11）——正常跨 session 变異，非异常。
- 各 session 完整 raw data（per-iteration 统计、compile_s、memory、utilization raw samples、env）：`phase4/results/p1_session{1,2,3}_latency.json`；汇总表：`p1_inference_validation.csv`（含 per-session mean/P95/throughput 欄位與 `median_ms_per_session`）。

**GPU 狀態（三 session）**：clock 起 1222／1200／712 MHz → 均 boost 至 2910 MHz；溫度 46→60／53→62／47→55°C——無 throttling（5090 阈值遠高於此）；負載期間 clock 稳定 2902–2917 MHz。

## 4. Eager vs Compiled logits consistency（全 test set 702 張）

**七項指標（用戶指定，不能只用 argmax agreement）**——4 個 compiled modes 結果相同（除標註外）：

| 指標 | 值 |
|---|---|
| Logits maximum absolute error | 6.332e-03（default／ro）；6.333e-03（max-autotune 两 mode） |
| Logits MAE | 2.628e-04 |
| Mean relative error（elementwise, eps=1e-6） | 5.32e-04 |
| P99 relative error | 6.60e-03（default／ro）；6.61e-03（ma 两 mode） |
| Normalized relative error | 8.47e-05 |
| Argmax agreement | **1.000000（0 flips／702）** |
| Accuracy（eager → compiled） | 0.98575 → 0.98575（**无损**） |
| Macro F1（eager → compiled） | 0.98570 → 0.98570（**无损**） |

**Per-class prediction consistency**：9 類 × 4 modes 全部 conditional agreement = **1.0**；per-class accuracy eager 與 compiled 完全相同（Center 1.0、Donut 1.0、Edge-Loc 0.974、Edge-Ring 0.987、Local 0.987、Near-Full 0.962、Normal 0.975、Random 0.936、Scratch 0.975）。Flip 清單為空。

**誠實標註**：logits **非** bitwise 相同——max-autotune 两 mode 的 max|Δ| 與 default／ro 有末位差異（6.3332e-03 vs 6.3322e-03），源於 autotuned kernel 的浮點運算順序（reduction order）不同。決策層面（argmax、accuracy、F1、per-class）完全一致。本報告以此完整度声稱「無損加速」，而非僅靠 argmax agreement。

完整数据：`p1_consistency.json`（含 per-class 明細、eager logits 存檔 `p1_eager_logits.npy` 供后续比對）。

## 5. 輸入尺寸實驗（item 6／7）

**架构实证（修正研究計畫假設）**：`HybridMS` 以 `nn.AdaptiveAvgPool2d((14,14))` 融合多尺度特徵 → fused map **恒為 14×14**（與輸入尺寸无关）→ token 恒 196 → `pos_embed(1,197,128)` 恒匹配。**原架构原生支援可變輸入尺寸，inference-time pos-embed interpolation 變體不需要**——未實作任何 surgery，原始架构 as-is 測試。

**結構驗證（每尺寸全過，v3 final）**：

| size | pool 輸出 | token 數 | logits shape | 确定性（重複 forward） | eager vs compiled 一致 |
|---|---|---|---|---|---|
| 128 | (B,128,14,14) ✓ | 196 ✓ | (B,9) ✓ | argmax 同、Δ=0.0 | agreement 1.000000 |
| 160 | ✓ | ✓ | ✓ | ✓ | 1.000000 |
| 224（native） | ✓ | ✓ | ✓ | ✓ | 1.000000 |
| 288 | ✓ | ✓ | ✓ | ✓ | 1.000000 |
| 320 | ✓ | ✓ | ✓ | ✓ | 1.000000 |

**Latency 與 accuracy（bs1；v3 含 300-iter 時鐘暖機前置，所有尺寸同條件）**：

| size | eager median | ro median | accuracy | 与 native-224 預測重疊 |
|---|---|---|---|---|
| 128 | 0.8723 ms | 0.2372 ms | 0.6795 | 0.677 |
| 160 | 0.7361 ms | 0.2475 ms | 0.7977 | 0.801 |
| **224（trained）** | **0.7033 ms** | **0.2557 ms** | **0.9858** | — |
| 288 | 0.7611 ms | 0.2845 ms | 0.9430 | 0.946 |
| 320 | 0.7669 ms | 0.3089 ms | 0.9587 | 0.964 |

**Item 7 誠實記錄**：
1. **Latency 對尺寸近乎 flat**（eager 0.70–0.87 ms、ro 0.24–0.31 ms）——transformer 工作量被 AdaptiveAvgPool 钉死在 196 tokens，CNN backbone 随分辨率的变化所占比小。這是架構性質，非「效能優化」。
2. **大輸入尺寸沒有帶來 accuracy 提升**：288（0.9430）與 320（0.9587）都**低於** native 224（0.9858）；128／160 大幅退化（0.6795／0.7977）。模型仅以 224 訓練，其他尺寸是 untrained operating point——「支援可變尺寸」≠「性能提升」，非 224 的 accuracy 仅為 characterization，不用於任何選擇（rule 4）。
3. 128 的 eager median（0.8723）略高於其他尺寸：该尺寸為 warm-up 前置後第一個非 native shape，cuDNN 对该新分辨率的 algorithm 選擇残余开销；如实記錄，不影響「latency flat」結論（ro 值无此现象）。

完整数据：`p1_input_sizes.json`（v3）。**两次失測版本保留為證據**（§9.1–9.2）。

## 6. GPU memory 與 utilization

**Peak allocated memory（MiB，per cell；三 session 一致至小數）**：

| mode | bs1 | bs8 | bs16 | bs32 |
|---|---|---|---|---|
| eager | 453.8 | 549.5 | 646.1 | 851.3 |
| default | 449.2 | 549.5 | 598.2 | 754.4 |
| reduce-overhead | 409.5 | 413.5 | 418.1 | 427.3 |
| max-autotune-no-cg | 449.2 | 519.1 | 598.2 | 754.4 |
| max-autotune | 409.5 | 413.5 | 418.1 | 427.3 |

Cudagraph 两 mode 的 memory 几乎不随 batch 增长（409–427 MiB，graph pool 复用）；non-cudagraph modes 随 bs 线性增长（eager bs32 最高 851 MiB）。

**Sustained utilization（10s 取樣，三 session）**：
- eager bs32：98.1%／98.2%／95.0%（GPU 饱和，reproducible）。
- reduce-overhead bs32：76.7%／61.7%／68.6%（**跨 session 变異大**——cudagraph replay 與 host 端交錯造成间歇性 util dips；raw samples 保存）。这不是缺陷：bs32 下 ro 的 latency 仍最低（2.24 ms），但 GPU 未完全饱和，表示 host 端开銷仍是瓶颈之一；如实記錄。
- 取樣期間 nvidia-smi 总 memory（含 CUDA context 與 graph pool）：eager ~7.0 GiB、ro ~7.3–7.5 GiB。

## 7. Compile time：cold vs warm（item 5）

| 情境 | default | reduce-overhead | max-autotune-no-cg | max-autotune |
|---|---|---|---|---|
| **bs1 cold**（consistency run，首個進程、全冷快取） | 7.51 s | 2.84 s | **325.39 s** | 11.27 s（reuse ma-no-cg autotune 快取） |
| bs1 warm（session 1–3） | 0.3–1.5 s | 0.3–0.4 s | 0.4–0.5 s | ~3.9 s |
| bs8 cold（session 1，新 shape 首次 autotune） | 0.72 s | 2.68 s | **259.3 s** | 6.13 s |
| bs8 warm（session 2–3） | 0.76 s | 0.4 s | 0.59 s | 2.83 s |
| bs16／bs32（所有 session） | ~0.0 s | ~0.0 s | ~0.0 s | ~0.0 s |

**两個必須標註的机制**：
1. **Cold vs warm 分開記錄**：max-autotune-no-cg bs1 的真實 cold 成本 = **325.39 s**（consistency run 實測，首個進程）；session 1 的 bs1 數值（0.43–0.50 s）已是 warm（consistency run 先行暖了同 shape 快取）。bs8 的 cold（259.3 s）→ warm（0.59 s）对比在 session 1 vs 2/3 直接可见。
2. **Batch 維度被 dynamo 標記為 dynamic**：bs8 首次 compile 後，bs16／bs32 复用 dynamic graph（guard 通過、无需重新 autotune）→ compile_s ≈ 0。這解释了為何 bs16/32 的 compile 成本几乎消失——是真實行为，非量測遗漏。

**部署含义**：max-autotune 相对 reduce-overhead 在 bs1 仅快 1.1%（0.2536 vs 0.2565 ms），但 cold compile 贵 ~115×（325 s vs 2.8 s）且随新 shape 反复触发 autotune。**部署默认选 reduce-overhead**；max-autotune 仅在被服務尺寸固定且一次性 cold 成本可接受時考慮。

## 8. 是否達成 ~2× 加速（item 6）

**bs1：達成且超過——2.713×**（max-autotune）／2.682×（reduce-overhead），三 session 稳定（CV 0.00%／0.60%）。Phase 3 聲稱的 ~2× 在更嚴格協議下**下修為更低、更可信的數值再驗證通過**（Phase 3 的 0.347 ms 與 P1 的 0.256 ms 差异来自協議：P1 用 CUDA events + warm-up 分区 + sustained clocks；見 §9.6）。

**bs8–32：未達 2×，如实記錄**——1.29×／1.35×／1.34×（最佳 mode reduce-overhead）。机制：大 batch 下 GPU 计算饱和（eager bs32 util 95–98%），launch overhead 不再是瓶颈；compile 的 fusion 收益存在但有限。**不會對大 batch 宣称 2×**。若部署目標是 throughput，瓶頸在 GPU 計算本身，進一步加速需走 P3（壓縮）而非 compile mode 選擇。

## 9. 失敗與不一致（完整清單，rule 3／10）

1. **input_sizes v1 — hook 污染 compiled 路径（已修复，證據保留）**：forward hook 在 compiled 区域內 append Python list → list 長度成为 dynamo guard 变數 → `recompile_limit(8)` 觸發後 fallback eager → v1 的「compiled」latency（0.76–0.81 ms）與 ec_agree=1.0 實為 eager fallback，无效。修復：hook 僅用於 eager 結構驗證阶段、compiled 呼叫前移除。證據：`p1_input_sizes_hook_contaminated_v1.{json,log}`。
2. **input_sizes v2 — 時鐘 ramp 伪影（已修复，證據保留）**：首个量測尺寸（224）的 eager zone 在 SM clock 從 idle ramp 期間執行 → median 1.91 ms（vs 稳定後 0.69 ms）。修復：尺寸迴圈前加 300-iter 丢弃式暖機前置，所有尺寸同條件量測。證據：`p1_input_sizes_v2_clockartifact.json`。v3 accuracy 與 v1／v2 完全一致（确定性路径），仅 latency 修正。
3. **ma-no-cg bs1 CV 4.99%**：临界通過（<5% 阈值）。無 cudagraph 稳定器的 autotuned kernel run-to-run 噪声；三值 0.5328／0.5014／0.4829 呈单调下降趋势，可能與 session 间溫度／clock 起態有关。如实記錄。
4. **ro bs32 utilization 跨 session 变異（61.7–76.7%）**：cudagraph replay 的 host 端交錯；latency 本身稳定（CV 3.93%），但 util 取樣波动大。Raw samples 保存。
5. **Autotune "out of resource" 訊息**：inductor 尝试的 triton_mm template 需要 131,072 B shared memory、hardware 上限 101,376 B → 跳過该 choice。这是 inductor 正常行为（選擇較保守但可行的 kernel），非失敗；訊息保留於 log。
6. **Phase 3 0.347 ms vs P1 0.256 ms（同 mode 同模型）**：協議差异——Phase 3 `eval_inference_opt.py` 用較简单的 wall-clock 協議且未控制 clock 状态；P1 用 CUDA events + warm-up 分区 + 记录 sustained clocks（2910 MHz）。两者都是真实量測；P1 協議更嚴格，以 P1 為準。不視為矛盾，但如實標註。
7. **Bench 本体**：3 sessions × 20 cells = **0 errors**，无失败 cell、无 missing row。

## 10. 結論與 P2 就绪判定

**P1 全部七項用戶要求 + 八項補充檢查完成**：

| 用戶要求 | 状态 |
|---|---|
| 1. eager vs 4 compile modes | ✓ §2（5 modes × 4 bs 全矩陣） |
| 2. batch size 1/8/16/32 | ✓ §2 |
| 3. warm-up 與 steady-state 分开 | ✓ §1（zone A/B/C 独立欄位） |
| 4. 三个独立 session | ✓ §3（独立进程、raw data 保存） |
| 5. mean/median/P95/throughput/memory | ✓ §2/§3/§6（+CV、per-session raw） |
| 6. 不同輸入尺寸（区分原架构 vs interpolation 變體） | ✓ §5（interpolation 變體判定為不需要——hook 实证；原架构 as-is） |
| 7. eager vs compiled 全 test set consistency（七項指標） | ✓ §4（0 flips、acc/F1 无损、per-class 1.0；非 bitwise 如实標註） |

**部署建議（P4  will 採用）**：`ms_nose_rot_caug` + `torch.compile(mode="reduce-overhead")` + bs1 serving（0.256 ms／3,774 img/s）；若 throughput 導向則 bs16（14,511 img/s peak）。max-autotune 不建議預設（§7 成本／收益比）。

**P2 可安全開始：是。** 無 blocker——P1 所有產物已驗證、Phase 1–3 唯读未動、P2 所需 fold 模型（`phase3/models/loco_v3_{9}_best.pth`）與 valid 校準資料俱在，不需要重训任何模型。P2 將依用戶兩階段設計執行（4 feature × 3 metric → winner 的 covariance/shrinkage 变體），完整 9-fold LOCO、valid 校準 threshold、與 Phase 3 maha AUROC 0.8798 公平比較。

## 重現指令

```bash
cd /home/emily/Wafer_Defect_Project/project/phase4/src
PY=/home/emily/miniconda3/envs/mmipVLM/bin/python
$PY p1_consistency.py          # 一致性 gate（含 bs1 cold compile ~6 min）
$PY p1_bench.py --session 1    # ~12–15 min（bs8 cold autotune ~259 s）
$PY p1_bench.py --session 2    # ~5 min（warm cache）
$PY p1_bench.py --session 3    # ~5 min（warm cache）
$PY p1_input_sizes.py          # ~2 min（v3：含暖機前置）
$PY p1_aggregate.py            # 汇总 -> p1_inference_validation.{json,csv}
```

**產物清單**：`p1_consistency.{json,log}`、`p1_eager_logits.npy`、`p1_session{1,2,3}_{latency.json,log}`、`p1_input_sizes.json`（v3）+ `_hook_contaminated_v1.{json,log}` + `_v2_clockartifact.json`（證據）、`p1_inference_validation.{json,csv}`、本報告。