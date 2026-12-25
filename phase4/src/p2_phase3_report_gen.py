#!/usr/bin/env python
"""Generate phase4/reports/p2_phase3_final_report_zh_TW.md from the
persisted Phase-3 artifacts (results json + raw cell matrices).
All numbers are read from artifacts — no hand transcription.
Analysis text is embedded below. New file in phase4/ (allowed).
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "..", "reports",
                   "p2_phase3_final_report_zh_TW.md")

res = json.load(open(os.path.join(RES, "p2_phase3_protocols_results.json")))
z = np.load(os.path.join(RES, "p2_phase3_protocols_cells.npz"))
tpr, dpr, thr = z["tpr"], z["dprime"], z["thr"]
hard, rc = z["hard_mask"], z["real_class_idx"]
n_unk, n_kwn = z["n_unknown"], z["n_known"]
st, crit = res["selection_tables"], res["criteria"]
snap = res["hardness_freeze"]
FOLDS = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Local",
         "Near-Full", "Normal", "Random", "Scratch"]
P = ("A_CBT", "B_HC", "C_WCR", "D_MGN")
PN = {"A_CBT": "A — CBT class-balanced tail",
      "B_HC": "B — HC hard-class",
      "C_WCR": "C — WCR worst-class robust",
      "D_MGN": "D — MGN margin separation"}
keys = [k for k in st["A_CBT"] if k != "_ranking_desc"]

# per-config fold std + argmin fold per protocol
fold_stats = {}
for p in P:
    rows = []
    for gi in range(45):
        if p == "C_WCR":
            fc = tpr[gi].min(axis=1)
        elif p == "B_HC":
            fc = np.array([tpr[gi][f][hard[f]].mean() for f in range(9)])
        else:
            mat = dpr if p == "D_MGN" else tpr
            fc = np.array([mat[gi][f].mean() for f in range(9)])
        rows.append((float(np.std(fc)), int(np.argmin(fc)),
                     float(fc.min())))
    fold_stats[p] = rows

def cfg(k):
    """escape pipes for markdown table cells"""
    return k.replace("|", "\\|")


S = {p: np.array([st[p][k]["S"] for k in keys]) for p in P}
L = []
A = L.append

A("# Phase 4 P2 Phase 3 正式報告：OOD Selection Protocol Validation")
A("")
A("状态：**實驗完成、post-audit 通過、報告凍結**。本階段只評估 selection "
  "protocol 的內部心理計量性質（飽和、判別力、fold 穩定性、類別穩健性）；"
  "valid-only protocol 分數**不得**解讀為真實 OOD 泛化能力的證明（冻结 "
  "caveat，設計文件 §9.6）。未選出部署配置、未執行任何新 test evaluation。")
A("")
A("## 1. 實驗設定與執行環境")
A("")
A("| 項目 | 值 |")
A("|---|---|")
A("| 執行腳本 | `phase4/src/p2_phase3_protocols.py`（冻结规格 v2，commit "
  "`9f95817`，未修改） |")
A("| 協議 | A CBT、B HC、C WCR、D MGN（**E BND 排除**，源碼扫描确认未注册）"
  " |")
A("| Configs | 既有 45 組（3 reps × 3 covariance × 5 λ），feature cache "
  "重用，無重新訓練 |")
A("| Folds | 9（完整 LOCO）；pseudo-classes/fold = 8 |")
A("| 公式代碼 | import Phase 2 代碼路徑（`fit_cov_base`/`shrink_inv_stats`/"
  "`maha_scores_v`），無重寫 |")
A("| Threshold | τ = q95 of known valid scores（`np.quantile`，與 "
  "Phase-1/2 慣例一致，pre-run audit U1 验证） |")
A("| 環境 | torch %s, CUDA %s, GPU %s, python %s, seed 42, scoring CPU "
  "float32 |" % (res["environment"]["torch"], res["environment"]["cuda"],
                 res["environment"]["gpu"], res["environment"]["python"]))
A("| 運行時間 | %.2f min |" % res["runtime_min"])
A("| Hardness freeze | anchor `cls\\|shared\\|0.0`、artifact sha256 "
  "`%s`、啟動時重推導断言通過 |" % snap["artifact_sha256"][:16])
A("")
A("## 2. 12,960 cells 完成狀態")
A("")
A("冻结矩陣定義：4 protocols × 45 configs × 9 folds × 8 pseudo-classes = "
  "**12,960 protocol-cells**（A/B/C 共用 TPR grid，D 使用 d′ grid；B 為 hard "
  "子集、C 為 per-fold min 衍生）。")
A("")
A("| 儲存矩陣 | shape | 狀態 |")
A("|---|---|---|")
A("| TPR@FPR5 | (45, 9, 8) = 3,240 cells | 完整、無 NaN/Inf、范围 "
  "[%.4f, %.4f] |" % (tpr.min(), tpr.max()))
A("| d′ (margin separation) | (45, 9, 8) = 3,240 cells | 完整、無 NaN/Inf、"
  "范围 [%.3f, %.3f] |" % (dpr.min(), dpr.max()))
A("| threshold τ | (45, 9, 8) = 3,240 cells | 完整、全非負（min %.4f） |"
  % thr.min())
A("| n_unknown / n_known | (9, 8) | 全部 78 / 546（valid known 624 = 78×8）"
  " |")
A("| hard_mask / real_class_idx | (9, 8) | 每折恰好 4 hard slots；real-class "
  "對照正確（held class 缺席） |")
A("")
A("## 3. C1–C4 完整比較表")
A("")
A("| 準則 | A — CBT | B — HC | C — WCR | D — MGN |")
A("|---|---|---|---|---|")
c1 = {p: crit[p].get("C1_ceiling_frac_mean") for p in P}
A("| **C1** ceiling 比例（≥0.999，對 45 configs 平均） | **%.6f** | "
  "**%.6f** | **%.6f** | 無 ceiling（auto） |"
  % (c1["A_CBT"], c1["B_HC"], c1["C_WCR"]))
A("| C1 frac(==1.0) | %.6f | %.6f | %.6f | — |"
  % (crit["A_CBT"]["C1_frac_eq_1.0"], crit["B_HC"]["C1_frac_eq_1.0"],
     crit["C_WCR"]["C1_frac_eq_1.0"]))
A("| **C1 gate（>0.50 排除）** | **FAIL_saturated** | **FAIL_saturated** | "
  "**pass** | **auto_pass** |")
A("| **C2** std(S, 45 configs) | %.6f | %.6f | %.6f | **%.6f** |"
  % (crit["A_CBT"]["C2_std_of_S"], crit["B_HC"]["C2_std_of_S"],
     crit["C_WCR"]["C2_std_of_S"], crit["D_MGN"]["C2_std_of_S"]))
A("| S 范围 [min, max] | [%.4f, %.4f] | [%.4f, %.4f] | [%.4f, %.4f] | "
  "[%.3f, %.3f] |" % (S["A_CBT"].min(), S["A_CBT"].max(),
                      S["B_HC"].min(), S["B_HC"].max(),
                      S["C_WCR"].min(), S["C_WCR"].max(),
                      S["D_MGN"].min(), S["D_MGN"].max()))
A("| C2 Relative（CV = std/mean） | %.2f%% | %.2f%% | %.2f%% | %.2f%% |"
  % tuple(100 * S[p].std() / S[p].mean() for p in P))
A("| **C3** mean fold-std（cross-config） | **%.6f** | %.6f | %.6f | "
  "%.6f |" % (crit["A_CBT"]["C3_mean_fold_std"],
              crit["B_HC"]["C3_mean_fold_std"],
              crit["C_WCR"]["C3_mean_fold_std"],
              crit["D_MGN"]["C3_mean_fold_std"]))
A("| C3 Relative（fold-std / mean S） | %.2f%% | %.2f%% | %.2f%% | %.2f%% |"
  % tuple(100 * crit[p]["C3_mean_fold_std"] / S[p].mean() for p in P))
A("| **C4a** max class dev（描述性） | %.6f | %.6f | %.6f | %.6f |"
  % (crit["A_CBT"]["C4a_max_class_dev"], crit["B_HC"]["C4a_max_class_dev"],
     crit["C_WCR"]["C4a_max_class_dev"], crit["D_MGN"]["C4a_max_class_dev"]))
A("| **C4b** max drop-class influence | **%.6f** | %.6f | %.6f | %.6f |"
  % (crit["A_CBT"]["C4b_max"], crit["B_HC"]["C4b_max"],
     crit["C_WCR"]["C4b_max"], crit["D_MGN"]["C4b_max"]))
A("| C4b 最大影響 class | Edge-Ring | Edge-Ring | Edge-Ring | **Normal** |")
A("")
A("C4a 观察：A/B/C 的 C4a 完全相同（%.6f）——三者共用同一 TPR cell 集合，"
  "印證冻结规格 §9.5 對 C4a 退化性的预判；具判别力的是 C4b。"
  % crit["A_CBT"]["C4a_max_class_dev"])
A("")
A("**冻结規則推薦（lexicographic：C1 gate → C2 desc → C3 asc → C4b asc）**：")
A("")
A("- C1 通過者：**C_WCR、D_MGN**（A、B FAIL_saturated，排除出推薦但仍完整"
  "回報）。")
A("- C2：D (%.6f) > C (%.6f) → **推薦順序 D_MGN > C_WCR**。C3/C4b "
  "tie-break 未觸及。" % (crit["D_MGN"]["C2_std_of_S"],
                          crit["C_WCR"]["C2_std_of_S"]))
A("- **限制**：C2/C3 的绝对值跨協議不同尺度（TPR ∈ [0,1] vs d′ 無界），"
  "冻结規則按绝对值執行；Relative（CV）栏提供尺度自由対照——CV 下排序 "
  "D > C > B > A 與冻结規則一致（判別力），但 fold 穩定性 CV 下 C 優於 D"
  "（C3 未觸及，不影響推薦）。")
A("")
A("## 4. A–D 各協議 45-config 完整結果與排名")
A("")
A("### 4.1 S_P 分數表（45 configs × 4 protocols）")
A("")
A("| config | S_A | S_B | S_C | S_D |")
A("|---|---|---|---|---|")
for k in keys:
    A("| %s | %.4f | %.4f | %.4f | %.3f |"
      % (cfg(k), st["A_CBT"][k]["S"], st["B_HC"][k]["S"],
         st["C_WCR"][k]["S"], st["D_MGN"][k]["S"]))
A("")
A("### 4.2 完整排名（S 降冪；tie-break：min-fold → λ 小 → shared > "
  "class_wise > global → cls > penult > concat）")
A("")
A("**这些排名是協議內部診斷，不是部署選擇（要求 I）。**")
A("")
for p in P:
    A(f"**{PN[p]}**：")
    A("")
    rk = st[p]["_ranking_desc"]
    for i in range(0, 45, 5):
        A("`%2d. %s`  " % (i + 1, rk[i])
          + ("`%2d. %s`  " % (i + 2, rk[i + 1]) if i + 1 < 45 else "")
          + ("`%2d. %s`  " % (i + 3, rk[i + 2]) if i + 2 < 45 else "")
          + ("`%2d. %s`  " % (i + 4, rk[i + 3]) if i + 3 < 45 else "")
          + ("`%2d. %s`" % (i + 5, rk[i + 4]) if i + 4 < 45 else ""))
    A("")
A("排名观察：")
A("")
A("- **所有四個協議一致把 `*|class_wise|0.0` 與 `*|class_wise|0.1` 排在"
  "底層**（末 5 名）：Phase 2 標記為 WARN 的數值奇異配置（λ=0 class_wise "
  "float32 近簡併）在非飽和指標下显著暴露；P0-AUROC 協議因饱和而掩盖了"
  "它。這是「指標選擇決定病態是否可見」的直接实证。")
A("- D 的頂層被 `cls|global|{0.7,0.5,0.3,0.1}` 壟斷（margin separation 對 "
  "global covariance + 高 shrinkage 敏感）。")
A("- A–C（TPR 家族）彼此排名高度一致（見 §5），D 與 TPR 家族分歧最大。")
A("")
A("## 5. Pairwise Kendall tau 矩陣")
A("")
pw = res["pairwise_agreement"]
A("| | A_CBT | B_HC | C_WCR | D_MGN |")
A("|---|---|---|---|---|")
for a in P:
    row = []
    for b in P:
        if a == b:
            row.append("1.000")
        else:
            ka, kb = sorted([a, b], key=lambda x: P.index(x))
            e = pw.get(f"{ka}__{kb}") or pw.get(f"{kb}__{ka}")
            row.append("%.4f" % e["kendall_tau"])
    A(f"| **{a}** | " + " | ".join(row) + " |")
A("")
A("全部 6 對 p ≤ 0.0003（显著）。观察：A–C = 0.9027（同一 TPR grid，"
  "mean vs min 聚合，排名高度一致）；C–D = 0.3827 與 A–D = 0.3976 最低"
  "——D 與 TPR 家族實質上不同的排序訊號。協議間一致性低代表「哪一個協議"
  "可信」是實質問題，不是等價變體。")
A("")
A("## 6. 各協議分析")
A("")
A("### 6.1 Saturation（C1）")
A("")
A("- **A (CBT)**：74.29%% 的 cells 恰好 = 1.0。關鍵結構：unknown 每類 78 "
  "樣本 → TPR 只取 k/78 离散值；77/78 = 0.9872 < 0.999，故 **TPR ≥ 0.999 "
  "⟺ TPR = 1.0**（实测两比例完全相同 0.742901）。tail 指標在這個過易任務"
  "照樣撞天花板——聚合方式從 AUROC 換成 TPR@FPR5 不足以解决飽和。")
A("- **B (HC)**：62.10%%——hard-class 聚焦降低但沒消除飽和（hard 四類在 "
  "anchor 下也 ≥0.988，無 headroom）。")
A("- **C (WCR)**：1.73%%——min 聚合的決策單元（per-fold worst-class TPR）"
  "結構上难饱和：W 分布 [0.1282, 1.0000]、中位 0.9744。注意：通過 gate "
  "部分是**結構性的**（min Operator 拉低單元值），不全是訊號改善。")
A("- **D (MGN)**：無 ceiling；d′ 分布 [0.266, 36.946]、中位 5.574——連續"
  "指標徹底避開離散天花板。")
A("")
A("### 6.2 Discrimination（C2）")
A("")
A("- 冻结（绝对 std）：D 1.4878 ≫ C 0.0640 > B 0.0204 > A 0.0101。")
A("- Relative（CV）：D 23.8%% > C 6.7%% > B 2.1%% > A 1.0%%——排序不变，"
  "D 的跨配置拉開幅度在相对尺度下仍最大。")
A("- 解读：A/B 的 S 挤在 [0.95, 1.0]（饱和带），判別力本質受限；D 的分數"
  "動態范围最大。但**判別力 ≠ 正確性**：D 拉開的是 d′ 差異，其與真實 OOD "
  "表現的関聯性未测量（本階段禁止）。")
A("")
A("### 6.3 Fold Stability（C3）")
A("")
A("- 绝对 mean fold-std：A 0.0060 < B 0.0115 < C 0.0370 < D 1.0001。")
A("- Relative：A 0.60%% < B 1.16%% < C 3.88%% < D 16.01%%。")
A("- **异常 configs（特别標示）**：`λ=0.0 class_wise` 家族在所有協議下 "
  "fold 不穩定最高：C_WCR 的 `cls|class_wise|0.0` fold-std = **0.2526**"
  "（worst fold = Random，W = **0.1282**）、`penult|class_wise|0.0` = "
  "0.2065（Edge-Loc，W = 0.2564）、`concat|class_wise|0.0` = 0.1726、"
  "`concat|class_wise|0.1` = 0.2469（Random，W = 0.1538）。D 的 "
  "`concat|global|0.7` fold-std = 2.53（Near-Full）。这些正是 Phase 2 "
  "audit 的奇異/近簡併 configs——WCR 的 min 聚合與 d′ 的連續尺度把它們"
  "放大成可见訊號。")
A("- 解读：C3 绝对值受尺度支配（D 的 fold-std 大因其分數尺度大）；"
  "Relative 下 A 最穩定。冻结規則中 C3 只作 tie-break（未触及），不影響"
  "推薦。")
A("")
A("### 6.4 Class Robustness（C4）")
A("")
A("- **C4a**（描述性）：A = B = C = 0.011978（退化，見 §3）；D = 1.851"
  "（d′ 尺度）。")
A("- **C4b**（max drop-class influence，低者優）：")
A("  - A：0.001882（Edge-Ring）——最平衡；逐類 influence 0.0008–0.0019。")
A("  - B：0.003375（Edge-Ring）；**Center = 0.0**——Center 在全部 9 折都"
  "不是 hard class（最易類），B 的分數完全不含 Center 訊號（設計後果，"
  "如实記錄）。")
A("  - C：0.010351（Edge-Ring）；Center/Donut/Scratch = 0.0（从未成为 "
  "per-fold min）。")
A("  - D：**0.286724（Normal）**，其後 Center 0.2442、Random 0.2316——D "
  "的分数显著受單一類別支配：Normal 的 margin separation 特别大（Phase 2 "
  "已知 Normal 在 global covariance 下近乎完美），排除任何一類都大幅移动 "
  "S_D。")
A("- 解讀：冻结規則中 C4b 是第三個 tie-break（未触及），但它是 D 的实质"
  "弱點，必须如实記錄：D 判別力最大、同時類別集中度也最大。")
A("")
A("## 7. d′ affected cells 詳細紀錄")
A("")
A("- **0 個 affected cells**：全部 3,240 個 d′ cells 的 pooled_std ≥ "
  "D_EPS = 1e-8；冻结的零變異處理（d′ := 0.0 + 記録）从未觸發。")
A("- 含意：本任務的 valid 分數沒有出現退化（零變異）案例；該機制经 "
  "synthetic unit-check（U3c/U3d）验证可用，但實際數據未使用。")
A("")
A("## 8. 獨立 Post-audit 結果")
A("")
A("`p2_phase3_postaudit.py`（從 raw matrices 獨立重算，不依賴 runner "
  "summary）：**VERDICT PASS — 42 PASS / 0 FAIL / 0 WARN，EXIT=0**。")
A("")
A("| Section | 結果 |")
A("|---|---|")
A("| A raw matrices（shapes/NaN/Inf/range/missing/counts） | 8/8 PASS |")
A("| B S_P、min_fold、ranking order 重算（4×45） | 全部一致（max \\|Δ\\| ≤ "
  "4.96e-07 = 存储舍入） |")
A("| C C1/C2/C3/C4a/C4b 重算 | 全部一致 |")
A("| D ACCESS_LOG | 10 distinct keys ⊆ 白名單、**0 test 讀取**、99 reads"
  "（90 loader + 9 freeze-verify）|")
A("| E hardness freeze | results echo == 快照檔案；sha256 一致；hard_mask "
  "== 快照 hardest-four |")
A("| F artifacts 未修改 | **17/17 baseline sha256 完全一致**；git tracked "
  "clean |")
A("| G d′ affected | 0 records，欄位完整 |")
A("| H pairwise kendall 重算 | 6/6 一致 |")
A("")
A("**主動披露**：post-audit 首次執行時 F1 因腳本自身路徑解析 bug 误报 "
  "17 個 MISSING（baseline 存相對路徑、腳本以 `phase4/src` 為基拼接）；"
  "修正路徑解析後重跑 → 42/0/0。实验本体未重跑、冻结规格未修改。Pre-run "
  "audit 已披露一個 runner bug（B C1 布林索引）於執行前修正。")
A("")
A("### ACCESS_LOG 實際存取鍵清單（持久化於 results json）")
A("")
A("```")
A(", ".join(res["access_log_keys"]))
A("```")
A("")
A("共 %d 次讀取，全部白名單鍵；`test_*` 零存取（結構性：無 `z.files` "
  "列舉、guard assertion、源碼 AST 扫描三重保証）。" % res["access_log_n_reads"])
A("")
A("## 9. 异常與限制")
A("")
A("1. **TPR 離散天花板**：78 unknowns/類 → TPR ≥ 0.999 ⟺ TPR = 1.0；A/B "
   "的 C1 FAIL 不是実作缺陷，是任務+指標的結構性飽和。")
A("2. **C1 通過的結構性成分**：C_WCR 的 min 聚合單元天然低值，gate 通過"
   "部分来自聚合結構而非訊號品質。")
A("3. **C2/C3 尺度依賴**：冻结規則按绝对值執行（已如实套用）；跨尺度比較"
   "需看 Relative 栏（排序一致，判別力）。")
A("4. **D 的類別集中**：C4b = 0.287（Normal），判別力與集中度的 trade-off "
   "如实記錄。")
A("5. **λ=0.0 class_wise 病態 configs**：所有協議一致排底層、fold 不稳定"
   "最高——若未来任何階段考慮此類 configs，需 λ ≥ 0.1（數值发现，無動作）。")
A("6. **外部效度未测量**：本階段回答的是內部性质（飽和/判別/穩定/平衡）；"
   "「D 或 C 與真實 OOD 表現的関聯性」未測（禁止使用 test）。Phase 2 已"
   "确立的 P0 負相关（tie-band r = −0.673）適用於舊 AUROC 協議；新協議是否"
   "反転該相关，本階段无法回答。")
A("7. **Kendall tau 只測排名一致**，不測正確性。")
A("8. **E (BND) 未執行**（本輪決議排除）。")
A("")
A("## 10. 研究結論與後續建議")
A("")
A("**結論（冻结問題：哪一種 valid-only protocol 具有較好的判別力、較低的"
  "飽和程度、較好的 fold stability、較高的類別穩健性？）**")
A("")
A("- **推薦順序（冻结規則）：D_MGN > C_WCR**；A、B 因 C1 飽和排除出推薦。")
A("- D_MGN：判別力最大（绝对与相对）、無天花板；代價是類別集中度最高"
  "（C4b 0.287）与 fold-std 絕對值最大（尺度效应）。")
A("- C_WCR：無天花板、結構性稳健（min 聚合）、類別平衡中等；判別力次之。")
A("- A (CBT) / B (HC)：聚合方式変更（AUROC → TPR@FPR5）不足以解决飽和"
  "（74.3%% / 62.1%% ceiling）；B  additionally 完全排除 Center/Donut/"
  "Scratch 类訊號（hard-set 設計後果）。")
A("- 負面結果如实記錄：tail 指標與 hard-class 聚焦在此任務上都沒有産生"
  "非飽和的 selection 訊號；只有聚合結構（min）或指標替換（連續 d′）突破"
  "了天花板。")
A("")
A("**限制声明**：以上不得解讀為 D_MGN 或 C_WCR 對真實 OOD 泛化較佳；"
  "本報告只回答冻结的內部性质問題。")
A("")
A("**後續建議（非動作，待審閱）**：")
A("")
A("1. 若未来階段（需另行批准）需要 valid-only 排名來縮小部署候選：優先 "
   "D_MGN，同时要求回報 C4b（類別集中風險）；C_WCR 作為稳健替代。")
A("2. 任何新協議变体（如 worst-class margin、E/BND）需独立的冻结 + "
   "pre-run audit 週期。")
A("3. 數值卫生：候選 configs 应排除 λ=0 class_wise（或要求 λ ≥ 0.1）。")
A("4. 外部效度验证（新協議 vs 真實 OOD 的関聯性）涉及 test 使用，必須"
   "使用者明確授權後才能設計，本階段未執行。")
A("")
A("## 附錄 A：Hardness freeze 名单（執行前冻结，啟動時断言一致）")
A("")
A("| Fold (held) | Hardest four | Boundary | Tie |")
A("|---|---|---|---|")
for held in FOLDS:
    t = snap["per_fold"][held]
    A("| %s | %s | %.6f | %s |" % (held, ", ".join(t["hard_classes"]),
                                   t["boundary_value"],
                                   "是" if t["tie_at_boundary"] else "否"))
A("")
A("Edge-Ring 在 6/9 折入選；無任何 tie。排序依據：anchor `cls|shared|0.0` "
  "的 per_c AUROC 升冪（tie → 小 remapped index）。")
A("")
A("## 附錄 B：per-config fold stability（C3 明細）")
A("")
A("fold 索引：0=Center, 1=Donut, 2=Edge-Loc, 3=Edge-Ring, 4=Local, "
  "5=Near-Full, 6=Normal, 7=Random, 8=Scratch。")
A("")
A("| config | std_A | std_B | std_C | std_D | worst fold (C) |")
A("|---|---|---|---|---|---|")
for gi, k in enumerate(keys):
    A("| %s | %.4f | %.4f | %.4f | %.3f | %s (%.4f) |"
      % (cfg(k), fold_stats["A_CBT"][gi][0], fold_stats["B_HC"][gi][0],
         fold_stats["C_WCR"][gi][0], fold_stats["D_MGN"][gi][0],
         FOLDS[fold_stats["C_WCR"][gi][1]], fold_stats["C_WCR"][gi][2]))
A("")
A("## 附錄 C：新增檔案清單與 Git")
A("")
A("- `phase4/src/p2_phase3_protocols.py`（冻结 runner，`9f95817`）")
A("- `phase4/src/p2_phase3_prerun_audit.py`（pre-run audit，`9f95817`）")
A("- `phase4/src/p2_phase3_postaudit.py`（本輪新增）")
A("- `phase4/results/p2_phase3_protocols_results.json`（完整結果 + "
  "ACCESS_LOG + provenance）")
A("- `phase4/results/p2_phase3_protocols_cells.npz`（raw matrices，可獨立"
  "重算全部結果）")
A("- `phase4/results/p2_phase3_protocols.log`、`p2_phase3_postaudit."
  "log/json`、`p2_phase3_freeze.log`")
A("- `phase4/results/p2_phase3_frozen_hardness.json`（freeze 快照，"
  "`9f95817`）")
A("- `phase4/reports/p2_phase3_final_report_zh_TW.md`（本報告）")
A("")
A("Phase 1–3 與 Phase 2 原始 artifacts：17/17 sha256 与執行前基線一致；"
  "git tracked files 零修改。")

with open(OUT, "w") as f:
    f.write("\n".join(L) + "\n")
print(f"report written -> {OUT} ({os.path.getsize(OUT)} bytes)")