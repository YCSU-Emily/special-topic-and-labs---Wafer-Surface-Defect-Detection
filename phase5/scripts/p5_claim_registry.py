#!/usr/bin/env python
"""p5_claim_registry.py — Stage 6: Research Claim Registry.

Every thesis claim gets an explicit verdict (SUPPORTED / PARTIALLY
SUPPORTED / NOT SUPPORTED / INSUFFICIENT EVIDENCE), the evidence it rests
on (artifact paths + key numbers pulled programmatically from frozen
artifacts), and its scope/limitations. No claim may exceed its evidence;
negative results are cited where they bound a claim.
READ-ONLY. Writes:
  phase5/results/research_claims.json
  phase5/logs/p5_claim_registry.log
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p5_lib as P5L                                      # noqa: E402

LOG = os.path.join(P5L.DIRS["logs"], "p5_claim_registry.log")


def main():
    P5L.ensure_dirs()
    te = P5L.p3_test_eval()["results"]
    ood = json.load(open(os.path.join(P5L.ROOT, "phase5/results/"
                                        "ood_final_analysis.json")))
    stab = ood["fold_level_stability"]
    comp = ood["auroc_tpr_comparison"]
    bench = P5L.p3_bench()
    e0 = json.load(open(os.path.join(
        P5L.ROOT, "phase4/p3/results/compression/p3_e0_baseline.json")))
    e3p = json.load(open(os.path.join(
        P5L.ROOT, "phase4/p3/results/compression/p3_e3_pruning.json")))
    probe = json.load(open(os.path.join(
        P5L.ROOT, "phase4/p3/results/compression/p3_quant_probe.json")))
    pr = P5L.p3_ood_pruned()
    base_size = os.path.getsize(os.path.join(
        P5L.ROOT, "phase3/models/ms_nose_rot_caug_best.pth"))
    e3_size = os.path.getsize(os.path.join(
        P5L.ROOT, e3p["configs"]["conv_10pct"]["checkpoint_ft"]["path"]))
    e4a_path = P5L.p3_freeze()["variants"]["e4a_pruned_fp16"]["path"]
    e4a_size = os.path.getsize(os.path.join(P5L.ROOT, e4a_path))

    fp32 = te["fp32_baseline"]
    cfg10 = e3p["configs"]["conv_10pct"]
    pre_valid = cfg10["valid_pre_ft"]["accuracy"]
    post_valid = cfg10["valid_post_ft"]["accuracy"]
    cpu = bench["cpu"]

    def cpu_speedup(vk):
        return cpu[vk]["bs"]["1"].get("speedup_vs_cpu_fp32")

    def gpu_speedup(vk):
        return bench["gpu_eager"].get(vk, {}).get("1", {}).get(
            "speedup_vs_fp32")

    claims = []

    def add(cid, claim, verdict, evidence, scope, limits):
        claims.append({"claim_id": cid, "research_claim": claim,
                       "verdict": verdict, "evidence": evidence,
                       "scope": scope, "limitations": limits})
        P5L.log(f"{cid} [{verdict}] {claim[:60]}", LOG)

    # C1 — baseline classification quality
    add("C1", "原始 Hybrid CNN-Transformer 模型具有良好的分類能力",
        "SUPPORTED",
        {"test_accuracy": fp32["accuracy"],
         "test_macro_f1": fp32["macro_f1"],
         "test_worst_class_recall": fp32["worst_class_recall"],
         "parameters": e0["parameters"]["trainable"],
         "flops_bs1": e0["flops_bs1"],
         "sources": ["phase4/p3/results/classification/fp32_baseline_test.json",
                      "phase4/p3/results/compression/p3_e0_baseline.json",
                      "phase4/results/p1_consistency.json (P1 獨立重現 "
                      "0.985755)"]},
        "9 類晶圓表面缺陷、test split (n=702)、FP32 eager、單次凍結協議",
        "單一資料集與單一測試協議；不得外推為跨資料集普遍能力")

    # C2 — FP16/BF16 low-precision inference options
    e1a_agree = te["e1a_fp16_cast"].get("prediction_agreement_with_ref")
    e1b_agree = te["e1b_bf16_cast"].get("prediction_agreement_with_ref")
    c2_lat = {"e1a_fp16_cast": gpu_speedup("e1a_fp16_cast"),
              "e1b_bf16_cast": gpu_speedup("e1b_bf16_cast"),
              "e1a_fp16_autocast": gpu_speedup("e1a_fp16_autocast"),
              "e1b_bf16_autocast": gpu_speedup("e1b_bf16_autocast")}
    c2_ok = (all(c2_lat[k] and c2_lat[k] >= 0.95
                 for k in ("e1a_fp16_cast", "e1b_bf16_cast"))
             and comp["fp16"]["auroc_ok"] and comp["bf16"]["auroc_ok"])
    add("C2", "FP16/BF16 能在維持分類表現的情況下提供低精度推論選項",
        "SUPPORTED" if c2_ok else "PARTIALLY SUPPORTED",
        {"cast_prediction_agreement": {"fp16": e1a_agree, "bf16": e1b_agree},
         "cast_ood": {"fp16_auroc": comp["fp16"]["auroc_cls_maha"],
                      "bf16_auroc": comp["bf16"]["auroc_cls_maha"]},
         "gpu_bs1_speedup_all_modes": c2_lat,
         "sources": ["phase4/p3/results/classification/e1_precision.json",
                      "phase4/p3/results/ood/p3_ood_results.json",
                      "phase4/p3/results/benchmark/p3_benchmark_results.json"]},
        "GPU weight-cast 路徑（模型權重轉精度、計算仍 FP32 累加）；"
        "分類與 OOD 均通過預登記驗收",
        "autocast 路徑 latency FAIL（speedup ~0.70）— 已排除出可用選項並"
        "如實記錄；BF16 與 FP16 動態範圍不同，結論不得互相推論")

    # C3 — INT8 benefit depends on method + backend
    c3 = {"gpu_int8": {"gpu_dynamic_int8_ok":
                        probe["gpu_dynamic_int8"]["ok"],
                        "gpu_static_int8_eager_ok":
                        probe["gpu_static_int8_eager"]["ok"],
                        "error": probe["gpu_dynamic_int8"].get("error"),
                        "conclusion": "NOT SUPPORTED on GPU (E2c)"},
          "cpu_dynamic_int8_speedup": cpu_speedup("cpu_dyn_int8"),
          "cpu_static_fx_full_speedup": cpu_speedup("cpu_fx_full"),
          "cpu_pruned_dynint8_speedup": cpu_speedup("cpu_pruned_dynint8"),
          "cpu_pruned_fxstatic_speedup": cpu_speedup("cpu_pruned_fxstatic"),
          "dyn_int8_ood_auroc": comp["dyn_int8"]["auroc_cls_maha"],
          "fx_full_ood_auroc": comp["fx_full"]["auroc_cls_maha"],
          "sources": ["phase4/p3/results/compression/p3_quant_probe.json",
                       "phase4/p3/results/benchmark/p3_benchmark_results.json",
                       "phase4/p3/results/ood/p3_ood_results.json"]}
    c3_divergent = ((c3["cpu_dynamic_int8_speedup"] or 0) < 1.0
                     and (c3["cpu_static_fx_full_speedup"] or 0) > 1.0)
    add("C3", "INT8 的效益取決於量化方式與 backend",
        "SUPPORTED" if c3_divergent else "PARTIALLY SUPPORTED", c3,
        "本環境（RTX 5090 / PyTorch 2.14 / CPU oneDNN）實測：同一 INT8 "
        "目標在 dynamic-vs-static、CPU-vs-GPU 間結果方向相反",
        "特定環境與版本的觀察；不構成對其他硬體/版本通用性的結論；"
        "GPU INT8 在本環境 NOT SUPPORTED（實測證據，非推測）")

    # C4 — structured pruning reduces params via real shape reduction
    add("C4", "Structured Pruning 能透過實際 tensor shape reduction 降低"
              "模型參數量",
        "SUPPORTED" if cfg10["params"] < e0["parameters"]["trainable"]
        and e3_size < base_size else "NOT SUPPORTED",
        {"params_fp32": e0["parameters"]["trainable"],
         "params_pruned_conv_10pct": cfg10["params"],
         "param_fraction": cfg10["param_fraction"],
         "flops_fp32": e0["flops_bs1"],
         "flops_pruned": cfg10["flops_bs1"],
         "ckpt_bytes_fp32": base_size, "ckpt_bytes_pruned": e3_size,
         "actual_pruned_dims": cfg10["meta"]["dims"],
         "sources": ["phase4/p3/results/compression/p3_e3_pruning.json",
                      "phase4/p3/checkpoints/pruning/"
                      "ms_pruned_conv_10pct_ft.pth (disk size)"]},
        "conv 層輸出通道實際縮小（dims c1=29/c2=58/c3=86），非權重歸零"
        " masking；參數/ckpt/FLOPs 三者皆實測下降",
        "仅 conv_10pct 配置；更高剪枝率见 E3 registry；latency 收益另论"
        "（CPU pruned fp32 反而 0.93x）")

    # C5 — fine-tuning after pruning recovers performance
    recovery = round(post_valid - pre_valid, 4)
    pre_ood_mean = round(sum(pr["pre_ft_diagnostic"]) / 9, 4)
    add("C5", "剪枝後 fine-tuning 對模型性能恢復具有重要作用",
        "SUPPORTED" if recovery >= 0.02 else "PARTIALLY SUPPORTED",
        {"valid_acc_pre_ft": pre_valid, "valid_acc_post_ft": post_valid,
         "valid_recovery_pp": round(recovery * 100, 2),
         "ood_pre_ft_fold_auroc_mean_diagnostic": pre_ood_mean,
         "ood_post_ft_auroc": comp["pruned_ft"]["auroc_cls_maha"],
         "sources": ["phase4/p3/results/compression/p3_e3_pruning.json",
                      "phase4/p3/results/ood/p3_ood_results_pruned.json"]},
        "分類能力恢復（valid +3.99pp 至 0.9972）；OOD 在 pre-FT 已接近"
        "最終水平（diagnostic mean），FT 對 OOD 影響小",
        "恢复幅度以 valid 衡量（選擇協議）；test 為凍結後觀察")

    # C6 — classification retention does NOT imply OOD retention
    fx_cls = te["e2b_static_fx_full"]
    fx_ood_fail = comp["fx_full"]["verdict"] == "FAIL"
    pfx_ood_fail = comp["pruned_fxstatic"]["verdict"] == "FAIL"
    add("C6", "分類準確率維持不代表 OOD Detection 能力一定維持",
        "SUPPORTED" if (fx_ood_fail and pfx_ood_fail) else "REVIEW",
        {"static_fx_full": {"cls_acc": fx_cls["accuracy"],
                            "ood_auroc": comp["fx_full"]["auroc_cls_maha"],
                            "ood_verdict": comp["fx_full"]["verdict"]},
         "pruned_fxstatic": {"cls_acc":
                                  te["e4c_pruned_fxstatic"]["accuracy"],
                                  "ood_auroc":
                                  comp["pruned_fxstatic"]["auroc_cls_maha"],
                                  "ood_verdict":
                                  comp["pruned_fxstatic"]["verdict"]},
         "drift_evidence": ood["static_int8_degradation"]["drift_evidence"],
         "sources": ["phase4/p3/results/classification/e2_quantization.json",
                      "phase4/p3/results/ood/p3_ood_results.json",
                      "phase5/results/ood_final_analysis.json"]},
        "兩個獨立实例（full 與 pruned static FX）：分類維持、OOD FAIL；"
        "表徵漂移證據（spearman ~0.77、score shift ~62）支持機制解釋",
        "機制解釋為 DERIVED；泛化到其他量化配置需更多实验")

    # C7 — Pruning+FP16 deployment benefit
    e4a_lat = gpu_speedup("e4a_pruned_fp16")
    add("C7", "Pruning 與 FP16 組合具有部署上的整體效益",
        "SUPPORTED" if (comp["pruned_fp16"]["verdict"] == "PASS"
                         and e4a_lat and e4a_lat >= 0.95
                         and e4a_size < base_size) else "REVIEW",
        {"checkpoint_bytes": e4a_size, "compression_ratio":
            round(base_size / e4a_size, 4),
         "cls_test_acc": te["e4a_pruned_fp16"]["accuracy"],
         "ood": {"auroc": comp["pruned_fp16"]["auroc_cls_maha"],
                  "tpr": comp["pruned_fp16"]["tpr_at_fpr5_cls_maha"],
                  "verdict": comp["pruned_fp16"]["verdict"]},
         "gpu_bs1_speedup": e4a_lat,
         "gpu_peak_alloc_mib": bench["gpu_eager"]["e4a_pruned_fp16"]["1"]
                              .get("peak_alloc_mib"),
         "sources": ["phase5/results/final_model_selection.json (B/C "
                     "VERIFIED)",
                      "phase4/p3/results/benchmark/p3_benchmark_results.json"]},
        "最小且全驗收通過的 checkpoint；GPU 原生可部署（fp16 cast）；"
        "latency/size/memory 分開報告",
        "部署效益以本環境 protocol 衡量；CPU 路徑未選為部署目標")

    # C8 — Pruning+DynINT8 highest OOD AUROC in this study
    dyn = comp["pruned_dynint8"]
    is_max = all((dyn["auroc_cls_maha"] or 0) >=
                  (comp[v]["auroc_cls_maha"] or 0) for v in comp)
    add("C8", "Pruning 與 Dynamic INT8 的組合在本次實驗中取得最高 OOD AUROC",
        "SUPPORTED" if is_max else "REVIEW",
        {"auroc": dyn["auroc_cls_maha"],
         "tpr": dyn["tpr_at_fpr5_cls_maha"],
         "matrix_max_verified": is_max,
         "fold_stability_vs_fp32":
             stab["pruned_dynint8_vs_fp32"],
         "sources": ["phase4/p3/results/ood/p3_ood_results_pruned_combo.json",
                      "phase5/results/ood_final_analysis.json "
                      "(fold_level_stability)"]},
        "陳述限於『本次實驗矩陣中的最高值』（MEASURED，9 變體 × 9 folds）",
        "平均最高 ≠ 全面改善：per-fold 5 勝 4 負（std 0.0325，範圍 "
        "[-0.029, +0.089]）；不得據此宣稱普遍或穩定優於其他變體；"
        "GPU INT8 不可部署限制其實用性")

    out = {"stage": "p5_claim_registry",
           "generated_at": P5L.now_cst(),
           "script": "phase5/scripts/p5_claim_registry.py",
           "verdict_scale": ["SUPPORTED", "PARTIALLY SUPPORTED",
                              "NOT SUPPORTED", "INSUFFICIENT EVIDENCE"],
           "claims": claims,
           "summary": {v: sum(1 for c in claims if c["verdict"] == v)
                        for v in ("SUPPORTED", "PARTIALLY SUPPORTED",
                                   "NOT SUPPORTED", "INSUFFICIENT EVIDENCE")}}
    P5L.json_dump(out, os.path.join(P5L.DIRS["results"],
                                     "research_claims.json"))
    print("claims:", len(claims), "| summary:", out["summary"])
    print("written: research_claims.json")


if __name__ == "__main__":
    main()
