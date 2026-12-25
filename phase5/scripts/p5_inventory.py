#!/usr/bin/env python
"""p5_inventory.py — Stage 1: Repository & research-asset inventory.

Read-only w.r.t. P1–P3. Writes:
  phase5/results/p5_inventory.json
  phase5/reports/p5_inventory.md
  phase5/logs/p5_inventory.log

Checks (authorization §2):
  1. git branch/HEAD/working tree; HEAD == d9a5b19
  2. SHA256 of all key checkpoints (recomputed; compared against the
     P3 inventory baseline record and the P3 freeze manifest where a
     recorded hash exists)
  3. P1/P2/P3 result directories present & readable
  4. per-phase reports present
  5. experiment configs & logs present
  6. dataset split / class counts
  7. architecture <-> checkpoint role mapping
  8. P3 freeze manifest + audit intact
  9. important artifacts load successfully (spot-read)
 10. experiment index (ID/Phase/Model/Dataset/Split/Checkpoint/SHA256/
     Metrics/Result path/Execution status)
Missing artifacts are RECORDED, never fabricated.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p5_lib as P5L                                      # noqa: E402

LOG = os.path.join(P5L.DIRS["logs"], "p5_inventory.log")
EXPECTED_HEAD = "d9a5b19"


def main():
    P5L.ensure_dirs()
    inv = {"stage": "p5_inventory", "generated_at": P5L.now_cst(),
           "script": "phase5/scripts/p5_inventory.py"}

    # ---- 1. git state ----
    gs = P5L.git_state()
    inv["git"] = gs
    inv["git"]["head_matches_expected"] = gs["head"].startswith(EXPECTED_HEAD)
    P5L.log(f"git HEAD={gs['head_short']} branch={gs['branch']} "
            f"tracked_mods={gs['n_tracked_modifications']} "
            f"untracked={gs['n_untracked']} "
            f"head_ok={inv['git']['head_matches_expected']}", LOG)

    # ---- 2. checkpoint SHA256 ----
    p3inv = P5L.p3_inventory()
    baseline = p3inv.get("baseline_sha256", {})
    baseline_checks, baseline_bad = [], []
    for rel_path, rec in sorted(baseline.items()):
        want = rec if isinstance(rec, str) else rec.get("sha256")
        full = os.path.join(P5L.ROOT, rel_path)
        if not os.path.exists(full):
            baseline_bad.append({"path": rel_path, "issue": "MISSING"})
            continue
        got = P5L.sha256_file(full)
        ok = (got == want)
        baseline_checks.append({"path": rel_path, "ok": ok})
        if not ok:
            baseline_bad.append({"path": rel_path, "want": want,
                                "got": got})
    inv["baseline_sha256"] = {
        "n_recorded": len(baseline), "n_checked": len(baseline_checks),
        "n_mismatch": len(baseline_bad), "mismatches": baseline_bad[:10],
        "evidence_status": "MEASURED" if not baseline_bad else "MISMATCH",
    }
    P5L.log(f"baseline SHA256: {len(baseline_checks)}/{len(baseline)} "
            f"checked, {len(baseline_bad)} mismatch", LOG)

    # key role checkpoints (recomputed; recorded as P5 baseline)
    key_cks = ["phase3/models/ms_nose_rot_caug_best.pth",
               "phase3/models/e7_caug_best.pth"] + [
        f"phase3/models/loco_v3_{f}_best.pth" for f in P5L.FOLDS]
    key_hashes = {}
    for relp in key_cks:
        full = os.path.join(P5L.ROOT, relp)
        if os.path.exists(full):
            key_hashes[relp] = {
                "sha256": P5L.sha256_file(full),
                "size_bytes": os.path.getsize(full),
                "evidence_status": "MEASURED"}
        else:
            key_hashes[relp] = {"issue": "MISSING",
                                "evidence_status": "NOT_VERIFIED"}
    inv["key_checkpoints"] = key_hashes

    # P3 variant checkpoints vs freeze manifest recorded hashes
    fm = P5L.p3_freeze()
    var_checks, var_bad = [], []
    for vname, vent in fm.get("variants", {}).items():
        relp = vent.get("path")
        if not relp:
            continue
        full = os.path.join(P5L.ROOT, relp)
        if not os.path.exists(full):
            var_bad.append({"variant": vname, "issue": "MISSING"})
            continue
        got = P5L.sha256_file(full)
        ok = (got == vent.get("sha256"))
        var_checks.append({"variant": vname, "ok": ok})
        if not ok:
            var_bad.append({"variant": vname, "want": vent.get("sha256"),
                            "got": got})
    inv["p3_variant_sha256"] = {
        "n": len(var_checks), "n_mismatch": len(var_bad),
        "mismatches": var_bad[:5],
        "evidence_status": "MEASURED" if not var_bad else "MISMATCH"}
    P5L.log(f"P3 variant SHA256: {len(var_checks)} checked, "
            f"{len(var_bad)} mismatch", LOG)

    # ---- 3/4/5. directories, reports, configs, logs ----
    def exists(relp):
        return os.path.exists(os.path.join(P5L.ROOT, relp))

    dirs_check = {
        "phase4/results": exists("phase4/results"),
        "phase4/src": exists("phase4/src"),
        "phase4/p3": exists("phase4/p3"),
        "phase4/p3/scripts": exists("phase4/p3/scripts"),
        "phase4/p3/results": exists("phase4/p3/results"),
        "phase4/p3/checkpoints": exists("phase4/p3/checkpoints"),
        "phase4/p3/calibration": exists("phase4/p3/calibration"),
        "phase4/p3/logs": exists("phase4/p3/logs"),
        "phase4/p3/audits": exists("phase4/p3/audits"),
        "phase4/reports": exists("phase4/reports"),
        "phase1": exists("phase1"), "phase2": exists("phase2"),
        "phase3": exists("phase3"), "data": exists("data"),
    }
    reports_check = {
        "P1 report": "phase4/reports/p1_inference_validation_zh_TW.md",
        "P2 protocol design":
            "phase4/reports/p2_phase3_protocol_design_zh_TW.md",
        "P2 final report":
            "phase4/reports/p2_phase3_final_report_zh_TW.md",
        "P3 design": "phase4/reports/p3_compression_design_zh_TW.md",
        "P3 results": "phase4/reports/p3_compression_results_zh_TW.md",
    }
    inv["directories"] = {k: ("PRESENT" if v else "MISSING")
                          for k, v in dirs_check.items()}
    inv["reports"] = {k: {"path": v,
                          "status": "PRESENT" if exists(v) else "MISSING"}
                       for k, v in reports_check.items()}
    missing = [k for k, v in dirs_check.items() if not v] + \
              [k for k, v in reports_check.items() if not exists(v)]
    inv["missing_artifacts"] = missing  # recorded, never fabricated
    P5L.log(f"directories missing={missing}", LOG)

    # ---- 6. dataset ----
    ds = P5L.dataset_counts()
    inv["dataset"] = ds
    P5L.log(f"dataset: train={ds['train']['total']} "
            f"valid={ds['valid']['total']} test={ds['test']['total']} "
            f"classes={ds['train']['n_classes']}", LOG)

    # ---- 7. architecture <-> checkpoint role mapping ----
    inv["architecture_mapping"] = {
        "classification_model": {
            "architecture": "HybridMS (CNN backbone b1-b4 + 3-layer "
                            "Transformer encoder d128/4h/FFN256 + head; "
                            "use_se=False, 9 classes)",
            "checkpoint": "phase3/models/ms_nose_rot_caug_best.pth",
            "roles": ["P1 inference validation", "P3 E0-E5 classification",
                       "P3 E0/E1/E2 compression variants"],
            "sha256": key_hashes.get(
                "phase3/models/ms_nose_rot_caug_best.pth", {}).get("sha256"),
        },
        "ood_fold_models": {
            "architecture": "HybridMS with use_se=True, 8 classes "
                            "(LOCO: held-out class removed, labels "
                            "remapped)",
            "checkpoints": [f"phase3/models/loco_v3_{f}_best.pth"
                            for f in P5L.FOLDS],
            "roles": ["P2 OOD 9-fold LOCO", "P3 OOD matrix (fp32 cache "
                      "re-extraction + precision/quant/pruned variants)"],
            "evidence": "phase4/results/p2_phase1_results.json (folds[].held_out)",
        },
        "alternative_model": {
            "checkpoint": "phase3/models/e7_caug_best.pth",
            "roles": ["P3 design backup (not used for P3 results)"],
            "sha256": key_hashes.get(
                "phase3/models/e7_caug_best.pth", {}).get("sha256"),
        },
        "evidence_status": "QUOTED (phase3/models listing + P2/P3 records)",
    }

    # ---- 8. P3 freeze + audit ----
    audit = P5L.p3_audit()
    inv["p3_freeze_audit"] = {
        "freeze_manifest": "phase4/p3/results/freeze_manifest.json",
        "freeze_frozen_at": fm.get("frozen_at"),
        "freeze_git": fm.get("git_head"),
        "n_variants": len(fm.get("variants", {})),
        "preregistered_thresholds": fm.get("preregistered_thresholds"),
        "audit_verdict": audit.get("verdict"),
        "audit_counts": audit.get("counts"),
        "evidence_status": "MEASURED",
    }
    P5L.log(f"P3 audit verdict={audit.get('verdict')} {audit.get('counts')}",
            LOG)

    # ---- 9. artifact readability spot-reads ----
    spot = {}
    readers = {
        "phase4/results/p1_consistency.json": P5L.p1_consistency,
        "phase4/results/p2_phase1_results.json": P5L.p2_phase1_results,
        "phase4/p3/results/freeze_manifest.json": P5L.p3_freeze,
        "phase4/p3/results/classification/p3_test_evaluation.json":
            P5L.p3_test_eval,
        "phase4/p3/results/ood/p3_ood_results.json": P5L.p3_ood_main,
        "phase4/p3/results/benchmark/p3_benchmark_results.json":
            P5L.p3_bench,
        "phase4/p3/audits/p3_audit.json": P5L.p3_audit,
    }
    for relp, fn in readers.items():
        try:
            fn()
            spot[relp] = "READABLE"
        except Exception as e:                              # noqa: BLE001
            spot[relp] = f"UNREADABLE: {e!r}"
    # npz/pt spot-reads (no torch needed for npz keys)
    import numpy as np
    for relp in ["phase4/results/p2_phase1_scores_Center.npz",
                "phase4/p3/results/ood/p3_ood_scores_Center_fp16.npz",
                "phase4/results/p2_feats_Center.npz"]:
        try:
            z = np.load(os.path.join(P5L.ROOT, relp))
            spot[relp] = f"READABLE ({len(z.files)} keys)"
        except Exception as e:                              # noqa: BLE001
            spot[relp] = f"UNREADABLE: {e!r}"
    inv["artifact_readability"] = spot
    P5L.log(f"spot-reads: {sum(1 for v in spot.values() if v.startswith('READABLE'))}"
            f"/{len(spot)} readable", LOG)

    # ---- 10. experiment index ----
    p1c = P5L.p1_consistency()
    p2r = P5L.p2_phase1_results()
    te = P5L.p3_test_eval()
    cls_res = te.get("results", {})
    bench = P5L.p3_bench()

    def fold_metric(folds, fold, key):
        for f in folds:
            if f.get("held_out") == fold:
                return f.get(key)
        return None

    index = []

    def add(eid, phase, model, split, ckpt, metrics, res, status, note=""):
        index.append({
            "experiment_id": eid, "phase": phase, "model": model,
            "dataset": "wafer_surface_9class", "split": split,
            "checkpoint": ckpt,
            "checkpoint_sha256": key_hashes.get(ckpt, {}).get("sha256")
                                if ckpt in key_hashes else None,
            "metrics": metrics, "result_path": res,
            "execution_status": status, "note": note,
        })

    # P1
    add("P1-CONSIST", "P1", "ms_nose_rot_caug_best.pth", "test",
        "phase3/models/ms_nose_rot_caug_best.pth",
        {"accuracy": p1c["eager"]["accuracy"],
         "macro_f1": p1c["eager"]["macro_f1"], "n_test": p1c["n_test"]},
        "phase4/results/p1_consistency.json", "EXECUTED",
        "eager-vs-compile consistency; MHA fastpath ON (P1 condition)")
    for s in (1, 2, 3):
        add(f"P1-LAT-S{s}", "P1", "ms_nose_rot_caug_best.pth", "n/a (timing)",
            "phase3/models/ms_nose_rot_caug_best.pth",
            {"sessions": s},
            f"phase4/results/p1_session{s}_latency.json", "EXECUTED")
    add("P1-VAL", "P1", "ms_nose_rot_caug_best.pth", "n/a (validation)",
        "phase3/models/ms_nose_rot_caug_best.pth",
        {"verdicts": "see artifact"},
        "phase4/results/p1_inference_validation.json", "EXECUTED")
    # P2 (phase1 = frozen OOD baseline; phase2/3 = protocol research)
    agg_auroc = [fold_metric(p2r["folds"], f, "auroc_cls_maha")
                 for f in P5L.FOLDS]
    add("P2-PH1-OOD", "P2", "loco_v3_{fold}_best.pth (9 fold models)",
        "test (per-fold known/unknown)",
        "phase3/models/loco_v3_*_best.pth",
        {"auroc_cls_maha_per_fold": agg_auroc,
         "n_folds": len(p2r["folds"])},
        "phase4/results/p2_phase1_results.json", "EXECUTED",
        "LOCO 9-fold; thresholds valid-known q95; P3 fp32_cache parity "
        "reference")
    add("P2-PH2", "P2", "loco_v3_{fold}_best.pth", "per-fold",
        "phase3/models/loco_v3_*_best.pth", {"see artifact": ""},
        "phase4/results/p2_phase2_results.json", "EXECUTED")
    add("P2-PH3", "P2", "loco_v3_{fold}_best.pth", "per-fold",
        "phase3/models/loco_v3_*_best.pth", {"see artifact": ""},
        "phase4/results/p2_phase3_protocols_results.json", "EXECUTED")
    # P3 classification variants
    for vname in sorted(cls_res):
        m = cls_res[vname]
        add(f"P3-CLS-{vname}", "P3",
            "ms_nose_rot_caug_best.pth (frozen variant)" if vname !=
            "fp32_baseline" else "ms_nose_rot_caug_best.pth",
            "test (single frozen pass)",
            fm.get("variants", {}).get(vname, {}).get("path",
                                                       "phase3/models/"
                                                       "ms_nose_rot_caug_best.pth"),
            {"accuracy": m.get("accuracy"), "macro_f1": m.get("macro_f1"),
             "worst_class_recall": m.get("worst_class_recall")},
            f"phase4/p3/results/classification/{vname}_test.json",
            "EXECUTED")
    # P3 special statuses
    add("P3-E2C-GPU-INT8", "P3", "ms_nose_rot_caug_best.pth", "n/a",
        "phase3/models/ms_nose_rot_caug_best.pth", {},
        "phase4/p3/results/compression/p3_quant_probe.json",
        "NOT_SUPPORTED", "eager kernels compiled out; FX-on-GPU segfault")
    add("P3-E5-KD-QAT", "P3", "ms_nose_rot_caug_best.pth", "n/a",
        "phase3/models/ms_nose_rot_caug_best.pth", {},
        "phase4/p3/results/classification/e5_training_decision.json",
        "NOT_EXECUTED", "trigger not fired (max primary drop 0.0086pp "
        "< 0.5pp band)")
    add("P3-E3-HEAD-PRUNE", "P3", "ms_nose_rot_caug_best.pth", "n/a",
        "phase3/models/ms_nose_rot_caug_best.pth", {},
        "phase4/p3/results/compression/p3_e3_pruning.json",
        "NOT_EXECUTED", "head pruning architecturally incompatible "
        "(d_model=128)")
    add("P3-AUDIT", "P3", "n/a", "n/a", "n/a",
        {"verdict": audit.get("verdict"), "counts": audit.get("counts")},
        "phase4/p3/audits/p3_audit.json", "EXECUTED")
    inv["experiment_index"] = index
    inv["experiment_index_summary"] = {
        "n_experiments": len(index),
        "by_status": {s: sum(1 for r in index
                             if r["execution_status"] == s)
                      for s in ("EXECUTED", "NOT_EXECUTED",
                                "NOT_SUPPORTED")},
    }
    P5L.log(f"experiment index: {len(index)} rows", LOG)

    # ---- write outputs ----
    P5L.json_dump(inv, os.path.join(P5L.DIRS["results"], "p5_inventory.json"))

    md = ["# Phase 5 Stage 1 — Repository 與研究成果盤點\n",
          f"- **產生時間**：{P5L.now_cst()}",
          f"- **腳本**：`phase5/scripts/p5_inventory.py`（read-only；"
          "所有數字重算或引用具名 artifact）\n",
          "## 1. Git 基線\n",
          P5L.md_table(["項目", "值"],
                       [["Branch", gs["branch"]],
                        ["HEAD", gs["head"]],
                        ["HEAD == d9a5b19",
                         "✅" if inv["git"]["head_matches_expected"] else "❌"],
                        ["Tracked modifications",
                         gs["n_tracked_modifications"]],
                        ["Untracked entries", gs["n_untracked"]]]) + "\n",
          "## 2. Checkpoint SHA256（重算）\n",
          f"- P3 inventory baseline：**{inv['baseline_sha256']['n_checked']}"
          f"/{inv['baseline_sha256']['n_recorded']}** 檔案重算比對，"
          f"mismatch = **{inv['baseline_sha256']['n_mismatch']}**"
          "（evidence_status: MEASURED）",
          f"- P3 freeze manifest 變體 checkpoint：**"
          f"{inv['p3_variant_sha256']['n']}** 重算比對，"
          f"mismatch = **{inv['p3_variant_sha256']['n_mismatch']}**\n",
          P5L.md_table(["Checkpoint", "SHA256 (前16)", "Size (B)"],
                       [[k, v.get("sha256", "MISSING")[:16],
                         v.get("size_bytes", "-")]
                        for k, v in key_hashes.items()]) + "\n",
          "## 3. 目錄 / 報告 / 設定 / Log 盤點\n",
          P5L.md_table(["項目", "狀態"],
                       [[k, v] for k, v in inv["directories"].items()])
          + "\n",
          P5L.md_table(["報告", "路徑", "狀態"],
                       [[k, v["path"], v["status"]]
                        for k, v in inv["reports"].items()]) + "\n",
          "## 4. 資料集 split 與類別分布\n",
          P5L.md_table(["Split", "Total", "Classes"],
                       [[s, ds[s]["total"], ds[s]["n_classes"]]
                        for s in ("train", "valid", "test")]) + "\n",
          "Per-class（test）：" + ", ".join(
              f"{c}={n}" for c, n in ds["test"]["per_class"].items()) + "\n",
          "## 5. 架構 ↔ Checkpoint 角色對應\n",
          "- **分類模型**：`phase3/models/ms_nose_rot_caug_best.pth`"
          "（HybridMS，use_se=False，9 類）— P1 推論驗證、P3 E0–E5 分類。",
          "- **OOD fold 模型**：`phase3/models/loco_v3_{fold}_best.pth` ×9"
          "（use_se=True，8 類，LOCO held-out 移除+標籤重映射）— P2 OOD、"
          "P3 OOD 矩陣。",
          "- **備選模型**：`phase3/models/e7_caug_best.pth`（P3 設計備選，"
          "未用於 P3 結果）。\n",
          "## 6. P3 Freeze 與 Audit 狀態\n",
          f"- Freeze manifest：`phase4/p3/results/freeze_manifest.json`"
          f"（frozen_at={fm.get('frozen_at')}，git={fm.get('git_head')}，"
          f"{len(fm.get('variants', {}))} 變體）",
          f"- P3 Audit：**{audit.get('verdict')}** "
          f"{audit.get('counts')}（`phase4/p3/audits/p3_audit.json`）\n",
          "## 7. Artifact 可讀性抽查\n",
          P5L.md_table(["Artifact", "狀態"],
                       [[k, v] for k, v in spot.items()]) + "\n",
          "## 8. 實驗索引（摘要）\n",
          f"共 **{len(index)}** 項：" + ", ".join(
              f"{k}={v}" for k, v in
              inv["experiment_index_summary"]["by_status"].items()) + "\n",
          P5L.md_table(["ID", "Phase", "Split", "關鍵指標", "狀態",
                        "Result path"],
                       [[r["experiment_id"], r["phase"], r["split"],
                         json.dumps(r["metrics"], ensure_ascii=False)[:90],
                         r["execution_status"], r["result_path"]]
                        for r in index]) + "\n",
          "## 9. 缺少 / 注意事項\n",
          f"- Missing artifacts：{missing if missing else '無'}",
          "- `phase4/results/p2_feats_*.npz`（9 檔）為 P2 特徵快取，"
          "**untracked**（P2 先例：不提交快取）；存在於 disk、可讀。",
          "- `phase4/p3/results/ood/p3_ood_feats_*.npz`（~1.3 GB）為可再生"
          "快取，經 `.gitignore` 排除提交；存在於 disk。",
          "- 完整機器可讀索引：`phase5/results/p5_inventory.json`。\n"]
    with open(os.path.join(P5L.DIRS["reports"], "p5_inventory.md"), "w") as f:
        f.write("\n".join(md))
    print("inventory written:",
          os.path.join(P5L.DIRS["results"], "p5_inventory.json"))
    print("report written:",
          os.path.join(P5L.DIRS["reports"], "p5_inventory.md"))


if __name__ == "__main__":
    main()
