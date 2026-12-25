#!/usr/bin/env python
"""p3_freeze.py — P3.4 FREEZE: write results/freeze_manifest.json.

Aggregates everything decided on VALID data (variant registry, E3
selection, E5 decisions, pre-registered thresholds) and declares the
single-pass test protocol. Post-freeze scripts (classification test
eval, OOD, benchmark) call L.require_frozen() and refuse to run
without this manifest. No test data has been touched up to this point
(verified via logs/access_log.jsonl by the audit)."""
import json
import os
import subprocess
import sys
import time
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_lib as L                                     # noqa: E402


def git(*args):
    return subprocess.run(["git", "-C", L.ROOT] + list(args),
                          capture_output=True, text=True).stdout.strip()


def ck_info(rel_path):
    p = os.path.join(L.ROOT, rel_path)
    return {"path": rel_path, "size_bytes": os.path.getsize(p),
            "sha256": L.sha256_file(p)}


def main():
    L.ensure_dirs()
    assert not L.freeze_exists(), "freeze manifest already exists — refusing " \
        "to rewrite (immutable pre-registration)"
    inv = json.load(open(os.path.join(L.DIRS["res_comp"],
                                      "p3_inventory.json")))
    e0 = json.load(open(os.path.join(L.DIRS["res_cls"], "e0_valid.json")))
    e1 = json.load(open(os.path.join(L.DIRS["res_cls"],
                                     "e1_precision.json")))
    e2 = json.load(open(os.path.join(L.DIRS["res_cls"],
                                     "e2_quantization.json")))
    e3 = json.load(open(os.path.join(L.DIRS["res_comp"],
                                     "p3_e3_pruning.json")))
    e4 = json.load(open(os.path.join(L.DIRS["res_cls"], "e4_combined.json")))
    e5 = json.load(open(os.path.join(L.DIRS["res_cls"],
                                     "e5_training_decision.json")))

    # ---- original checkpoints: re-verify sha256 vs inventory baseline ----
    baseline = inv["baseline_sha256"]
    orig_paths = [p for p in baseline
                  if p.startswith("phase3/models/") or p.endswith(".pth")]
    orig = {}
    n_match = n_mismatch = 0
    for rel, base_sha in baseline.items():
        if not os.path.exists(os.path.join(L.ROOT, rel)):
            continue
        info = ck_info(rel)
        info["sha256_matches_inventory"] = info["sha256"] == base_sha
        n_match += info["sha256_matches_inventory"]
        n_mismatch += not info["sha256_matches_inventory"]
        orig[rel] = info
    all_match = n_mismatch == 0 and n_match > 0
    L.log(f"baseline re-verification: {n_match} match / {n_mismatch} "
          f"mismatch (of {len(orig)} existing baseline files)")

    C = "phase4/p3/checkpoints"
    variants = {
        "fp32_baseline": {
            "recipe": "original ckpt (read-only), rebuild via "
                      "build_model_from_ckpt",
            "source": "phase3/models/ms_nose_rot_caug_best.pth",
            "device": "gpu+cpu", "valid_accuracy": e0["accuracy"],
            "valid_macro_f1": e0["macro_f1"],
            "valid_worst_recall": e0["worst_class_recall"],
            "role": "reference; P3.1 consistency target 0.9858/0.9857 (test)"},
        "e1a_fp16_cast": {**ck_info(f"{C}/fp16/ms_nose_rot_caug_fp16.pth"),
            "recipe": "weight cast fp32->fp16 (GPU)",
            "valid_accuracy": e1["variants"]["e1a_fp16_cast"]["accuracy"],
            "valid_macro_f1": e1["variants"]["e1a_fp16_cast"]["macro_f1"]},
        "e1b_bf16_cast": {**ck_info(f"{C}/bf16/ms_nose_rot_caug_bf16.pth"),
            "recipe": "weight cast fp32->bf16 (GPU)",
            "valid_accuracy": e1["variants"]["e1b_bf16_cast"]["accuracy"],
            "valid_macro_f1": e1["variants"]["e1b_bf16_cast"]["macro_f1"]},
        "e1a_fp16_autocast": {
            "recipe": "FP32 weights + torch.autocast(fp16) (GPU, reference "
                      "row; no separate ckpt)",
            "valid_accuracy": e1["variants"]["e1a_fp16_autocast"]["accuracy"]},
        "e1b_bf16_autocast": {
            "recipe": "FP32 weights + torch.autocast(bf16) (GPU, reference "
                      "row; no separate ckpt)",
            "valid_accuracy": e1["variants"]["e1b_bf16_autocast"]["accuracy"]},
        "e2a_dynamic_int8": {
            **ck_info(f"{C}/int8/ms_nose_rot_caug_dynint8.pth"),
            "recipe": "quantize_dynamic({nn.Linear}, qint8) — CPU track",
            "valid_accuracy": e2["variants"]["e2a_dynamic_int8"]["accuracy"],
            "valid_macro_f1": e2["variants"]["e2a_dynamic_int8"]["macro_f1"]},
        "e2b_static_fx_full": {
            **ck_info(f"{C}/int8/ms_nose_rot_caug_e2b_static_int8_fx_full.pth"),
            "recipe": "FX graph-mode static PTQ, Conv+Linear INT8, x86, "
                      "TRAIN-only calibration manifest (1026 imgs)",
            "valid_accuracy": e2["variants"]["e2b_static_int8_fx_full"][
                "accuracy"],
            "valid_macro_f1": e2["variants"]["e2b_static_int8_fx_full"][
                "macro_f1"]},
        "e2b_static_fx_conv_only": {
            **ck_info(f"{C}/int8/"
                      "ms_nose_rot_caug_e2b_static_int8_fx_conv_only.pth"),
            "recipe": "FX static PTQ, Conv INT8 only (exploratory "
                      "diagnostic variant)",
            "valid_accuracy": e2["variants"]["e2b_static_int8_fx_conv_only"][
                "accuracy"]},
        "e3_pruned_conv_10pct_ft": {
            **ck_info(f"{C}/pruning/ms_pruned_conv_10pct_ft.pth"),
            "recipe": "structured conv-channel pruning (c1 32->29, c2 "
                      "64->58, c3 96->86) + fine-tune (train-only, 10 ep, "
                      "lr 1e-4, focal, best-by-valid)",
            "valid_accuracy": e3["configs"]["conv_10pct"]["valid_post_ft"][
                "accuracy"],
            "selection_rule": "highest post-FT valid acc within FP32-0.5pp "
                              "band; tie-break lower param fraction"},
        "e4a_pruned_fp16": {
            **ck_info(f"{C}/combined/ms_pruned_conv_10pct_fp16.pth"),
            "recipe": "E3-selected pruned model + fp16 weight cast (GPU)"},
        "e4b_pruned_dynint8": {
            **ck_info(f"{C}/combined/ms_pruned_conv_10pct_dynint8.pth"),
            "recipe": "E3-selected pruned model + dynamic INT8 (CPU)"},
        "e4c_pruned_fxstatic": {
            **ck_info(f"{C}/combined/ms_pruned_conv_10pct_fxstatic.pth"),
            "recipe": "E3-selected pruned model + FX static full INT8 (CPU)"},
    }
    variants["e4a_pruned_fp16"].update(
        {"valid_accuracy": e4["combos"]["e4a_pruned_fp16"]["accuracy"]})
    variants["e4b_pruned_dynint8"].update(
        {"valid_accuracy": e4["combos"]["e4b_pruned_dynint8"]["accuracy"]})
    variants["e4c_pruned_fxstatic"].update(
        {"valid_accuracy": e4["combos"]["e4c_pruned_fx_static"]["accuracy"]})

    fm = {
        "stage": "P3.4 freeze",
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_head": git("rev-parse", "--short", "HEAD"),
        "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "seed": L.SEED,
        "environment": inv.get("environment", {}),
        "original_checkpoints_reverified": {
            "all_sha256_match_inventory": all_match, "checkpoints": orig},
        "variants": variants,
        "pruning_full_registry": {
            k: {"params": v["params"],
                "param_fraction": v["param_fraction"],
                "flops_vs_fp32": v["flops_vs_fp32"],
                "valid_pre_ft": v["valid_pre_ft"]["accuracy"],
                "valid_post_ft": v["valid_post_ft"]["accuracy"]}
            for k, v in e3["configs"].items()},
        "e3_selection": {"selected": "conv_10pct",
                        "rule": "pre-registered: highest post-FT valid acc "
                                "within FP32-0.5pp band; tie-break lower "
                                "param fraction; no test input"},
        "e5_decision": {"kd": e5["kd_decision"]["status"],
                        "qat": e5["qat_decision"]["status"],
                        "trigger_values": e5["primary_drops_pp"]},
        "preregistered_thresholds": {
            "source": "design doc §13 (P3.2/P3.3) + authorization §12; "
                      "frozen BEFORE any test evaluation",
            "classification_accuracy_min_drop_pp": 0.5,
            "classification_macro_f1_min_drop": 0.005,
            "classification_worst_recall_min_drop": 0.01,
            "ood_maha_cls_auroc_mean_min": 0.8698,
            "ood_maha_cls_tpr_at_fpr5_mean_min": 0.5754,
            "latency_degradation_max_pct": 5.0,
            "e0_test_consistency_targets": {
                "accuracy": 0.9858, "macro_f1": 0.9857,
                "ood_auroc_mean": 0.8798, "ood_tpr_fpr5_mean": 0.5954,
                "source": "p1_input_sizes.json / Phase 3 / P2 aggregate"}},
        "test_protocol_declaration": {
            "split": "test (702 images) accessed ONLY after this manifest "
                     "exists",
            "single_pass": "each variant evaluated exactly once on test; "
                           "no re-selection, no parameter adjustment, no "
                           "threshold change based on test results",
            "access_tracking": "every test access appended to "
                               "logs/access_log.jsonl with script/purpose",
            "fp32_reference": "FP32 baseline test run doubles as the "
                              "consistency check vs 0.9858/0.9857 and as "
                              "the agreement reference for all variants"},
        "benchmark_data_note": "latency benchmarks use VALID-split input "
                              "tensors (P1 used test tensors); timing is "
                              "content-independent — deviation recorded to "
                              "minimize test access; classification protocol "
                              "and metrics unaffected",
    }
    L.json_dump(fm, L.FREEZE_PATH)
    L.log(f"freeze manifest written: {L.FREEZE_PATH}")
    L.log(f"original ckpt sha256 re-verified vs inventory: {all_match}")
    L.log(f"variants frozen: {len(variants)}")


if __name__ == "__main__":
    main()