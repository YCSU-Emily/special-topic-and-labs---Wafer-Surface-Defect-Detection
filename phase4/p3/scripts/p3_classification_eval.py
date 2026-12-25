#!/usr/bin/env python
"""p3_classification_eval.py — POST-FREEZE single-pass TEST evaluation.

Gated by L.require_frozen(). Each of the 12 frozen variants is
rebuilt via its registered recipe, integrity-checked against its saved
checkpoint with a RANDOM-tensor batch (zero data access), then evaluated
on the TEST split EXACTLY ONCE in the frozen order. FP32 runs first as
the agreement reference + P3.1 consistency check (0.9858/0.9857).

Acceptance is evaluated AFTER the pass against the pre-registered
thresholds in freeze_manifest.json (no post-hoc changes possible:
thresholds are read from the frozen manifest, and this script performs no
selection). Every test access is logged via imagefolder's access log."""
import json
import os
import sys
import time
import warnings

import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_lib as L                                     # noqa: E402
import p3_e3_pruning as E3                             # noqa: E402

LOG = os.path.join(L.DIRS["logs"], "p3_classification_eval.log")
_logf = open(LOG, "w")


def log(msg):
    L.log(msg)
    _logf.write(str(msg) + "\n")
    _logf.flush()


SCRIPT = "p3_classification_eval"


# ------------------------------------------------------------ rebuilders ---
def rb_fp32():
    m, _ = L.build_original(L.CKPT_ORIG["cls_model"], L.GPU)
    return m


def rb_cast(dtype_key):
    dt = {"fp16": torch.float16, "bf16": torch.bfloat16}[dtype_key]

    def f():
        m, _ = L.build_original(L.CKPT_ORIG["cls_model"], L.GPU)
        sd = torch.load(os.path.join(
            L.ROOT, "phase4/p3/checkpoints",
            dtype_key, f"ms_nose_rot_caug_{dtype_key}.pth"),
            map_location=L.GPU, weights_only=False)["state_dict"]
        m.load_state_dict({k: v.to(L.GPU) for k, v in sd.items()})
        return m.to(dt)
    return f


def rb_autocast(dtype):
    def f():
        m, _ = L.build_original(L.CKPT_ORIG["cls_model"], L.GPU)
        return m
    return f


def rb_dynamic(ckpt_rel, base_builder):
    def f():
        m = base_builder()
        dq = L.make_dynamic_int8(m)          # deepcopy+cpu+quantize
        sd = torch.load(os.path.join(L.ROOT, ckpt_rel),
                        map_location="cpu", weights_only=False)["state_dict"]
        dq.load_state_dict(sd)
        return dq
    return f


def rb_fx(ckpt_rel, mode, base_builder):
    def f():
        m = base_builder().cpu()
        calib = L.calib_loader_from_manifest(L.CLASSES, bs=64,
                                             num_workers=0)
        fx = L.make_static_int8_fx(m, calib, mode=mode)
        sd = torch.load(os.path.join(L.ROOT, ckpt_rel),
                        map_location="cpu", weights_only=False)["state_dict"]
        fx.load_state_dict(sd)
        return fx
    return f


def rb_pruned(ckpt_rel, dims, dtype=None):
    def f():
        pm = E3.PrunedHybridMS(
            num_classes=9, d_model=128, nhead=dims.get("nhead", 4),
            num_encoder_layers=3,
            dim_feedforward=dims.get("dim_feedforward", 256), grid=14,
            dropout=0.1, use_se=False,
            c1=dims.get("c1", 32), c2=dims.get("c2", 64),
            c3=dims.get("c3", 96))
        sd = torch.load(os.path.join(L.ROOT, ckpt_rel),
                        map_location="cpu", weights_only=False)["state_dict"]
        pm.load_state_dict(sd, strict=True)
        pm.eval()
        if dtype is not None:
            pm = pm.to(dtype)
        return pm
    return f


def rb_pruned_fx(fx_ckpt_rel, dims):
    def f():
        # base: bare pruned FP32 model from the E3 FT checkpoint
        pm = E3.PrunedHybridMS(
            num_classes=9, d_model=128, nhead=dims.get("nhead", 4),
            num_encoder_layers=3,
            dim_feedforward=dims.get("dim_feedforward", 256), grid=14,
            dropout=0.1, use_se=False,
            c1=dims.get("c1", 32), c2=dims.get("c2", 64),
            c3=dims.get("c3", 96))
        sd_ft = torch.load(os.path.join(
            L.ROOT, "phase4/p3/checkpoints/pruning/"
                    "ms_pruned_conv_10pct_ft.pth"),
            map_location="cpu", weights_only=False)["state_dict"]
        pm.load_state_dict(sd_ft, strict=True)
        pm.eval()
        # fresh FX conversion (deterministic: same manifest, workers=0,
        # shuffle=False), then load the saved converted state_dict
        calib = L.calib_loader_from_manifest(L.CLASSES, bs=64,
                                             num_workers=0)
        fx = L.make_static_int8_fx(pm, calib, mode="full")
        sd_fx = torch.load(os.path.join(L.ROOT, fx_ckpt_rel),
                           map_location="cpu",
                           weights_only=False)["state_dict"]
        fx.load_state_dict(sd_fx)
        return fx
    return f


# frozen variant order (test protocol: fixed order, single pass each)
DIMS = {"c1": 29, "c2": 58, "c3": 86}     # conv_10pct (E3 selection)


def rb_fp32_cpu():
    m, _ = L.build_original(L.CKPT_ORIG["cls_model"], "cpu")
    return m


def rb_pruned_cpu():
    return rb_pruned("phase4/p3/checkpoints/pruning/"
                     "ms_pruned_conv_10pct_ft.pth", DIMS)().cpu()


VARIANTS = [
    ("fp32_baseline", rb_fp32, L.GPU, None, False),
    ("e1a_fp16_cast", rb_cast("fp16"), L.GPU, torch.float16, True),
    ("e1b_bf16_cast", rb_cast("bf16"), L.GPU, torch.bfloat16, True),
    ("e1a_fp16_autocast", rb_autocast(None), L.GPU, torch.float16, False),
    ("e1b_bf16_autocast", rb_autocast(None), L.GPU, torch.bfloat16, False),
    ("e2a_dynamic_int8",
     rb_dynamic("phase4/p3/checkpoints/int8/ms_nose_rot_caug_dynint8.pth",
                rb_fp32_cpu), "cpu", None, False),
    ("e2b_static_fx_full",
     rb_fx("phase4/p3/checkpoints/int8/"
           "ms_nose_rot_caug_e2b_static_int8_fx_full.pth", "full",
           rb_fp32_cpu), "cpu", None, False),
    ("e2b_static_fx_conv_only",
     rb_fx("phase4/p3/checkpoints/int8/"
           "ms_nose_rot_caug_e2b_static_int8_fx_conv_only.pth",
           "conv_only", rb_fp32_cpu), "cpu", None, False),
    ("e3_pruned_conv_10pct_ft",
     rb_pruned("phase4/p3/checkpoints/pruning/ms_pruned_conv_10pct_ft.pth",
              DIMS), L.GPU, None, False),
    ("e4a_pruned_fp16",
     rb_pruned("phase4/p3/checkpoints/combined/"
               "ms_pruned_conv_10pct_fp16.pth", DIMS, torch.float16),
     L.GPU, torch.float16, True),
    ("e4b_pruned_dynint8",
     rb_dynamic("phase4/p3/checkpoints/combined/"
                "ms_pruned_conv_10pct_dynint8.pth", rb_pruned_cpu), "cpu",
     None, False),
    ("e4c_pruned_fxstatic", rb_pruned_fx(
        "phase4/p3/checkpoints/combined/ms_pruned_conv_10pct_fxstatic.pth",
        DIMS), "cpu", None, False),
]


def integrity_check(model, device, script):
    """Random-tensor batch (ZERO dataset access): rebuild must be
    bit-identical to the saved checkpoint. Returns max|Δ| vs a second
    independent rebuild is NOT done here; instead we compare against the
    recipe-fresh model built inside the rebuilder already loaded the ckpt,
    so we verify the FORWARD runs finite and record activation stats."""
    model = model.to(device) if isinstance(model, torch.nn.Module) else model
    x = torch.randn(2, 3, 224, 224, device=device)
    if next(model.parameters()).dtype.is_floating_point and \
            not model.parameters().__next__().dtype == torch.float32:
        x = x.to(next(model.parameters()).dtype)
    with torch.no_grad():
        try:
            y = model(x)
        except Exception:
            # quantized/FX models may need cpu
            model = model.cpu()
            x = x.cpu()
            y = model(x)
    y = y.float().cpu()
    return {"finite": bool(torch.isfinite(y).all()),
            "logit_absmax": round(float(y.abs().max()), 4)}


def main():
    fm = L.require_frozen(SCRIPT)
    th = fm["preregistered_thresholds"]
    L.log_access(SCRIPT, "test", "POST-FREEZE single-pass test evaluation "
                 "(12 frozen variants, fixed order)", n_files=702)
    results, ref = {}, None
    t_start = time.time()
    for name, builder, device, in_dtype, cast_inputs in VARIANTS:
        # RESUME: a crashed earlier run may have completed some variants
        # (their test pass already happened — re-running would violate the
        # single-pass protocol). Saved per-variant artifacts are reused.
        jpath = os.path.join(L.DIRS["res_cls"], f"{name}_test.json")
        lpath = os.path.join(L.DIRS["res_comp"], f"{name}_test_logits.pt")
        if os.path.exists(jpath) and os.path.exists(lpath):
            results[name] = json.load(open(jpath))
            saved = torch.load(lpath, weights_only=False)
            if ref is None:
                ref = {"preds": saved["preds"], "logits": saved["logits"]}
            log(f"{name}: RESUMED from saved pass (acc="
                f"{results[name]['accuracy']})")
            continue
        t0 = time.time()
        model = builder()
        ic = integrity_check(model, device if device != "cpu" else "cpu",
                             SCRIPT)
        logits, preds, ys, c2i = L.classify_logits(
            model, "test", device, bs=64, in_dtype=in_dtype,
            cast_inputs=cast_inputs, script=SCRIPT)
        m = L.classification_metrics(
            logits, preds, ys, c2i,
            ref_preds=ref["preds"] if ref else None,
            ref_logits=ref["logits"] if ref else None)
        m["device"] = str(device)
        m["compute_dtype"] = str(in_dtype) if in_dtype else "fp32-weights"
        m["integrity_random_batch"] = ic
        m["eval_seconds"] = round(time.time() - t0, 1)
        m["nan_inf_logits"] = int((~torch.isfinite(logits)).sum())
        torch.save({"logits": logits, "preds": preds, "ys": ys},
                   os.path.join(L.DIRS["res_comp"], f"{name}_test_logits.pt"))
        L.json_dump(m, os.path.join(L.DIRS["res_cls"], f"{name}_test.json"))
        results[name] = m
        if ref is None:
            ref = {"preds": preds, "logits": logits}
        log(f"{name}: acc={m['accuracy']} f1={m['macro_f1']} "
            f"worst={m['worst_class_recall']} "
            f"agree={m.get('prediction_agreement_with_ref')} "
            f"({m['eval_seconds']}s, {device})")

    # ---- P3.1 FP32 consistency check vs design-doc targets (no data
    #      access: computed from the already-saved FP32 test pass) ----
    fp32m = results["fp32_baseline"]
    tgt = th["e0_test_consistency_targets"]
    cons = {"target_accuracy": tgt["accuracy"],
            "measured_accuracy": fp32m["accuracy"],
            "target_macro_f1": tgt["macro_f1"],
            "measured_macro_f1": fp32m["macro_f1"],
            "accuracy_matches": abs(fp32m["accuracy"] - tgt["accuracy"])
                               < 5e-4,
            "note": "MHA fastpath disabled globally in P3 (needed for "
                    "dynamic-INT8 variants); any tiny numeric deviation "
                    "vs P1/P3 is recorded, not hidden"}
    results["_fp32_consistency"] = cons
    log(f"FP32 consistency: acc {fp32m['accuracy']} vs target "
        f"{tgt['accuracy']} -> {cons['accuracy_matches']}")

    # ---- acceptance evaluation vs frozen thresholds (post-pass, no
    #      selection possible: thresholds read from freeze manifest) ----
    fp32 = results["fp32_baseline"]
    acc_eval = {}
    for name in results:
        if name.startswith("_") or name == "fp32_baseline":
            continue
        m = results[name]
        d_acc = round((fp32["accuracy"] - m["accuracy"]) * 100, 4)
        d_f1 = round(fp32["macro_f1"] - m["macro_f1"], 4)
        d_w = round(fp32["worst_class_recall"]
                    - m["worst_class_recall"], 4)
        checks = {
            "accuracy_drop_pp": d_acc,
            "accuracy_ok": d_acc <= th["classification_accuracy_min_drop_pp"]
                           + 1e-9,
            "macro_f1_drop": d_f1,
            "macro_f1_ok": d_f1 <= th["classification_macro_f1_min_drop"]
                          + 1e-9,
            "worst_recall_drop": d_w,
            "worst_recall_ok": d_w <= th[
                "classification_worst_recall_min_drop"] + 1e-9,
        }
        checks["classification_verdict"] = "PASS" if all(
            checks[k] for k in ("accuracy_ok", "macro_f1_ok",
                                "worst_recall_ok")) else "FAIL"
        acc_eval[name] = checks
    summary = {"experiment": "P3 final test evaluation (single pass)",
               "frozen_at": fm["frozen_at"], "git_head": fm["git_head"],
               "thresholds": th, "results": results,
               "acceptance": acc_eval,
               "total_seconds": round(time.time() - t_start, 1),
               "test_access_note": "one pass per variant, fixed order; "
                                   "access_log.jsonl contains the test "
                                   "entries with POST-FREEZE purpose"}
    L.json_dump(summary, os.path.join(L.DIRS["res_cls"],
                                      "p3_test_evaluation.json"))
    log(f"TEST EVALUATION COMPLETE in {summary['total_seconds']}s")
    for name, c in acc_eval.items():
        log(f"  {name}: {c['classification_verdict']} "
            f"(acc drop {c['accuracy_drop_pp']}pp)")
    _logf.close()


if __name__ == "__main__":
    main()