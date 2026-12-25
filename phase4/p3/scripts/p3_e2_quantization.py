#!/usr/bin/env python
"""p3_e2_quantization.py — E2: INT8 quantization.
E2a dynamic (Linear-only, CPU) | E2b FX graph-mode static PTQ (full
Conv+Linear, and conv-only partitioned variant) | E2c GPU INT8 evidence
(NOT SUPPORTED — probes recorded, nothing forced).
Calibration: TRAIN-only frozen manifest (deterministic loader).
VALID evaluation here; test is freeze-gated."""
import json
import os
import subprocess
import sys
import time
import warnings

import numpy as np
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_lib as L                                     # noqa: E402

LOG = os.path.join(L.DIRS["logs"], "p3_e2_quantization.log")
_logf = open(LOG, "w")


def log(msg):
    L.log(msg)
    _logf.write(str(msg) + "\n")
    _logf.flush()


def sd_dtype_histogram(sd):
    h = {}
    int_numel = float_numel = 0
    for k, v in sd.items():
        if hasattr(v, "numel"):
            h[str(v.dtype)] = h.get(str(v.dtype), 0) + v.numel()
            if v.dtype in (torch.qint8, torch.quint8, torch.qint32,
                          torch.quint4x2):
                int_numel += v.numel()
            else:
                float_numel += v.numel()
    return {"histogram": h, "int8_numel": int_numel,
            "float_numel": float_numel,
            "int8_param_fraction": round(
                int_numel / max(int_numel + float_numel, 1), 4)}


def fx_accounting(fx):
    kinds = {}
    for node in fx.graph.nodes:
        s = str(node.target)
        key = None
        for probe in ["quantized_conv2d", "quantized_linear",
                      "quantize_per_tensor", "quantize_per_channel",
                      "dequantize", "conv2d", "linear"]:
            if probe in s:
                key = probe
                break
        if key:
            kinds[key] = kinds.get(key, 0) + 1
    return kinds


def cpu_latency_ref(model, iters=30, warmup=10):
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(iters):
            model(x)
    return round((time.perf_counter() - t0) / iters * 1e3, 2)


def eval_variant(name, model, ref, base, out_json, extra=None):
    logits, preds, ys, c2i = L.classify_logits(model, "valid", "cpu",
                                               script="p3_e2_quantization")
    metrics = L.classification_metrics(logits, preds, ys, c2i,
                                       ref_preds=ref["preds"],
                                       ref_logits=ref["logits"])
    metrics["nan_inf_logits"] = int((~torch.isfinite(logits)).sum())
    metrics["cpu_latency_ref_bs1_ms"] = cpu_latency_ref(model)
    if extra:
        metrics.update(extra)
    torch.save({"logits": logits, "preds": preds},
               os.path.join(L.DIRS["res_comp"], f"{name}_valid_logits.pt"))
    L.json_dump(metrics, os.path.join(L.DIRS["res_cls"], f"{name}_valid.json"))
    log(f"  acc={metrics['accuracy']} f1={metrics['macro_f1']} "
        f"agree={metrics.get('prediction_agreement_with_ref')} "
        f"MAE={metrics.get('logit_mae_vs_ref')} "
        f"max|d|={metrics.get('logit_max_abs_diff_vs_ref')} "
        f"cpu_ref={metrics['cpu_latency_ref_bs1_ms']}ms "
        f"nan_inf={metrics['nan_inf_logits']}")
    return metrics


def main():
    L.ensure_dirs()
    head = subprocess.run(["git", "-C", L.ROOT, "rev-parse", "--short",
                           "HEAD"], capture_output=True, text=True).stdout
    ref = torch.load(os.path.join(L.DIRS["res_comp"], "e0_valid_logits.pt"),
                     weights_only=False)
    base = L.CKPT_ORIG["cls_model"]
    manifest_sha = L.sha256_file(os.path.join(L.DIRS["calib"],
                                              "calibration_manifest.json"))
    out = {"experiment": "E2_quantization", "git_head": head.strip(),
           "seed": L.SEED, "calibration_manifest_sha256": manifest_sha,
           "calibration_rule": "TRAIN split only, 9x114 class-balanced, "
                               "deterministic loader (workers=0, no shuffle)"}
    results = {}

    # ---------------- E2a: dynamic INT8 (Linear-only, CPU) ---------------
    log("=== E2a dynamic INT8 (Linear-only, CPU) ===")
    model, _ = L.build_original(base, "cpu")
    dq = L.make_dynamic_int8(model)
    acc = L.variant_accounting(dq)
    sd = dq.state_dict()
    hist = sd_dtype_histogram(sd)
    out_path = os.path.join(L.DIRS["ckpt_int8"],
                             "ms_nose_rot_caug_dynint8.pth")
    torch.save({"state_dict": sd,
                "meta": {"base_ckpt_sha256": L.sha256_file(base),
                         "variant": "e2a_dynamic_int8_linear_only",
                         "recipe": "quantize_dynamic({nn.Linear}, qint8)",
                         "seed": L.SEED, "calibration": "none"}},
               out_path)
    # round-trip: rebuild -> quantize_dynamic -> load -> compare logits
    m_rt, _ = L.build_original(base, "cpu")
    m_rt = L.make_dynamic_int8(m_rt)
    missing = m_rt.load_state_dict(sd, strict=False)
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        rt_diff = float((dq(x) - m_rt(x)).abs().max())
    log(f"saved {out_path} ({os.path.getsize(out_path)} B) "
        f"sha256={L.sha256_file(out_path)[:16]} roundtrip_max_diff="
        f"{rt_diff} load_missing={len(missing.missing_keys)} "
        f"unexpected={len(missing.unexpected_keys)}")
    extra = {"quantized_modules": len(acc["quantized_modules"]),
             "quantized_module_names": [m["module"] for m
                                         in acc["quantized_modules"]],
             "state_dict_dtype_histogram": hist,
             "roundtrip_max_abs_logit_diff": rt_diff,
             "checkpoint_size_bytes": os.path.getsize(out_path),
             "checkpoint_sha256": L.sha256_file(out_path),
             "method": "torch.ao.quantization.quantize_dynamic "
                       "{nn.Linear}, qint8, CPU backend"}
    results["e2a_dynamic_int8"] = eval_variant("e2a_dynamic_int8", dq, ref,
                                               base, out_path, extra)

    # ---------------- E2b: FX static PTQ (full + conv-only) --------------
    calib = L.calib_loader_from_manifest(L.CLASSES, bs=64, num_workers=0)
    n_calib = sum(b[0].shape[0] for b in calib)
    log(f"calibration loader: {n_calib} train images")
    for mode, tag in [("full", "e2b_static_int8_fx_full"),
                      ("conv_only", "e2b_static_int8_fx_conv_only")]:
        log(f"=== E2b FX static ({mode}) ===")
        model, _ = L.build_original(base, "cpu")
        fx = L.make_static_int8_fx(model, calib, mode=mode)
        kinds = fx_accounting(fx)
        qdq = L.fx_qdq_node_count(fx)
        sd = fx.state_dict()
        hist = sd_dtype_histogram(sd)
        out_path = os.path.join(L.DIRS["ckpt_int8"],
                                 f"ms_nose_rot_caug_{tag}.pth")
        torch.save({"state_dict": sd,
                    "meta": {"base_ckpt_sha256": L.sha256_file(base),
                             "variant": tag, "mode": mode,
                             "recipe": "prepare_fx/convert_fx x86 qconfig, "
                                       "calibration manifest sha256="
                                       + manifest_sha,
                             "seed": L.SEED}}, out_path)
        # determinism check: rebuild from same recipe, compare logits
        fx2 = L.make_static_int8_fx(model, calib, mode=mode)
        with torch.no_grad():
            det_diff = float((fx(x) - fx2(x)).abs().max())
        # state_dict reload check
        fx3 = L.make_static_int8_fx(model, calib, mode=mode)
        rl = fx3.load_state_dict(sd, strict=False)
        with torch.no_grad():
            rl_diff = float((fx(x) - fx3(x)).abs().max())
        log(f"saved {out_path} ({os.path.getsize(out_path)} B) "
            f"rebuild_det_max_diff={det_diff} "
            f"state_dict_reload_max_diff={rl_diff} "
            f"(missing={len(rl.missing_keys)}, "
            f"unexpected={len(rl.unexpected_keys)})")
        extra = {"graph_op_kinds": kinds, "qdq": qdq,
                 "state_dict_dtype_histogram": hist,
                 "rebuild_determinism_max_diff": det_diff,
                 "state_dict_reload_max_diff": rl_diff,
                 "checkpoint_size_bytes": os.path.getsize(out_path),
                 "checkpoint_sha256": L.sha256_file(out_path),
                 "method": f"FX graph-mode static PTQ ({mode}), x86 "
                           f"qconfig, calibration={n_calib} train images"}
        results[tag] = eval_variant(tag, fx, ref, base, out_path, extra)

    # ---------------- E2c: GPU INT8 evidence (NOT SUPPORTED) -------------
    probe = json.load(open(os.path.join(L.DIRS["res_comp"],
                                        "p3_quant_probe.json")))
    e2c = {
        "status": "NOT SUPPORTED",
        "evidence": {
            "dynamic_gpu": probe["gpu_dynamic_int8"],
            "eager_static_gpu": probe["gpu_static_int8_eager"],
            "fx_gpu": {"ok": False,
                       "error": "SegmentationFault (exit 139) during "
                                "CUDA forward of converted FX model; "
                                ".to('cuda') itself succeeds",
                       "log": "/tmp/fxgpu.log (session evidence)"},
            "eager_static_cpu": probe["minimal_conv_x86_eager"],
            "note": "quantized::linear_dynamic, quantized::conv2d.new and "
                    "quantized::linear are unavailable for CUDA (and eager "
                    "CPU kernels are compiled out of this build). Per "
                    "authorization: no unverified CPU-INT8-on-GPU "
                    "substitution was performed. GPU INT8 latency = N/A."}}
    out["e2c_gpu_int8"] = e2c
    log("E2c GPU INT8: NOT SUPPORTED (3 independent failure modes "
        "recorded; nothing forced)")

    out["variants"] = results
    L.json_dump(out, os.path.join(L.DIRS["res_cls"], "e2_quantization.json"))
    log("E2 COMPLETE")
    _logf.close()


if __name__ == "__main__":
    main()