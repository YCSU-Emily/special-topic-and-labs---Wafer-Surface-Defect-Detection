#!/usr/bin/env python
"""p3_probe_quant.py — feasibility probe for E2 quantization paths.
Records: eager conv-quant kernel availability, eager linear-quant,
FX graph mode (global + linear-only), GPU INT8 (dynamic/static).
Writes results/compression/p3_quant_probe.json + prints evidence."""
import json
import os
import sys
import traceback
import warnings

import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_lib as L                                     # noqa: E402

OUT = {}


def rec(key, fn):
    try:
        r = fn()
        OUT[key] = {"ok": True, "result": r}
        print(f"[OK]   {key}: {r}")
    except Exception as e:
        OUT[key] = {"ok": False, "error": type(e).__name__,
                    "message": str(e)[:400],
                    "traceback_tail": traceback.format_exc().splitlines()[-3:]}
        print(f"[FAIL] {key}: {type(e).__name__}: {str(e)[:200]}")


def minimal_conv_x86():
    torch.backends.quantized.engine = "x86"
    m = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU())
    m.qconfig = torch.ao.quantization.get_default_qconfig("x86")
    prep = torch.ao.quantization.prepare(m, inplace=False)
    with torch.no_grad():
        prep(torch.randn(2, 3, 8, 8))
    q = torch.ao.quantization.convert(prep, inplace=False)
    conv = q[0]
    info = {"conv_type": type(conv).__name__,
            "param_is_quantized": conv.weight().is_quantized(),
            "param_backend": str(conv.weight().device),
            "param_dtype": str(conv.weight().dtype)}
    with torch.no_grad():
        o = q(torch.randn(2, 3, 8, 8))
    info["forward_out"] = tuple(o.shape)
    info["finite"] = bool(torch.isfinite(o).all())
    return info


def minimal_linear_x86():
    torch.backends.quantized.engine = "x86"
    m = nn.Sequential(nn.Linear(8, 4), nn.ReLU(), nn.Linear(4, 2))
    m.qconfig = torch.ao.quantization.get_default_qconfig("x86")
    prep = torch.ao.quantization.prepare(m, inplace=False)
    with torch.no_grad():
        prep(torch.randn(2, 8))
    q = torch.ao.quantization.convert(prep, inplace=False)
    lin = q[0]
    info = {"linear_type": type(lin).__name__,
            "param_is_quantized": lin.weight().is_quantized(),
            "param_dtype": str(lin.weight().dtype)}
    with torch.no_grad():
        o = q(torch.randn(2, 8))
    info["forward_out"] = tuple(o.shape)
    info["finite"] = bool(torch.isfinite(o).all())
    return info


def full_model_fx_global():
    torch.backends.quantized.engine = "x86"
    model, _ = L.build_original(L.CKPT_ORIG["cls_model"], "cpu")
    x = torch.randn(1, 3, 224, 224)
    ref = model(x).detach()
    from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
    from torch.ao.quantization import QConfigMapping
    qm = model.eval().cpu()
    qmap = QConfigMapping().set_global(
        torch.ao.quantization.get_default_qconfig("x86"))
    prep = prepare_fx(qm, qmap, (x,))
    with torch.no_grad():
        for _ in range(4):
            prep(x)
    q = convert_fx(prep)
    with torch.no_grad():
        o = q(x)
    return {"forward": True, "finite": bool(torch.isfinite(o).all()),
            "max_abs_diff_vs_fp32": round(float((o - ref).abs().max()), 4)}


def full_model_fx_linear_only():
    torch.backends.quantized.engine = "x86"
    model, _ = L.build_original(L.CKPT_ORIG["cls_model"], "cpu")
    x = torch.randn(1, 3, 224, 224)
    ref = model(x).detach()
    from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
    from torch.ao.quantization import QConfig, QConfigMapping
    qconf = QConfig(
        activation=torch.ao.quantization.observer.HistogramObserver(
            reduce_range=True, dtype=torch.quint8),
        weight=torch.ao.quantization.observer.PerChannelMinMaxObserver(
            dtype=torch.qint8, qscheme=torch.per_channel_symmetric))
    qm = model.eval().cpu()
    qmap = (QConfigMapping()
             .set_global(qconf)
             .set_object_type_filter(lambda mod: isinstance(mod, nn.Linear),
                                     QConfigMapping.ObjectType.MODULE)
             )
    # simpler: restrict via set_module_name where allowed; use filter approach
    try:
        prep = prepare_fx(qm, qmap, (x,))
    except Exception:
        # fallback: empty mapping + per-module set
        qmap2 = QConfigMapping().set_global(qconf)
        for name, mod in qm.named_modules():
            if isinstance(mod, nn.Linear):
                qmap2.set_module_name(name, qconf)
        # global off: set everything to None first
        qmap2 = QConfigMapping()
        for name, mod in qm.named_modules():
            if isinstance(mod, nn.Linear):
                qmap2.set_module_name(name, qconf)
        qmap = qmap2
        prep = prepare_fx(qm, qmap, (x,))
    with torch.no_grad():
        for _ in range(4):
            prep(x)
    q = convert_fx(prep)
    n_q = sum(1 for m in q.modules()
              if "Quantize" in type(m).__name__)
    with torch.no_grad():
        o = q(x)
    return {"forward": True, "finite": bool(torch.isfinite(o).all()),
            "max_abs_diff_vs_fp32": round(float((o - ref).abs().max()), 4),
            "quantize_nodes": n_q}


def gpu_dynamic():
    model, _ = L.build_original(L.CKPT_ORIG["cls_model"], "cpu")
    dq = L.make_dynamic_int8(model)
    x = torch.randn(1, 3, 224, 224).cuda()
    dQG = dq.to("cuda")
    with torch.no_grad():
        o = dQG(x)
    return {"forward": True, "finite": bool(torch.isfinite(o).all()),
            "out_device": str(o.device)}


def gpu_static():
    torch.backends.quantized.engine = "x86"
    model, _ = L.build_original(L.CKPT_ORIG["cls_model"], "cpu")
    x = torch.randn(1, 3, 224, 224)
    q8 = L.make_static_int8_eager(model, [(x, None)] * 4)
    q8g = q8.to("cuda")
    with torch.no_grad():
        o = q8g(x.cuda())
    return {"forward": True, "finite": bool(torch.isfinite(o).all())}


def autocast_bf16_gpu():
    model, _ = L.build_original(L.CKPT_ORIG["cls_model"], "cuda")
    x = torch.randn(1, 3, 224, 224).cuda()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        o = model(x)
    return {"forward": True, "finite": bool(torch.isfinite(o).all()),
            "out_dtype": str(o.dtype)}


def autocast_fp16_gpu():
    model, _ = L.build_original(L.CKPT_ORIG["cls_model"], "cuda")
    x = torch.randn(1, 3, 224, 224).cuda()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        o = model(x)
    return {"forward": True, "finite": bool(torch.isfinite(o).all()),
            "out_dtype": str(o.dtype)}


def cpu_fp32_bf16():
    model, _ = L.build_original(L.CKPT_ORIG["cls_model"], "cpu")
    m = model.to(torch.bfloat16)
    x = torch.randn(1, 3, 224, 224).to(torch.bfloat16)
    with torch.no_grad():
        o = m(x)
    return {"forward": True, "finite": bool(torch.isfinite(o).all()),
            "out_dtype": str(o.dtype)}


def main():
    rec("minimal_conv_x86_eager", minimal_conv_x86)
    rec("minimal_linear_x86_eager", minimal_linear_x86)
    rec("full_fx_global_static", full_model_fx_global)
    rec("full_fx_linear_only_static", full_model_fx_linear_only)
    rec("gpu_dynamic_int8", gpu_dynamic)
    rec("gpu_static_int8_eager", gpu_static)
    rec("gpu_autocast_fp16", autocast_fp16_gpu)
    rec("gpu_autocast_bf16", autocast_bf16_gpu)
    rec("cpu_bf16_cast", cpu_fp32_bf16)
    OUT["engine"] = torch.backends.quantized.engine
    OUT["fastpath_off"] = L.FASTPATH_OFF
    L.json_dump(OUT, os.path.join(L.DIRS["res_comp"], "p3_quant_probe.json"))
    n_ok = sum(1 for v in OUT.values() if isinstance(v, dict) and v.get("ok"))
    n_all = sum(1 for v in OUT.values() if isinstance(v, dict) and "ok" in v)
    print(f"\nPROBE SUMMARY: {n_ok}/{n_all} paths OK")


if __name__ == "__main__":
    main()