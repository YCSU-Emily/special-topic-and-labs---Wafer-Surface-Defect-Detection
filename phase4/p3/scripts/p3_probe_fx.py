#!/usr/bin/env python
"""p3_probe_fx.py — isolated FX probes. Usage: p3_probe_fx.py <mode>
mode in {hooks_direct, hooks_original, gpu, save}. Each runs in its own
process so a segfault in one does not contaminate others."""
import os
import sys
import warnings

import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_lib as L                                     # noqa: E402
torch.backends.quantized.engine = "x86"

mode = sys.argv[1] if len(sys.argv) > 1 else "hooks_direct"


def build_fx():
    from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
    from torch.ao.quantization import QConfigMapping
    model, _ = L.build_original(L.CKPT_ORIG["cls_model"], "cpu")
    x = torch.randn(1, 3, 224, 224)
    ref = model(x).detach()
    qm = model.eval().cpu()
    qmap = QConfigMapping().set_global(
        torch.ao.quantization.get_default_qconfig("x86"))
    prep = prepare_fx(qm, qmap, (x,))
    with torch.no_grad():
        for _ in range(4):
            prep(x)
    fx = convert_fx(prep)
    return model, qm, fx, x, ref


if mode == "hooks_direct":
    model, qm, fx, x, ref = build_fx()
    print("FX type:", type(fx).__name__, flush=True)
    print("hasattr head:", hasattr(fx, "head"), flush=True)
    print("hasattr norm:", hasattr(fx, "norm"), flush=True)
    print("hasattr se:", hasattr(fx, "se"), flush=True)
    print("named_modules:", sum(1 for _ in fx.named_modules()), flush=True)
    try:
        got = {}
        h = fx.head.register_forward_pre_hook(
            lambda m, i: got.__setitem__("x", i[0]))
        with torch.no_grad():
            fx(x)
        h.remove()
        print("head hook fired:", "x" in got, flush=True)
        if "x" in got:
            print("hook input dtype:", got["x"].dtype,
                  "shape:", tuple(got["x"].shape), flush=True)
    except Exception as e:
        print("head hook FAIL:", type(e).__name__, str(e)[:200], flush=True)
    with torch.no_grad():
        o = fx(x)
    print("fx fwd finite:", bool(torch.isfinite(o).all()),
          "max|d|:", round(float((o - ref).abs().max()), 4), flush=True)

elif mode == "hooks_original":
    # register hooks on ORIGINAL modules before prepare; do they survive
    # convert_fx (if graph targets reference original submodules)?
    from p2_phase1 import MultiRepHook
    model, qm, fx, x, ref = build_fx()
    hook = MultiRepHook(qm)
    try:
        with torch.no_grad():
            fx(x)
        print("ORIGINAL-module hook after convert: fired=",
              hook.cls is not None, flush=True)
        if hook.cls is not None:
            print("  cls shape:", tuple(hook.cls.shape),
                  "dtype:", hook.cls.dtype, flush=True)
    except Exception as e:
        print("ORIGINAL-module hook FAIL:", type(e).__name__,
              str(e)[:200], flush=True)
    hook.remove()

elif mode == "gpu":
    model, qm, fx, x, ref = build_fx()
    print("converting FX to cuda...", flush=True)
    fxg = fx.to("cuda")
    print("to(cuda) done, running...", flush=True)
    with torch.no_grad():
        og = fxg(x.cuda())
    print("FX-on-GPU: finite", bool(torch.isfinite(og).all()), flush=True)

elif mode == "save":
    # save the FX-converted state for checkpoint recording
    model, qm, fx, x, ref = build_fx()
    out = os.path.join(L.DIRS["ckpt_int8"], "ms_fx_probe.pt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save({"fx_state": fx.state_dict._metadata
                if hasattr(fx.state_dict, "_metadata") else None,
                "note": "probe only"}, out)
    print("saved probe ckpt", out, flush=True)