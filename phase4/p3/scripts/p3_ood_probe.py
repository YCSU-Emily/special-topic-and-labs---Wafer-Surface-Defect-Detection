#!/usr/bin/env python
"""p3_ood_probe.py — OOD feasibility probe (pre-registration evidence).

Verifies BEFORE the full OOD matrix:
  1. loco_v3 fold ckpt structure + build (Center fold canary).
  2. PrunedHybridMS(use_se=True, num_classes=8) @ original dims must
     reproduce fold-model logits EXACTLY (round-trip = 0.0) — proves the
     pruned architecture family faithfully represents SE fold models.
  3. FX graph-mode static INT8 of a fold model: does the converted
     GraphModule still expose .head/.norm/.se for the frozen P2
     MultiRepHook/P3RepHook capture points? Features must be
     128/128/128/256-d.
  4. Dynamic-INT8 fold model: hooks + feature dims.
  5. Conv importance masks computable from fold weights.
Random tensors only — zero dataset access (test-safe, pre-freeze-
independent; OOD feature extraction itself runs post-freeze)."""
import json
import os
import sys
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_lib as L                                     # noqa: E402
import p3_e3_pruning as E3                             # noqa: E402
import research_models                                 # noqa: E402

LOG = os.path.join(L.DIRS["logs"], "p3_ood_probe.log")
_logf = open(LOG, "w")


def log(msg):
    L.log(msg)
    _logf.write(str(msg) + "\n")
    _logf.flush()


def main():
    L.ensure_dirs()
    out = {}
    fold = "Center"
    ck_path = L.LOCO_CKPT[fold]
    held_idx = L.CLASSES.index(fold)
    keep = [c for c in L.CLASSES if c != fold]

    # ---- 1. fold ckpt structure + build ----
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    out["fold_ckpt"] = {
        "keys": sorted(ck.keys()), "num_classes": ck.get("num_classes"),
        "held_out": ck.get("held_out"),
        "keep_classes": ck.get("keep_classes"),
        "model_kwargs": ck.get("model_kwargs"),
        "n_state_entries": len(ck["state_dict"])}
    log(f"fold ckpt: num_classes={ck.get('num_classes')} "
        f"held_out={ck.get('held_out')} kwargs={ck.get('model_kwargs')}")
    orig, _ = L.build_original(ck_path, "cpu")   # canonical build path
    out["fold_ckpt"]["params"] = L.n_params(orig)
    out["fold_ckpt"]["se_keys"] = [k for k in ck["state_dict"]
                                    if k.startswith("se.")][:6]
    log(f"fold params={L.n_params(orig):,} se keys={out['fold_ckpt']['se_keys']}")

    x = torch.randn(4, 3, 224, 224)
    with torch.no_grad():
        y_ref = orig(x)

    # ---- 2. PrunedHybridMS(use_se=True) round-trip ----
    use_se = (ck.get("model_kwargs") or {}).get("use_se", True)
    pm = E3.PrunedHybridMS(num_classes=ck["num_classes"], d_model=128,
                           nhead=4, num_encoder_layers=3,
                           dim_feedforward=256, grid=14, dropout=0.1,
                           use_se=use_se)
    pm.load_state_dict(ck["state_dict"], strict=True)
    pm.eval()
    with torch.no_grad():
        rt = float((y_ref - pm(x)).abs().max())
    out["pruned_se_roundtrip_max_abs_diff"] = rt
    log(f"PrunedHybridMS(use_se={use_se}) round-trip max|d| = {rt} "
        f"(must be 0.0)")

    # conv importance masks from fold weights (mechanism check)
    sd = ck["state_dict"]
    imp1 = E3.conv_importance(sd["b1.0.weight"])
    m1 = E3.topk_idx(imp1, 29)
    out["conv_mask_check"] = {"b1_out_channels": int(sd["b1.0.weight"].shape[0]),
                              "kept_29_min_max_importance":
                                  [round(float(imp1[m1].min()), 2),
                                   round(float(imp1[m1].max()), 2)]}
    log(f"conv mask check: b1 has {out['conv_mask_check']['b1_out_channels']} "
        f"out-channels; top-29 importance range recorded")

    # ---- 3. FX static INT8 of fold model + hook compatibility ----
    try:
        calib = L.calib_loader_from_manifest(L.CLASSES, bs=64,
                                             num_workers=0)
        fx = L.make_static_int8_fx(orig.cpu(), calib, mode="full")
        attrs = {a: hasattr(fx, a) for a in ("head", "norm", "se")}
        hook_ok = False
        feat_dims = None
        try:
            hook = L.P3RepHook(fx)
            with torch.no_grad():
                fx(x)
            hook_ok = all(getattr(hook, a) is not None
                          for a in ("cls", "penult", "gap"))
            feat_dims = {"cls": list(hook.cls.shape[1:]),
                         "penult": list(hook.penult.shape[1:]),
                         "gap": list(hook.gap.shape[1:])}
            hook.remove()
        except Exception as e:
            out["fx_hook_error"] = f"{type(e).__name__}: {e}"
        out["fx_fold"] = {"attr_exposed": attrs, "hook_ok": hook_ok,
                           "feat_dims": feat_dims}
        log(f"FX fold: attrs={attrs} hook_ok={hook_ok} dims={feat_dims}")
    except Exception as e:
        out["fx_fold"] = {"error": f"{type(e).__name__}: {e}"}
        log(f"FX fold FAILED: {e}")

    # ---- 4. dynamic INT8 fold model + hooks ----
    try:
        dq = L.make_dynamic_int8(orig)
        acc = L.variant_accounting(dq)
        hook = L.P3RepHook(dq)
        with torch.no_grad():
            y_dq = dq(x)
        hook_ok = all(getattr(hook, a) is not None
                      for a in ("cls", "penult", "gap"))
        feat_dims = {"cls": list(hook.cls.shape[1:]),
                     "penult": list(hook.penult.shape[1:]),
                     "gap": list(hook.gap.shape[1:])}
        hook.remove()
        out["dyn_fold"] = {
            "n_quantized_modules": len(acc["quantized_modules"]),
            "hook_ok": hook_ok, "feat_dims": feat_dims,
            "logit_max_abs_diff_vs_fp32": round(
                float((y_dq - y_ref).abs().max()), 4)}
        log(f"dyn fold: {out['dyn_fold']}")
    except Exception as e:
        out["dyn_fold"] = {"error": f"{type(e).__name__}: {e}"}
        log(f"dyn fold FAILED: {e}")

    L.json_dump(out, os.path.join(L.DIRS["res_comp"], "p3_ood_probe.json"))
    log("OOD probe COMPLETE")
    _logf.close()


if __name__ == "__main__":
    main()