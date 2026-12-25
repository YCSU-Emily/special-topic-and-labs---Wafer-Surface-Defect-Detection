#!/usr/bin/env python
"""p3_e1_precision.py — E1: low-precision inference (FP16 / BF16).
Variants: (a) weight-cast models (saved checkpoints), (b) autocast
reference runs (FP32 weights). VALID-only here; test is freeze-gated.
Records actual execution dtype, logit diffs vs E0, prediction agreement,
numerical stability."""
import json
import os
import subprocess
import sys
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_lib as L                                     # noqa: E402

LOG = os.path.join(L.DIRS["logs"], "p3_e1_precision.log")
_logf = open(LOG, "w")


def log(msg):
    L.log(msg)
    _logf.write(str(msg) + "\n")
    _logf.flush()


def dtype_histogram(model):
    h = {}
    for _, p in model.named_parameters():
        h[str(p.dtype)] = h.get(str(p.dtype), 0) + p.numel()
    return h


def main():
    L.ensure_dirs()
    head = subprocess.run(["git", "-C", L.ROOT, "rev-parse", "--short",
                           "HEAD"], capture_output=True, text=True).stdout
    ref = torch.load(os.path.join(L.DIRS["res_comp"], "e0_valid_logits.pt"),
                     weights_only=False)
    ref_logits, ref_preds = ref["logits"], ref["preds"]
    base = L.CKPT_ORIG["cls_model"]

    results = {}
    for name, dtype, ckpt_dir in [
            ("e1a_fp16_cast", torch.float16, L.DIRS["ckpt_fp16"]),
            ("e1b_bf16_cast", torch.bfloat16, L.DIRS["ckpt_bf16"])]:
        log(f"=== {name} ===")
        model, _ = L.build_original(base, "cpu")
        cast = L.make_cast(model, dtype)          # weights cast, CPU copy
        hist = dtype_histogram(cast)
        # save cast checkpoint (state_dict in cast dtype)
        out_path = os.path.join(ckpt_dir,
                                f"ms_nose_rot_caug_{name.split('_')[1]}.pth")
        saved = L.save_variant(cast, out_path, base, name,
                               extra_meta={"param_dtype_histogram": hist,
                                           "execution_dtype": str(dtype),
                                           "method": "weight_cast"},
                               dtype_note=str(dtype))
        # round-trip verification: rebuild + load + forward equality
        m2, _ = L.build_original(base, "cpu")
        m2.load_state_dict(torch.load(out_path, map_location="cpu",
                                      weights_only=False)["state_dict"])
        m2 = m2.to(dtype)
        x = torch.randn(2, 3, 224, 224).to(dtype)
        with torch.no_grad():
            o1 = cast(x).float()
            o2 = m2(x).float()
        rt_diff = float((o1 - o2).abs().max())
        saved["roundtrip_max_abs_logit_diff"] = rt_diff
        log(f"saved {saved['path']} size={saved['size_bytes']} "
            f"sha256={saved['sha256'][:16]} roundtrip_max_diff={rt_diff}")

        # VALID evaluation on GPU (cast model, inputs cast — NOT autocast)
        gput = torch.load(out_path, map_location=L.GPU, weights_only=False)
        gmodel, _ = L.build_original(base, L.GPU)
        gmodel.load_state_dict({k: v.to(L.GPU) for k, v
                                in gput["state_dict"].items()})
        gmodel = gmodel.to(dtype)
        logits, preds, ys, c2i = L.classify_logits(gmodel, "valid", L.GPU,
                                                    script="p3_e1_precision",
                                                    in_dtype=dtype,
                                                    cast_inputs=True)
        metrics = L.classification_metrics(logits, preds, ys, c2i,
                                            ref_preds=ref_preds,
                                            ref_logits=ref_logits)
        metrics["execution_dtype"] = str(next(gmodel.parameters()).dtype)
        metrics["param_dtype_histogram"] = hist
        metrics["nan_inf_logits"] = int((~torch.isfinite(logits)).sum())
        metrics["checkpoint"] = saved
        # GPU peak memory for this variant (bs=32)
        xb = torch.randn(32, 3, 224, 224, device=L.GPU)
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            for _ in range(3):
                gmodel(xb.to(dtype))
        torch.cuda.synchronize()
        metrics["gpu_peak_mem_bs32_mib"] = round(
            torch.cuda.max_memory_allocated() / 1024**2, 1)
        results[name] = metrics
        log(f"  acc={metrics['accuracy']} f1={metrics['macro_f1']} "
            f"agree={metrics['prediction_agreement_with_ref']} "
            f"logit_MAE={metrics['logit_mae_vs_ref']} "
            f"max|d|={metrics['logit_max_abs_diff_vs_ref']} "
            f"nan_inf={metrics['nan_inf_logits']}")

        # autocast reference (FP32 weights + autocast dtype)
        amodel, _ = L.build_original(base, L.GPU)
        a_logits, a_preds, a_ys, a_c2i = L.classify_logits(
            amodel, "valid", L.GPU, script="p3_e1_precision",
            in_dtype=dtype)
        a_metrics = L.classification_metrics(a_logits, a_preds, a_ys, a_c2i,
                                             ref_preds=ref_preds,
                                             ref_logits=ref_logits)
        a_metrics["method"] = f"autocast({dtype}) on FP32 weights"
        a_metrics["nan_inf_logits"] = int((~torch.isfinite(a_logits)).sum())
        results[name.replace("cast", "autocast")] = a_metrics
        log(f"  autocast: acc={a_metrics['accuracy']} "
            f"agree={a_metrics['prediction_agreement_with_ref']} "
            f"max|d|={a_metrics['logit_max_abs_diff_vs_ref']}")
        torch.save({"logits": logits, "preds": preds},
                   os.path.join(L.DIRS["res_comp"],
                                f"{name}_valid_logits.pt"))

    # stability summary
    summary = {"experiment": "E1_precision", "git_head": head.strip(),
               "seed": L.SEED, "variants": results,
               "notes": ["cast checkpoints keep FP32 original untouched",
                         "BF16 vs FP16 dynamic range differs; both "
                         "reported separately, no cross-inference",
                         "test split NOT touched"]}
    L.json_dump(summary, os.path.join(L.DIRS["res_cls"], "e1_precision.json"))
    log("E1 COMPLETE")
    _logf.close()


if __name__ == "__main__":
    main()