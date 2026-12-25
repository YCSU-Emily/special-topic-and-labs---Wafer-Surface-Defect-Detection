#!/usr/bin/env python
"""p3_e0_baseline.py — E0: FP32 baseline.
Compression metrics (params/size/FLOPs/memory), reference latency probes,
VALID classification evaluation + saved reference logits for agreement
comparisons. Test split is NOT touched (freeze-gated later)."""
import json
import os
import subprocess
import sys
import time
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_lib as L                                     # noqa: E402

LOG = os.path.join(L.DIRS["logs"], "p3_e0_baseline.log")
_logf = open(LOG, "w")


def log(msg):
    L.log(msg)
    _logf.write(str(msg) + "\n")
    _logf.flush()


def main():
    L.ensure_dirs()
    head = subprocess.run(["git", "-C", L.ROOT, "rev-parse", "--short",
                           "HEAD"], capture_output=True, text=True).stdout
    out = {"experiment": "E0_fp32_baseline", "git_head": head.strip(),
           "fastpath_off": L.FASTPATH_OFF, "seed": L.SEED}

    model, ck = L.build_original(L.CKPT_ORIG["cls_model"], "cpu")
    out["checkpoint"] = {"path": os.path.relpath(L.CKPT_ORIG["cls_model"],
                                                  L.ROOT),
                         "sha256": L.sha256_file(L.CKPT_ORIG["cls_model"]),
                         "size_bytes": os.path.getsize(
                             L.CKPT_ORIG["cls_model"])}
    out["parameters"] = {"trainable": L.n_params(model),
                         "state_dict": L.state_param_count(
                             ck["state_dict"])}

    # ---- FLOPs (torch FlopCounterMode, bs=1) ----
    from torch.utils.flop_counter import FlopCounterMode
    x1 = torch.randn(1, 3, 224, 224)
    with torch.no_grad(), FlopCounterMode(display=False) as fcm:
        model(x1)
    out["flops_bs1"] = fcm.get_total_flops()
    log(f"FLOPs bs1 = {out['flops_bs1']:,} (torch FlopCounterMode)")

    # ---- GPU peak memory (bs=32 forward) + reference latency ----
    gmodel, _ = L.build_original(L.CKPT_ORIG["cls_model"], L.GPU)
    xb = torch.randn(32, 3, 224, 224, device=L.GPU)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    with torch.no_grad():
        for _ in range(5):
            gmodel(xb)
    torch.cuda.synchronize()
    out["gpu_peak_mem_bs32_mib"] = round(
        torch.cuda.max_memory_allocated() / 1024**2, 1)
    # reference latency bs1 (P1-style mini protocol; full bench is frozen
    # later in p3_benchmark.py)
    x1g = x1.cuda()
    with torch.no_grad():
        for _ in range(20):
            gmodel(x1g)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(100):
            gmodel(x1g)
    torch.cuda.synchronize()
    out["gpu_latency_ref_bs1_ms"] = round(
        (time.perf_counter() - t0) / 100 * 1e3, 4)
    log(f"GPU peak mem bs32 = {out['gpu_peak_mem_bs32_mib']} MiB; "
        f"ref latency bs1 = {out['gpu_latency_ref_bs1_ms']} ms "
        f"(fastpath OFF)")

    # ---- CPU peak memory: subprocess RSS-delta method (tracemalloc
    # cannot see torch native allocations; recorded 0.0 -> replaced) ----
    import resource
    import subprocess as sp
    import textwrap

    def _rss(iters, bs=1):
        code = textwrap.dedent(f"""
            import sys, resource, torch
            sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r})
            import p3_lib as L
            model, _ = L.build_original(L.CKPT_ORIG['cls_model'], 'cpu')
            x = torch.randn({bs}, 3, 224, 224)
            with torch.no_grad():
                for _ in range({iters}):
                    model(x)
            print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        """)
        r = sp.run([sys.executable, "-c", code], capture_output=True,
                   text=True)
        return int(r.stdout.strip().splitlines()[-1])  # KiB

    rss_ctrl = _rss(0)
    rss_fwd1 = _rss(10, bs=1)
    rss_fwd32 = _rss(3, bs=32)
    out["cpu_peak_mem_bs1_mib_rss_delta"] = round(
        (rss_fwd1 - rss_ctrl) / 1024, 1)
    out["cpu_peak_mem_bs32_mib_rss_delta"] = round(
        (rss_fwd32 - rss_ctrl) / 1024, 1)
    out["cpu_peak_mem_method"] = (
        "subprocess ru_maxrss delta vs load-only control; bs1 delta may "
        "be below RSS resolution (activations fit in already-reserved "
        "arenas) — bs32 delta reported as the reliable CPU memory "
        "indicator; tracemalloc N/A (cannot see torch native allocs)")
    log(f"CPU peak RSS delta: bs1 x10 = "
        f"{out['cpu_peak_mem_bs1_mib_rss_delta']} MiB, "
        f"bs32 x3 = {out['cpu_peak_mem_bs32_mib_rss_delta']} MiB")
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(20):
            model(x1)
    out["cpu_latency_ref_bs1_ms"] = round(
        (time.perf_counter() - t0) / 20 * 1e3, 2)
    log(f"CPU ref latency bs1 = {out['cpu_latency_ref_bs1_ms']} ms")

    # ---- VALID classification evaluation (reference logits saved) ----
    logits, preds, ys, c2i = L.classify_logits(
        L.build_original(L.CKPT_ORIG["cls_model"], L.GPU)[0],
        "valid", L.GPU, script="p3_e0_baseline")
    metrics = L.classification_metrics(logits, preds, ys, c2i)
    out["valid_metrics"] = metrics
    out["ckpt_meta_val_accuracy"] = ck.get("val_accuracy")
    delta = abs(metrics["accuracy"] - ck.get("val_accuracy", -1))
    out["valid_acc_matches_ckpt_meta"] = bool(delta < 5e-4)
    log(f"VALID acc = {metrics['accuracy']} (ckpt meta "
        f"{ck.get('val_accuracy')}, match={out['valid_acc_matches_ckpt_meta']})"
        f" macroF1 = {metrics['macro_f1']} "
        f"worst-recall = {metrics['worst_class_recall']}")
    torch.save({"logits": logits, "preds": preds, "ys": ys,
                "class_to_idx": c2i},
               os.path.join(L.DIRS["res_comp"], "e0_valid_logits.pt"))

    # ---- cited references (NOT P3 measurements) ----
    out["cited_references"] = {
        "test_acc_phase3": 0.9858, "test_macro_f1_phase3": 0.9857,
        "source": "phase3/results/phase3_final_summary.json (frozen)",
        "p1_eager_bs1_ms": 0.688,
        "p1_source": "phase4/results/p1_inference_validation.json",
        "note": "P1 latency measured WITH MHA fastpath ON; P3 runs all "
                "variants with fastpath OFF for internal fairness."}

    L.json_dump(out, os.path.join(L.DIRS["res_comp"], "p3_e0_baseline.json"))
    L.json_dump(metrics, os.path.join(L.DIRS["res_cls"], "e0_valid.json"))
    log("E0 COMPLETE")
    _logf.close()


if __name__ == "__main__":
    main()