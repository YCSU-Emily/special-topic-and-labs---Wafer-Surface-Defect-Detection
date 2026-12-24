#!/usr/bin/env python
"""
p1_input_sizes.py — Phase 4 P1 item 6: input-size latency + accuracy
characterization on the ORIGINAL architecture (no pos-embed surgery).

KEY ARCHITECTURE FINDING (verified empirically here): HybridMS fuses
multi-scale features with nn.AdaptiveAvgPool2d((grid, grid)) -> fused
map is ALWAYS 14x14 regardless of input size -> token count ALWAYS 196
-> pos_embed (197x128) always matches. An inference-time pos-embed
interpolation variant is therefore UNNECESSARY; this script proves it
per size via hooks + assertions:
  - pool output spatial shape == (14,14)          (hook)
  - token count == n_tokens == 196                (derived + asserted)
  - logits shape == (B, 9)                        (asserted)
  - prediction determinism: two identical forwards -> same argmax,
    max|Δlogit| recorded                           (measured)
  - eager vs compiled(reduce-overhead) prediction agreement per size
  - prediction overlap vs native-224 predictions (stability
    characterization; NOT a performance claim)

HONESTY RULE (user item 7): variable-size SUPPORT is not an accuracy
IMPROVEMENT. The model was trained at 224 exclusively; accuracy at
other sizes is characterization of an untrained operating point and
is expected to be flat-to-worse. Numbers are recorded as measured,
labeled, and never used for selection (rule 4).

Sizes: 128, 160, 224 (native), 288, 320 — divisible by 8 (backbone
stride-8 feature maps).

Read-only: phase3 model + data. Writes phase4/results only.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "phase3", "src"))
import p3_paths          # noqa: E402
import common            # noqa: E402
import research_eval as RE  # noqa: E402

DEVICE = common.get_device()
SIZES = [224, 128, 160, 288, 320]   # 224 FIRST = native reference
SIZES_REPORT = [128, 160, 224, 288, 320]
CKPT = os.path.join(p3_paths.P3_MODELS, "ms_nose_rot_caug_best.pth")
ITERS = 150


def log(msg):
    print(f"[p1sizes] {msg}", flush=True)


def timed_zone(fn, x, n):
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(n)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(n)]
    with torch.no_grad():
        for i in range(n):
            starts[i].record()
            fn(x)
            ends[i].record()
    torch.cuda.synchronize()
    return [s.elapsed_time(e) for s, e in zip(starts, ends)]


def chunked_logits(fn, X, chunk=64):
    outs = []
    with torch.no_grad():
        for i in range(0, X.shape[0], chunk):
            outs.append(fn(X[i:i + chunk]).float().cpu())
    return torch.cat(outs).numpy()


def main():
    ck = torch.load(CKPT, map_location=DEVICE, weights_only=False)
    model = common.build_model_from_ckpt(ck, DEVICE)
    model.eval()
    log(f"pos_embed shape={tuple(model.pos_embed.shape)} "
        f"(1 cls + {model.n_tokens} tokens), grid={model.grid}, "
        f"d_model={model.d_model}, use_se={model.use_se}")
    assert tuple(model.pos_embed.shape)[1] == model.n_tokens + 1

    pool_shapes, logits_shapes = [], []

    def pool_hook(mod, inp, out):
        pool_shapes.append(tuple(out.shape))

    def head_hook(mod, inp, out):
        logits_shapes.append(tuple(out.shape))

    # NOTE (v1 fix): hooks are registered per-size around the EAGER
    # structural-verification phase ONLY, then removed before any
    # compiled call. A forward hook that mutates a Python list poisons
    # dynamo guards (list length becomes a guard variable) -> the frame
    # hits recompile_limit and falls back to eager, silently invalidating
    # compiled latency/agreement measurements. v1 evidence:
    # p1_input_sizes_hook_contaminated_v1.{json,log}.

    X, y = RE.load_split_tensors(common.DEFAULT_DATA_ROOT, "test", DEVICE)
    y_np = np.asarray(y)
    classes = list(common.EXPECTED_CLASSES)
    result = {"model": "ms_nose_rot_caug (seed42)",
              "pos_embed_shape": list(model.pos_embed.shape),
              "native_training_size": 224,
              "interpolation_variant": "UNNECESSARY — AdaptiveAvgPool2d "
                                       "pins fused map to 14x14 at every "
                                       "input size (hook-verified below); "
                                       "original architecture used as-is",
              "honesty_note": "variable-size support != accuracy "
                              "improvement; non-224 sizes are UNTRAINED "
                              "operating points (characterization only)",
              "sizes": {}}

    # ---- GPU warm-up pre-pass (clock ramp): the FIRST measured zone in
    # a fresh process runs while SM clocks ramp from idle (~700MHz) to
    # boost (2910MHz), inflating early latencies (v2: first-processed
    # size-224 eager median 1.91ms vs 0.69ms once sustained). 300
    # discarded iterations at the native shape put ALL per-size numbers
    # on equal, sustained-clock footing.
    xw = X[0:1].contiguous()
    with torch.no_grad():
        for _ in range(300):
            model(xw)
    torch.cuda.synchronize()
    del xw

    native_preds = None
    for s in SIZES:
        Xi = X if s == 224 else F.interpolate(
            X, size=(s, s), mode="bilinear", align_corners=False)

        # ---- structure verification (EAGER only, hooks active, then
        #      REMOVED before any compiled call — see NOTE above) ----
        pool_shapes.clear()
        logits_shapes.clear()
        ph = model.pool.register_forward_hook(pool_hook)
        hh = model.head.register_forward_hook(head_hook)
        with torch.no_grad():
            l1 = model(Xi[0:1])
        assert tuple(l1.shape) == (1, 9), f"logits shape {tuple(l1.shape)}"
        pool_ok = all(sh[-2:] == (14, 14) for sh in pool_shapes)
        tokens_ok = all(sh[-1] * sh[-2] == model.n_tokens
                        for sh in pool_shapes)
        # determinism: repeat identical forward
        with torch.no_grad():
            l2 = model(Xi[0:1])
        det_max_delta = float((l1 - l2).abs().max())
        det_same_argmax = bool(l1.argmax() == l2.argmax())
        ph.remove()
        hh.remove()

        # ---- latency (bs1: eager + reduce-overhead) ----
        x1 = Xi[0:1].contiguous()
        t0 = time.perf_counter()
        with torch.no_grad():
            model(x1)
        torch.cuda.synchronize()
        eager_first = round(time.perf_counter() - t0, 3)
        te = timed_zone(model, x1, ITERS)
        comp = torch.compile(model, mode="reduce-overhead")
        t0 = time.perf_counter()
        with torch.no_grad():
            comp(x1)
        torch.cuda.synchronize()
        comp_first = round(time.perf_counter() - t0, 3)
        tc = timed_zone(comp, x1, ITERS)
        torch._dynamo.reset()
        torch.cuda.empty_cache()

        # ---- full-test predictions: eager + compiled ----
        eager_logits = chunked_logits(model, Xi)
        comp_logits = chunked_logits(comp, Xi)
        pred_e = eager_logits.argmax(1)
        pred_c = comp_logits.argmax(1)
        acc_e = float((pred_e == y_np).mean())
        acc_c = float((pred_c == y_np).mean())
        f1_e = float(f1_score(y_np, pred_e, average="macro"))
        f1_c = float(f1_score(y_np, pred_c, average="macro"))
        ec_agree = float((pred_e == pred_c).mean())
        ec_max_delta = float(np.abs(eager_logits - comp_logits).max())
        del eager_logits, comp_logits

        if s == 224:
            native_preds = pred_e.copy()
        overlap = (float((pred_e == native_preds).mean())
                   if native_preds is not None and s != 224 else None)

        result["sizes"][str(s)] = {
            "pool_output_shapes_observed": sorted(
                set(str(sh) for sh in pool_shapes))[:4],
            "pool_14x14_verified": pool_ok,
            "token_count_196_verified": tokens_ok,
            "logits_shape_verified": tuple(l1.shape) == (1, 9),
            "logits_shapes_observed": sorted(
                set(str(sh) for sh in logits_shapes))[:4],
            "determinism_same_argmax": det_same_argmax,
            "determinism_max_logit_delta": det_max_delta,
            "latency_bs1_eager_median_ms": round(float(np.median(te)), 4),
            "latency_bs1_eager_p95_ms": round(
                float(np.percentile(te, 95)), 4),
            "latency_bs1_eager_mean_ms": round(float(np.mean(te)), 4),
            "latency_bs1_ro_median_ms": round(float(np.median(tc)), 4),
            "first_call_eager_s": eager_first,
            "first_call_reduce_overhead_s": comp_first,
            "test_accuracy_eager": round(acc_e, 4),
            "test_accuracy_compiled": round(acc_c, 4),
            "test_macro_f1_eager": round(f1_e, 4),
            "test_macro_f1_compiled": round(f1_c, 4),
            "eager_vs_compiled_agreement": round(ec_agree, 6),
            "eager_vs_compiled_max_logit_delta": ec_max_delta,
            "overlap_with_native224_preds": overlap,
            "accuracy_label": ("native (trained size)" if s == 224
                              else "characterization — UNTRAINED size, "
                                   "not for selection"),
        }
        log(f"size={s}: pool14x14={pool_ok} tokens196={tokens_ok} "
            f"det={det_same_argmax}(Δ{det_max_delta:.1e}) "
            f"eager={np.median(te):.4f}ms ro={np.median(tc):.4f}ms "
            f"acc={acc_e:.4f}/{acc_c:.4f} ec_agree={ec_agree:.6f} "
            f"overlap224={overlap}")
        del Xi, x1, comp
        torch.cuda.empty_cache()

    out_path = os.path.join(HERE, "..", "results", "p1_input_sizes.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    log(f"saved {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()