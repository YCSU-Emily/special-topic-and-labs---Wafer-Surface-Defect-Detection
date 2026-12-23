#!/usr/bin/env python
"""
calibrate_dtp_v3.py — Task 4: VALIDATION-first calibration, single test
evaluation, REAL wall-clock latency.

Policies compared on validation (pre-registered rule: highest valid
accuracy; tie within 0.001 -> fewer mean tokens):
  fixed k in {50, 98, 147, 196} and dynamic (argmax of budget predictor).
The selected policy is then evaluated ONCE on the independent test set.
Latency: batch-1 loop with PHYSICAL sequence shortening (real gather),
timed with torch.cuda.synchronize, vs the unpruned model — wall-clock,
not theoretical FLOPs.
Outputs: phase2/results/dtp_v3_calibration.json, dtp_v3_test.json
"""
import json
import os
import sys
import time

import numpy as np
import torch

import p2_paths  # noqa: F401
import common
import research_eval as RE
from dtp_v3 import DTPv3Hybrid

DEVICE = common.get_device()
DATA = common.DEFAULT_DATA_ROOT
FIXED_KS = (50, 98, 147, 196)


def build(ckpt):
    mt = ckpt.get("model_type", "dtp_v3")
    if mt == "dtp_v31":
        from dtp_v31 import DTPv31Hybrid
        cls = DTPv31Hybrid
    else:
        cls = DTPv3Hybrid
    model = cls(num_classes=len(common.EXPECTED_CLASSES),
                **ckpt.get("model_kwargs", {}))
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return model.to(DEVICE)


@torch.no_grad()
def eval_policy(model, X, y, policy):
    """policy: ('fixed', k) or ('dynamic',). Returns acc, mean tokens."""
    model.eval()
    model.dynamic_budget = policy[0] == "dynamic"
    if policy[0] == "fixed":
        model.fixed_eval_k = policy[1]
    preds, kept = [], []
    for i in range(X.shape[0]):
        out = model(X[i:i + 1])
        preds.append(out.argmax(1).item())
        kept.append(model.last_retained_tokens - 1)
    pred = np.array(preds)
    kept = np.array(kept)
    return float((pred == y).mean()), float(kept.mean()), \
        int(kept.min()), int(kept.max()), pred


@torch.no_grad()
def latency_bs1(model, X, n=200, repeats=5):
    model.eval()
    torch.cuda.synchronize()
    # warm-up
    for i in range(min(20, n)):
        model(X[i:i + 1])
    torch.cuda.synchronize()
    totals = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(n):
            model(X[i:i + 1])
        torch.cuda.synchronize()
        totals.append(time.perf_counter() - t0)
    return float(np.mean(totals)) / n * 1e3  # ms per image


def main():
    common.set_seed(42)
    tag = sys.argv[1] if len(sys.argv) > 1 else "dtp_v3"
    ckpt_path = os.path.join(p2_paths.P2_MODELS, f"{tag}_best.pth")
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model = build(ckpt)
    print(f"loaded {ckpt_path} (val_acc={ckpt.get('val_accuracy')})",
          flush=True)

    X_val, y_val = RE.load_split_tensors(DATA, "valid", DEVICE)
    X_test, y_test = RE.load_split_tensors(DATA, "test", DEVICE)

    # ---- validation policy comparison ----
    policies = [("fixed", k) for k in FIXED_KS] + [("dynamic",)]
    valid_results = {}
    for pol in policies:
        acc, mt, mn, mx, _ = eval_policy(model, X_val, y_val, pol)
        key = f"{pol[0]}_{pol[1]}" if pol[0] == "fixed" else "dynamic"
        valid_results[key] = {"acc": round(acc, 4), "mean_tokens": mt,
                              "min_tokens": mn, "max_tokens": mx}
        print(f"[valid] {key:12s}: acc={acc:.4f} tokens={mt:.1f} "
              f"(min {mn}, max {mx})", flush=True)

    # pre-registered rule: max valid acc; tie (<0.001) -> fewer tokens
    best_acc = max(v["acc"] for v in valid_results.values())
    tied = [k for k, v in valid_results.items()
            if v["acc"] >= best_acc - 0.001]
    chosen = min(tied, key=lambda k: valid_results[k]["mean_tokens"])
    print(f"chosen policy (validation rule): {chosen}", flush=True)

    # ---- budget-predictor analysis: WHY dynamic tends to keep-all ----
    model.eval()
    model.dynamic_budget = True
    probs_list = []
    with torch.no_grad():
        for i in range(X_val.shape[0]):
            model(X_val[i:i + 1])
            if model.last_budget_probs is not None:
                probs_list.append(model.last_budget_probs[0].cpu())
    P = torch.stack(probs_list).numpy()
    budget_analysis = {
        "note": "mean predicted probability per budget choice on validation "
                "(dynamic policy); argmax histogram shows the selected k",
        "mean_prob_per_choice": {
            f"k={k}": round(float(P[:, j].mean()), 4)
            for j, k in enumerate(model.budget_choices)},
        "argmax_choice_hist": {
            f"k={k}": int((P.argmax(1) == j).sum())
            for j, k in enumerate(model.budget_choices)},
        "n_images": int(P.shape[0]),
    }
    print(f"[budget] mean probs {budget_analysis['mean_prob_per_choice']} "
          f"argmax {budget_analysis['argmax_choice_hist']}", flush=True)

    # ---- single test evaluation at the chosen policy ----
    pol = ("dynamic",) if chosen == "dynamic" else ("fixed",
                                                    int(chosen.split("_")[1]))
    acc, mt, mn, mx, pred_test = eval_policy(model, X_test, y_test, pol)
    m = common.full_metrics(y_test, pred_test)
    # recompute per-class tokens on test for the chosen policy
    model.eval()
    model.dynamic_budget = pol[0] == "dynamic"
    if pol[0] == "fixed":
        model.fixed_eval_k = pol[1]
    kept_list = []
    with torch.no_grad():
        for i in range(X_test.shape[0]):
            model(X_test[i:i + 1])
            kept_list.append(model.last_retained_tokens - 1)
    kept = np.array(kept_list)
    per_class_tokens = {c: round(float(kept[y_test == j].mean()), 1)
                        for j, c in enumerate(common.EXPECTED_CLASSES)}
    test_out = {"policy": chosen, "accuracy": round(acc, 4),
                "f1_macro": round(m["f1_macro"], 4),
                "mean_tokens_kept": round(mt, 1), "min_tokens": mn,
                "max_tokens": mx, "per_class_tokens": per_class_tokens,
                "token_reduction_pct": round((1 - mt / 196) * 100, 1)}
    print(f"[test] {chosen}: acc={acc:.4f} tokens={mt:.1f} "
          f"(-{test_out['token_reduction_pct']}%)", flush=True)

    # ---- wall-clock latency (bs=1, physical shortening) ----
    def set_pol(p):
        if p[0] == "dynamic":
            model.dynamic_budget = True
        else:
            model.dynamic_budget = False
            model.fixed_eval_k = p[1]

    lat = {}
    for label, p in (("chosen", pol), ("dynamic", ("dynamic",)),
                     ("full196", ("fixed", 196))):
        set_pol(p)
        lat[label] = latency_bs1(model, X_test[:200])
    latency = {**{f"{k}_ms_per_image": round(v, 4) for k, v in lat.items()},
               "speedup_chosen_x": round(lat["full196"] / lat["chosen"], 3),
               "speedup_dynamic_x": round(lat["full196"] / lat["dynamic"], 3),
               "speedup_achieved": bool(lat["full196"] / lat["chosen"] > 1.02),
               "protocol": "bs=1 loop, 200 images, 5 repeats, "
                           "synchronize, warm-up 20 (Phase-1 methodology)"}
    print(f"[latency] chosen={lat['chosen']:.4f} dynamic={lat['dynamic']:.4f} "
          f"full={lat['full196']:.4f} ms/img "
          f"speedup_chosen={latency['speedup_chosen_x']}x", flush=True)

    out = {"model": tag, "val_policy_comparison": valid_results,
           "chosen_policy": chosen, "rule": "max valid acc; tie<0.001 -> "
                                            "fewer tokens",
           "budget_predictor_analysis": budget_analysis,
           "test": test_out, "latency_bs1": latency,
           "phase1_reference": {"e5_full_test_acc": 0.9858,
                                "e5_adaptive_v2_test_acc": 0.7236,
                                "e5f_fixed50_test_acc": 0.7607}}
    with open(os.path.join(p2_paths.P2_RESULTS,
                           f"{tag}_calibration.json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(p2_paths.P2_RESULTS,
                           f"{tag}_test.json"), "w") as f:
        json.dump(test_out, f, indent=2)
    print(f"saved {tag}_calibration.json + {tag}_test.json", flush=True)


if __name__ == "__main__":
    main()