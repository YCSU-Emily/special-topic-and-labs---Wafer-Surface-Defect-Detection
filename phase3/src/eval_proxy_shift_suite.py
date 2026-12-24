#!/usr/bin/env python
"""
eval_proxy_shift_suite.py — Phase 3-D0/D2: proxy imaging-condition shift
suite, Phase 2 protocol.

PROXY SCOPE (user rule, stated everywhere): these are imaging-condition
shifts standing in for fab differences — NOT real cross-fab /
cross-dataset evaluation. No compatible public RGB dataset exists
(evidence: phase3/reports/domain_dataset_search_zh_TW.md).

Shift functions are IDENTICAL to phase2/src/proxy_domain_shift.py
(deterministic; noise generator seeded 123) so numbers are directly
comparable across phases.

Models:
  Phase-3 re-runs : ms_nose_rot_caug, e7_caug,
                   ms_nose_rot_caug_styleaug (if trained)
  Phase-2 cited   : baseline, hybrid, ms_rot_se_focal (E7) — loaded from
                   phase2/results/proxy_domain_shift.csv (same protocol,
                   deterministic eval → directly comparable; cited rows
                   carry source="phase2_cited").

Outputs: phase3/results/proxy_shift_suite.{csv,json}
"""
import csv
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

import p3_paths
import common
import research_eval as RE

DEVICE = common.get_device()
DATA = common.DEFAULT_DATA_ROOT
PHASE2_CSV = os.path.join(p3_paths.PROJECT_ROOT, "phase2", "results",
                         "proxy_domain_shift.csv")


# ---- shift functions: identical to phase2/src/proxy_domain_shift.py ----
def gaussian_blur(X, sigma):
    k = int(2 * round(3 * sigma) + 1)
    x = torch.arange(k, device=X.device, dtype=X.dtype) - (k - 1) / 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    kern = torch.outer(g, g).view(1, 1, k, k).repeat(3, 1, 1, 1)
    pad = k // 2
    return F.conv2d(F.pad(X, (pad, pad, pad, pad), mode="replicate"),
                    kern, groups=3)


def contrast(X, scale):
    m = X.mean(dim=(1, 2, 3), keepdim=True)
    return ((X - m) * scale + m).clamp(0, 1)


def brightness(X, delta):
    return (X + delta).clamp(0, 1)


SHIFTS = (
    ("blur_s0.5", lambda X: gaussian_blur(X, 0.5)),
    ("blur_s1.0", lambda X: gaussian_blur(X, 1.0)),
    ("blur_s2.0", lambda X: gaussian_blur(X, 2.0)),
    ("contrast_x0.7", lambda X: contrast(X, 0.7)),
    ("contrast_x0.5", lambda X: contrast(X, 0.5)),
    ("brightness_-0.15", lambda X: brightness(X, -0.15)),
    ("brightness_+0.15", lambda X: brightness(X, +0.15)),
    ("noise_s0.05", None),
    ("noise_s0.1", None),
    ("noise_s0.2", None),
)
NOISE_SIGMAS = {"noise_s0.05": 0.05, "noise_s0.1": 0.1, "noise_s0.2": 0.2}

P3_MODELS = ("ms_nose_rot_caug", "e7_caug", "ms_nose_rot_caug_styleaug")
P2_CITED = ("baseline", "hybrid", "ms_rot_se_focal")


def load_model_p3(name, device):
    for d in (p3_paths.P3_MODELS, p3_paths.P1_MODELS):
        p = os.path.join(d, f"{name}_best.pth")
        if os.path.exists(p):
            ckpt = torch.load(p, map_location=device, weights_only=False)
            return common.build_model_from_ckpt(ckpt, device)
    return None


def main():
    common.set_seed(42)
    X, y = RE.load_split_tensors(DATA, "test", DEVICE)
    y_np = np.asarray(y)
    rows = []

    def add_row(name, source, sname, pred):
        mm = common.full_metrics(y_np, pred)
        worst_c = min(common.EXPECTED_CLASSES,
                      key=lambda c: mm["per_class"][c]["recall"])
        rows.append({"model": name, "source": source, "shift": sname,
                     "accuracy": round(mm["accuracy"], 4),
                     "f1_macro": round(mm["f1_macro"], 4),
                     "worst_class": worst_c,
                     "worst_class_recall": round(
                         mm["per_class"][worst_c]["recall"], 4)})

    # ---- Phase 3 re-runs ----
    g = torch.Generator(device=DEVICE)
    for name in P3_MODELS:
        model = load_model_p3(name, DEVICE)
        if model is None:
            print(f"[skip] {name}: checkpoint not found", flush=True)
            continue
        model.eval()
        pred = RE.logits_of(model, X).argmax(1).cpu().numpy()
        add_row(name, "phase3_rerun", "clean", pred)
        for sname, fn in SHIFTS:
            if fn is None:
                g.manual_seed(123)
                Xs = (X + NOISE_SIGMAS[sname]
                      * torch.randn(X.shape, generator=g,
                                    device=DEVICE)).clamp(0, 1)
            else:
                Xs = fn(X)
            pred = RE.logits_of(model, Xs).argmax(1).cpu().numpy()
            add_row(name, "phase3_rerun", sname, pred)
            r = rows[-1]
            print(f"[shift] {name} {sname}: acc={r['accuracy']} "
                  f"f1m={r['f1_macro']} worst={r['worst_class_recall']}",
                  flush=True)
        del model
        torch.cuda.empty_cache()

    # ---- Phase 2 cited rows ----
    cited = []
    if os.path.exists(PHASE2_CSV):
        with open(PHASE2_CSV) as f:
            for r in csv.DictReader(f):
                if r["model"] in P2_CITED:
                    cited.append({"model": r["model"],
                                  "source": "phase2_cited",
                                  "shift": r["shift"],
                                  "accuracy": float(r["accuracy"]),
                                  "f1_macro": float(r["f1_macro"]),
                                  "worst_class": r["worst_class"],
                                  "worst_class_recall": float(
                                      r["worst_class_recall"])})
    else:
        print(f"[warn] phase2 csv not found: {PHASE2_CSV}", flush=True)

    all_rows = rows + cited

    # ---- per-model summaries ----
    summary = {}
    for name in {r["model"] for r in all_rows}:
        mr = [r for r in all_rows if r["model"] == name]
        clean = next((r for r in mr if r["shift"] == "clean"), None)
        shifts = [r for r in mr if r["shift"] != "clean"]
        if not shifts:
            continue
        summary[name] = {
            "source": mr[0]["source"],
            "clean_acc": clean["accuracy"] if clean else None,
            "worst_domain_acc": min(r["accuracy"] for r in shifts),
            "worst_domain_shift": min(shifts, key=lambda r: r["accuracy"])
                                  ["shift"],
            "mean_acc_over_shifts": round(float(np.mean(
                [r["accuracy"] for r in shifts])), 4),
            "mean_delta_vs_clean": round(float(np.mean(
                [r["accuracy"] - clean["accuracy"]
                 for r in shifts if clean])), 4) if clean else None,
        }

    out_json = os.path.join(p3_paths.P3_RESULTS, "proxy_shift_suite.json")
    with open(out_json, "w") as f:
        json.dump({"note": "PROXY imaging-condition shifts (NOT real "
                           "cross-fab/cross-dataset; see "
                           "domain_dataset_search_zh_TW.md). Shift "
                           "functions identical to phase2 (deterministic, "
                           "noise seed 123). Phase-2 rows cited, "
                           "protocol-identical.",
                   "summary": summary, "rows": all_rows}, f, indent=2)
    out_csv = os.path.join(p3_paths.P3_RESULTS, "proxy_shift_suite.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "source", "shift",
                                          "accuracy", "f1_macro",
                                          "worst_class",
                                          "worst_class_recall"])
        w.writeheader()
        w.writerows(sorted(all_rows, key=lambda r: (r["model"], r["shift"])))
    print("\n=== SUMMARY ===", json.dumps(summary, indent=2), flush=True)
    print(f"saved {out_csv} and {out_json}", flush=True)


if __name__ == "__main__":
    main()