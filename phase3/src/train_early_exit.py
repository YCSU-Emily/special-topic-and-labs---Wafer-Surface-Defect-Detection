#!/usr/bin/env python
"""
train_early_exit.py — Phase 3-C3: early-exit classifier on frozen backbone
features. Motivation from C1 breakdown: at bs1 the 3-layer transformer
encoder is 43-59% of wall-clock (NOT the CNN backbone), so the biggest
practical lever is SKIPPING the encoder entirely — if a head on backbone
features can hold accuracy.

Design:
  * backbone = ms_nose_rot_caug (Phase 3-A selected model), FROZEN
  * early-exit path: fused = pool(f4)+pool(lat3(f3))+pool(lat2(f2)) → SE
    (Identity here) → global-avg-pool → head
  * two head variants (both trained, both reported — no cherry-picking):
      linear : Linear(128, 9)
      mlp    : Linear(128,128) + GELU + Linear(128, 9)
  * protocol: Adam 1e-3, bs16, 15 epochs, seed 42, best-by-VAL (rule 6);
    test evaluated ONCE after val selection.
  * latency: clean bs1 (warmup 50 + 200 timed, median, perf_counter+sync)
    for full model vs each early-exit path, SAME RUN (internal consistency).

Outputs: phase3/results/early_exit_results.{csv,json}, head checkpoints
phase3/models/early_exit_{linear,mlp}_best.pth, history CSVs.
"""
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets

import p3_paths
import common
import research_eval as RE

DEVICE = common.get_device()
DATA = common.DEFAULT_DATA_ROOT
SEED = 42
EPOCHS = 15
BASE = "ms_nose_rot_caug"


def load_base(device):
    for d in (p3_paths.P3_MODELS, p3_paths.P1_MODELS):
        p = os.path.join(d, f"{BASE}_best.pth")
        if os.path.exists(p):
            ckpt = torch.load(p, map_location=device, weights_only=False)
            return common.build_model_from_ckpt(ckpt, device), p
    raise FileNotFoundError(BASE)


def backbone_features(model, x):
    """Replicate HybridMS.forward up to (and including) SE."""
    f1 = model.b1(x)
    f2 = model.b2(f1)
    f3 = model.b3(f2)
    f4 = model.b4(f3)
    fused = model.pool(f4) + model.pool(model.lat3(f3)) \
        + model.pool(model.lat2(f2))
    return model.se(fused)          # (B, 128, 14, 14)


class EarlyExitHead(nn.Module):
    def __init__(self, kind, d=128, n=9):
        super().__init__()
        self.kind = kind
        if kind == "linear":
            self.net = nn.Linear(d, n)
        else:
            self.net = nn.Sequential(nn.Linear(d, d), nn.GELU(),
                                     nn.Linear(d, n))

    def forward(self, fused):
        h = fused.mean(dim=(2, 3))   # global avg pool -> (B, D)
        return self.net(h)


def run_forward(model, head, x):
    return head(backbone_features(model, x))


def timed(model, head, X1, warmup=50, n=200, full=False):
    fn = (lambda x: model(x)) if full else (lambda x: run_forward(model, head, x))
    with torch.no_grad():
        for _ in range(warmup):
            fn(X1)
        torch.cuda.synchronize()
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn(X1)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(ts))


def main():
    common.set_seed(SEED)
    model, base_path = load_base(DEVICE)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    tf_train = common.get_transforms(True)
    tf_eval = common.get_transforms(False)

    def loader(split, tf, shuffle):
        ds = datasets.ImageFolder(os.path.join(DATA, split), transform=tf)
        return DataLoader(ds, batch_size=16, shuffle=shuffle,
                          num_workers=4), ds

    train_loader, train_ds = loader("train", tf_train, True)
    valid_loader, valid_ds = loader("valid", tf_eval, False)
    test_loader, test_ds = loader("test", tf_eval, False)

    X1 = next(iter(test_loader))[0][:1].to(DEVICE)
    lat_full = timed(model, None, X1, full=True)
    print(f"[latency] full model bs1 median = {lat_full:.4f} ms", flush=True)

    results = {"base_model": BASE, "base_checkpoint":
               os.path.relpath(base_path, p3_paths.PROJECT_ROOT),
               "frozen_backbone": True, "seed": SEED, "epochs": EPOCHS,
               "bs1_full_model_ms_median": round(lat_full, 4),
               "heads": {}}

    for kind in ("linear", "mlp"):
        common.set_seed(SEED)
        head = EarlyExitHead(kind).to(DEVICE)
        opt = torch.optim.Adam(head.parameters(), lr=1e-3)
        hist = []
        best_val, best_state, best_ep = -1, None, -1
        for ep in range(1, EPOCHS + 1):
            head.train()
            tot = correct = 0
            for x, y in train_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                opt.zero_grad()
                logits = run_forward(model, head, x)
                loss = F.cross_entropy(logits, y)
                loss.backward()
                opt.step()
                tot += x.shape[0]
                correct += (logits.detach().argmax(1) == y).sum().item()
            head.eval()
            vcorr = vtot = 0
            with torch.no_grad():
                for x, y in valid_loader:
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    vtot += x.shape[0]
                    vcorr += (run_forward(model, head, x).argmax(1) == y
                              ).sum().item()
            vacc = vcorr / vtot
            hist.append({"epoch": ep, "train_acc": round(correct / tot, 4),
                         "valid_acc": round(vacc, 4)})
            print(f"[{kind}] epoch {ep:2d}/{EPOCHS} train="
                  f"{correct/tot:.4f} val={vacc:.4f}", flush=True)
            if vacc > best_val:
                best_val, best_ep = vacc, ep
                best_state = {k: v.detach().clone()
                             for k, v in head.state_dict().items()}

        head.load_state_dict(best_state)
        # --- latency of early-exit path (same run, clean protocol) ---
        lat_ee = timed(model, head, X1)
        # --- single final test evaluation (rule 6: selection was by val) ---
        preds, ys = [], []
        with torch.no_grad():
            for x, y in test_loader:
                preds.append(run_forward(model, head, x.to(DEVICE))
                             .argmax(1).cpu())
                ys.append(y)
        pred = torch.cat(preds).numpy()
        y_np = torch.cat(ys).numpy()
        mm = common.full_metrics(y_np, pred)
        worst = min(common.EXPECTED_CLASSES,
                    key=lambda c: mm["per_class"][c]["recall"])
        ck = {"kind": "early_exit", "head": kind, "base": BASE,
              "state_dict": best_state, "best_val": best_val,
              "best_epoch": best_ep, "seed": SEED}
        out_p = os.path.join(p3_paths.P3_MODELS,
                            f"early_exit_{kind}_best.pth")
        torch.save(ck, out_p)
        hist_p = os.path.join(p3_paths.P3_RESULTS,
                              f"early_exit_{kind}_history.csv")
        with open(hist_p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["epoch", "train_acc",
                                               "valid_acc"])
            w.writeheader()
            w.writerows(hist)

        results["heads"][kind] = {
            "best_val_acc": round(best_val, 4), "best_epoch": best_ep,
            "test_acc": round(mm["accuracy"], 4),
            "test_f1_macro": round(mm["f1_macro"], 4),
            "worst_class": worst,
            "worst_class_recall": round(
                mm["per_class"][worst]["recall"], 4),
            "per_class_recall": {c: round(mm["per_class"][c]["recall"], 4)
                                 for c in common.EXPECTED_CLASSES},
            "bs1_latency_ms_median": round(lat_ee, 4),
            "speedup_vs_full": round(lat_full / lat_ee, 3),
            "head_params": sum(p.numel() for p in head.parameters()),
            "checkpoint": os.path.relpath(out_p, p3_paths.PROJECT_ROOT),
            "history_csv": os.path.relpath(hist_p, p3_paths.PROJECT_ROOT),
        }
        print(f"[{kind}] BEST val={best_val:.4f}@ep{best_ep} → test "
              f"acc={mm['accuracy']:.4f} f1m={mm['f1_macro']:.4f} | "
              f"bs1 {lat_ee:.4f}ms vs full {lat_full:.4f}ms "
              f"(speedup {lat_full/lat_ee:.2f}x)", flush=True)

    out_json = os.path.join(p3_paths.P3_RESULTS, "early_exit_results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    out_csv = os.path.join(p3_paths.P3_RESULTS, "early_exit_results.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["head", "best_val_acc", "best_epoch", "test_acc",
                    "test_f1_macro", "worst_class", "worst_class_recall",
                    "bs1_latency_ms_median", "speedup_vs_full",
                    "head_params"])
        for kind, r in results["heads"].items():
            w.writerow([kind, r["best_val_acc"], r["best_epoch"],
                        r["test_acc"], r["test_f1_macro"], r["worst_class"],
                        r["worst_class_recall"], r["bs1_latency_ms_median"],
                        r["speedup_vs_full"], r["head_params"]])
    print(f"saved {out_json} and {out_csv}", flush=True)


if __name__ == "__main__":
    main()