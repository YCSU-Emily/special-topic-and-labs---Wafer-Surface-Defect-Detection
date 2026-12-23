#!/usr/bin/env python
"""
research_eval.py — PART 2/6: research-grade evaluation of the upgrade models
AND extended metrics for every model.

Sections (all on the INDEPENDENT test/ folder; valid/ only for calibration):
  1. test metrics      : accuracy, macro P/R/F1, worst-class recall, per-class
  2. rotation robust. : 0/15/30/45/90/135/180/225/270/315 deg, bilinear vs
                        nearest interpolation impact analysis
  3. noise robustness : additive Gaussian noise sigma in {0.05,0.1,0.2}
  4. energy pruning   : training-free adaptive token budget (tau sweep) on
                        trained hybrids — per-class token usage, FLOPs
  5. uncertainty      : temperature scaling (fit on valid), ECE, MC dropout,
                        predictive entropy, OOD AUROC on SYNTHETIC OOD set
                        (noise/gradient/checkerboard/blob textures — NOT
                        rotated wafer images, which are in-distribution)
  6. peak GPU memory  : during a full test-set inference pass (bs=16)

Outputs: results/research_metrics.csv, rotation_sweep.csv, noise_robustness.csv,
energy_pruning.csv, uncertainty_results.json, plots/research_*.png
"""
import argparse
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DEFAULT_DATA_ROOT, EXPECTED_CLASSES, MODELS_DIR,
                    PLOTS_DIR, RESULTS_DIR, build_model_from_ckpt,
                    full_metrics, get_device, get_transforms, save_json,
                    set_seed)

NINE = len(EXPECTED_CLASSES)


# ---------------------------------------------------------------- helpers
def load_model(name, device):
    for cand in (f"{name}_best.pth", f"{name}.pth"):
        p = os.path.join(MODELS_DIR, cand)
        if os.path.exists(p):
            ckpt = torch.load(p, map_location=device, weights_only=False)
            return build_model_from_ckpt(ckpt, device), ckpt, p
    raise FileNotFoundError(name)


def load_split_tensors(data_root, split, device):
    tf = get_transforms(False)
    ds = datasets.ImageFolder(os.path.join(data_root, split), transform=tf)
    assert ds.classes == EXPECTED_CLASSES
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4)
    xs, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            xs.append(x.to(device))
            ys.append(y.numpy())
    return torch.cat(xs), np.concatenate(ys)


@torch.no_grad()
def logits_of(model, X, bs=64):
    model.eval()
    outs = []
    for i in range(0, X.shape[0], bs):
        outs.append(model(X[i:i + bs]))
    return torch.cat(outs)


def rotate_tensor(X, deg, mode="bilinear"):
    """Rotate a (B,3,H,W) tensor by deg using F.affine_grid (same code path
    for every model => identical transformed images)."""
    theta = torch.zeros(X.shape[0], 2, 3, device=X.device, dtype=X.dtype)
    rad = float(deg) * np.pi / 180.0
    c, s = np.cos(rad), np.sin(rad)
    theta[:, 0, 0] = c; theta[:, 0, 1] = -s
    theta[:, 1, 0] = s; theta[:, 1, 1] = c
    grid = F.affine_grid(theta, X.shape, align_corners=False)
    return F.grid_sample(X, grid, mode=mode, align_corners=False,
                           padding_mode="zeros")


def ece(probs, y_true, n_bins=15):
    conf = probs.max(1)
    pred = probs.argmax(1)
    correct = (pred == y_true).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (conf > lo) & (conf <= hi) if b else (conf >= lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        acc = correct[mask].mean().item()
        cf = conf[mask].mean().item()
        e += mask.sum().item() / n * abs(acc - cf)
    return e


def synthetic_ood(n_per_type=60, size=224, device="cuda", seed=0):
    """OOD set that is NOT in-distribution wafer imagery: pure noise,
    gradients, checkerboards, random blobs. Rotated wafer images are NOT
    used (they remain in-distribution)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    imgs = []
    for _ in range(n_per_type):  # gaussian noise
        imgs.append(torch.rand(3, size, size, generator=g))
    for _ in range(n_per_type):  # linear gradients
        gx = torch.linspace(0, 1, size)
        gy = torch.linspace(0, 1, size)
        grid = torch.stack(torch.meshgrid(gx, gy, indexing="ij"))
        r = torch.rand(3, generator=g)
        chans = [(grid[0] * r[i] + grid[1] * (1 - r[i])).clamp(0, 1)
                 for i in range(3)]
        imgs.append(torch.stack(chans))
    for _ in range(n_per_type):  # checkerboard
        c = 8 + int(torch.randint(4, 32, (1,), generator=g).item())
        ii = torch.arange(size)
        chk = ((ii[None, :] // c + ii[:, None] // c) % 2).float()
        imgs.append(chk.unsqueeze(0).repeat(3, 1, 1) *
                    (0.5 + 0.5 * torch.rand(3, 1, 1, generator=g)))
    for _ in range(n_per_type):  # random low-freq blobs
        low = torch.rand(3, size // 16, size // 16, generator=g)
        imgs.append(F.interpolate(low.unsqueeze(0), size=(size, size),
                                   mode="bilinear", align_corners=False)[0])
    X = torch.stack(imgs).clamp(0, 1).to(device)
    return X  # (N,3,H,W)


# ---------------------------------------------------------------- sections
def sec_test_metrics(model_names, data_root, device):
    rows = []
    for name in model_names:
        model, ckpt, _ = load_model(name, device)
        X, y = load_split_tensors(data_root, "test", device)
        logits = logits_of(model, X)
        pred = logits.argmax(1).cpu().numpy()
        m = full_metrics(y, pred)
        worst = min(m["per_class"][c]["recall"] for c in EXPECTED_CLASSES)
        worst_c = min(EXPECTED_CLASSES,
                      key=lambda c: m["per_class"][c]["recall"])
        rows.append({
            "model": name,
            "params": sum(p.numel() for p in model.parameters()),
            "accuracy": round(m["accuracy"], 4),
            "precision_macro": round(m["precision_macro"], 4),
            "recall_macro": round(m["recall_macro"], 4),
            "f1_macro": round(m["f1_macro"], 4),
            "f1_weighted": round(m["f1_weighted"], 4),
            "worst_class_recall": round(worst, 4),
            "worst_class": worst_c,
            "test": True,
        })
        print(f"[metrics] {name}: acc={m['accuracy']:.4f} "
              f"f1m={m['f1_macro']:.4f} worst={worst:.4f} ({worst_c})")
        del model
    return rows


def sec_rotation(model_names, data_root, device, angles=(0, 15, 30, 45, 90,
                                                         135, 180, 225, 270,
                                                         315)):
    X, y = load_split_tensors(data_root, "test", device)
    rows = []
    for name in model_names:
        model, _, _ = load_model(name, device)
        for deg in angles:
            for mode in ("bilinear",):
                Xr = rotate_tensor(X, deg, mode)
                pred = logits_of(model, Xr).argmax(1).cpu().numpy()
                acc = float((pred == y).mean())
                f1 = full_metrics(y, pred)["f1_macro"]
                rows.append({"model": name, "angle_deg": deg,
                             "interp": mode, "accuracy": round(acc, 4),
                             "f1_macro": round(f1, 4)})
                print(f"[rot] {name} {deg:3d}° {mode}: acc={acc:.4f}")
        # interpolation impact at 45° (non-multiple of 90)
        for mode in ("nearest", "bilinear", "bicubic"):
            Xr = rotate_tensor(X, 45, mode)
            pred = logits_of(model, Xr).argmax(1).cpu().numpy()
            rows.append({"model": name, "angle_deg": 45,
                         "interp": mode,
                         "accuracy": round(float((pred == y).mean()), 4),
                         "f1_macro": None})
        del model
    return rows


def sec_noise(model_names, data_root, device, sigmas=(0.0, 0.05, 0.1, 0.2)):
    X, y = load_split_tensors(data_root, "test", device)
    g = torch.Generator(device=X.device).manual_seed(123)
    rows = []
    for name in model_names:
        model, _, _ = load_model(name, device)
        for s in sigmas:
            Xn = X if s == 0 else (X + s * torch.randn(X.shape,
                                     generator=g, device=X.device)).clamp(0, 1)
            pred = logits_of(model, Xn).argmax(1).cpu().numpy()
            acc = float((pred == y).mean())
            rows.append({"model": name, "noise_sigma": s,
                         "accuracy": round(acc, 4)})
            print(f"[noise] {name} sigma={s}: acc={acc:.4f}")
        del model
    return rows


def sec_energy_pruning(model_names, data_root, device,
                       taus=(0.7, 0.8, 0.9, 0.95, 0.99, 1.01)):
    """Training-free adaptive token budget on trained hybrids."""
    from research_models import EnergyPruneHybrid
    X, y = load_split_tensors(data_root, "test", device)
    rows = []
    for name in model_names:
        model, ckpt, _ = load_model(name, device)
        if ckpt.get("model_type") != "hybrid":
            print(f"[energy] SKIP {name}: not a hybrid checkpoint")
            continue
        model.eval()
        for tau in taus:
            ep = EnergyPruneHybrid(model, tau=tau).eval()
            # per-image adaptive budget: batch-1 loop (true adaptive path)
            preds, kept = [], []
            with torch.no_grad():
                for i in range(X.shape[0]):
                    out = ep(X[i:i + 1])
                    preds.append(out.argmax(1).item())
                    kept.append(ep.last_retained_tokens - 1)
            pred = np.array(preds)
            kept = np.array(kept)
            acc = float((pred == y).mean())
            f1 = full_metrics(y, pred)["f1_macro"]
            per_class_tokens = {c: float(kept[y == j].mean())
                                 for j, c in enumerate(EXPECTED_CLASSES)}
            rows.append({"model": name, "tau": tau, "accuracy": round(acc, 4),
                         "f1_macro": round(f1, 4),
                         "mean_tokens_kept": round(float(kept.mean()), 1),
                         "min_tokens": int(kept.min()),
                         "max_tokens": int(kept.max()),
                         **{f"tokens_{c}": round(v, 1)
                            for c, v in per_class_tokens.items()}})
            print(f"[energy] {name} tau={tau}: acc={acc:.4f} "
                  f"tokens={kept.mean():.1f} (min {kept.min()}, max {kept.max()})")
        del model, ep
    return rows


def sec_uncertainty(model_names, data_root, device, n_mc=20):
    from torch.utils.data import TensorDataset
    out = {}
    X_test, y_test = load_split_tensors(data_root, "test", device)
    X_val, y_val = load_split_tensors(data_root, "valid", device)
    X_ood = synthetic_ood(device=device)
    for name in model_names:
        model, ckpt, _ = load_model(name, device)
        model.eval()
        # --- temperature scaling: grid search T on VALID (never test) ---
        v_logits = logits_of(model, X_val)
        best_T, best_nll = 1.0, float("inf")
        for T in np.linspace(0.2, 4.0, 39):
            nll = F.cross_entropy(v_logits / T,
                                  torch.from_numpy(y_val).to(device)).item()
            if nll < best_nll:
                best_nll, best_T = nll, float(T)
        t_logits = logits_of(model, X_test) / best_T
        probs = t_logits.softmax(1)
        pred = t_logits.argmax(1).cpu().numpy()
        acc = float((pred == y_test).mean())
        ece_raw = ece(logits_of(model, X_test).softmax(1).cpu().numpy(),
                       y_test)
        ece_scaled = ece(probs.cpu().numpy(), y_test)
        # --- OOD AUROC (max-prob and negative-entropy scores) ---
        with torch.no_grad():
            ood_logits = []
            for i in range(0, X_ood.shape[0], 64):
                ood_logits.append(model(X_ood[i:i + 64]))
            ood_logits = torch.cat(ood_logits) / best_T
            ood_probs = ood_logits.softmax(1)
        id_msp = probs.max(1).values.cpu().numpy()
        ood_msp = ood_probs.max(1).values.cpu().numpy()
        auroc = _auroc(np.concatenate([id_msp, ood_msp]),
                       np.concatenate([np.ones(len(id_msp)),
                                       np.zeros(len(ood_msp))]))
        id_ent = -(probs * probs.clamp_min(1e-12).log()).sum(1).cpu().numpy()
        ood_ent = -(ood_probs * ood_probs.clamp_min(1e-12).log()
                    ).sum(1).cpu().numpy()
        auroc_ent = _auroc(np.concatenate([id_ent, ood_ent]),
                           np.concatenate([np.ones(len(id_ent)),
                                           np.zeros(len(ood_ent))]))
        # --- MC dropout (only if model has dropout layers) ---
        has_dropout = any(isinstance(m, nn.Dropout)
                           for m in model.modules())
        mc_mean, mc_conf = None, None
        if has_dropout:
            model.train()
            y_t = torch.from_numpy(y_test).to(device)
            accs = torch.zeros(X_test.shape[0], device=device)
            ent_sum = torch.zeros(X_test.shape[0], device=device)
            with torch.no_grad():
                for _ in range(n_mc):
                    p = torch.cat([model(X_test[i:i + 64])
                                   for i in range(0, X_test.shape[0], 64)])
                    pr = p.softmax(1)
                    accs += (p.argmax(1) == y_t).float()
                    ent_sum -= (pr * pr.clamp_min(1e-12).log()).sum(1)
            model.eval()
            mc_mean = (accs / n_mc).mean().item()
            mc_conf = (-ent_sum / n_mc).mean().item()
        out[name] = {
            "temperature": round(float(best_T), 3),
            "accuracy": round(acc, 4),
            "ece_before_scaling": round(float(ece_raw), 4),
            "ece_after_scaling": round(float(ece_scaled), 4),
            "ood_auroc_maxprob": round(float(auroc), 4),
            "ood_auroc_negentropy": round(float(auroc_ent), 4),
            "mc_dropout_mean_acc": None if mc_mean is None
                                  else round(mc_mean, 4),
            "mc_dropout_mean_conf": None if mc_conf is None
                                    else round(mc_conf, 4),
            "n_ood": int(X_ood.shape[0]),
        }
        print(f"[uncert] {name}: T={best_T:.2f} acc={acc:.4f} "
              f"ECE {ece_raw:.4f}->{ece_scaled:.4f} "
              f"OOD-AUROC(msp)={auroc:.4f} (ent)={auroc_ent:.4f} "
              f"MCacc={mc_mean}")
        del model
    return out


def _auroc(scores, labels):
    order = np.argsort(scores)          # ASCENDING (Mann-Whitney convention)
    labels = labels[order]
    ranks = np.arange(1, len(labels) + 1)
    n_pos, n_neg = labels.sum(), (1 - labels).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2)
                  / (n_pos * n_neg))


def sec_peak_memory(model_names, data_root, device):
    rows = []
    X, _ = load_split_tensors(data_root, "test", device)
    for name in model_names:
        model, _, _ = load_model(name, device)
        model.eval()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
        base_mem = torch.cuda.memory_allocated()
        with torch.no_grad():
            for i in range(0, X.shape[0], 16):
                model(X[i:i + 16])
        peak = torch.cuda.max_memory_allocated() - base_mem
        rows.append({"model": name,
                     "peak_gpu_memory_MB_inference": round(peak / 1e6, 1)})
        print(f"[mem] {name}: {peak/1e6:.1f} MB")
        del model
    return rows


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    p.add_argument("--models", nargs="+",
                   default=["stn", "ms_se", "ms_nose", "ms_rot_se",
                            "hybrid_focal", "dtp_rot", "ms_rot_se_focal"])
    p.add_argument("--sections", nargs="+",
                   default=["metrics", "rotation", "noise", "energy",
                            "uncertainty", "memory"],
                   choices=["metrics", "rotation", "noise", "energy",
                            "uncertainty", "memory"])
    args = p.parse_args()
    device = get_device()
    set_seed(42)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    results = {}
    if "metrics" in args.sections:
        results["metrics"] = sec_test_metrics(args.models, args.data_root,
                                              device)
    if "rotation" in args.sections:
        results["rotation"] = sec_rotation(args.models, args.data_root,
                                            device)
    if "noise" in args.sections:
        results["noise"] = sec_noise(args.models, args.data_root, device)
    if "energy" in args.sections:
        results["energy"] = sec_energy_pruning(args.models, args.data_root,
                                                device)
    if "uncertainty" in args.sections:
        results["uncertainty"] = sec_uncertainty(args.models,
                                                  args.data_root, device)
    if "memory" in args.sections:
        results["memory"] = sec_peak_memory(args.models, args.data_root,
                                             device)

    # ---- CSV outputs ----
    def write_csv(rows, fname):
        if not rows:
            return
        path = os.path.join(RESULTS_DIR, fname)
        keys = list(rows[0].keys())
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print("saved", path)

    write_csv(results.get("metrics", []), "research_metrics.csv")
    write_csv(results.get("rotation", []), "rotation_sweep.csv")
    write_csv(results.get("noise", []), "noise_robustness.csv")
    write_csv(results.get("energy", []), "energy_pruning.csv")
    write_csv(results.get("memory", []), "peak_memory.csv")
    if "uncertainty" in results:
        save_json(results["uncertainty"],
                 os.path.join(RESULTS_DIR, "uncertainty_results.json"))

    # ---- plots ----
    if results.get("rotation"):
        fig, ax = plt.subplots(figsize=(10, 5))
        for name in args.models:
            rs = [r for r in results["rotation"]
                  if r["model"] == name and r["interp"] == "bilinear"]
            if not rs:
                continue
            rs.sort(key=lambda r: r["angle_deg"])
            ax.plot([r["angle_deg"] for r in rs],
                    [r["accuracy"] for r in rs], "o-", label=name)
        ax.set_xlabel("Rotation angle (deg)")
        ax.set_ylabel("Test accuracy")
        ax.set_title("Rotation robustness sweep (bilinear, zero padding)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        os.makedirs(os.path.join(PLOTS_DIR, "research"), exist_ok=True)
        fig.savefig(os.path.join(PLOTS_DIR, "research",
                                 "rotation_sweep.png"), dpi=150)
        plt.close(fig)
    if results.get("energy"):
        fig, ax = plt.subplots(figsize=(9, 5))
        for name in {r["model"] for r in results["energy"]}:
            es = [r for r in results["energy"] if r["model"] == name]
            es.sort(key=lambda r: r["tau"])
            ax.plot([r["tau"] for r in es],
                    [r["mean_tokens_kept"] for r in es], "o-",
                    label=f"{name} tokens")
            ax2 = ax.twinx()
            ax2.plot([r["tau"] for r in es],
                     [r["accuracy"] for r in es], "s--", alpha=0.5)
        ax.set_xlabel("Energy threshold tau")
        ax.set_ylabel("Mean tokens kept (spatial)")
        ax.set_title("Energy-adaptive token pruning (training-free)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(PLOTS_DIR, "research",
                                 "energy_pruning.png"), dpi=150)
        plt.close(fig)
    print("\nResearch evaluation done.")


if __name__ == "__main__":
    main()
