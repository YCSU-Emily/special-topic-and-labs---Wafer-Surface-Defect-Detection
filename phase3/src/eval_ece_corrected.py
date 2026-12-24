#!/usr/bin/env python
"""
eval_ece_corrected.py — Phase 3-B2: corrected ECE for LOCO v3 folds.

BUG FIXED: the v3 first run computed ECE with 9-class test labels against
8-class predictions (labels not remapped to the known-class space), which
inflated ECE (reported 0.4376/0.4918 — INVALID). AUROC/AUPR/FPR95/TPR/
known_acc never used those labels and are unaffected (this script
re-verifies energy AUROC against the saved npz as a sanity check).

Method: load each saved fold model (phase3/models/loco_v3_{held}_best.pth,
with its fitted T_star), re-extract test logits, recompute ECE on KNOWN
test samples with correctly remapped 8-class labels, at T=1 and T=T*.

Outputs: phase3/results/openset_v3_ece_corrected.json / .csv
"""
import csv
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets
from torch.utils.data import DataLoader

import p3_paths
import common
import research_eval as RE
from openset_loco_v3 import CLASSES, ece  # ece() itself is correct

DEVICE = common.get_device()
DATA = common.DEFAULT_DATA_ROOT


def main():
    common.set_seed(42)
    # test tensors (9-class labels, plain eval transforms)
    tf = common.get_transforms(False)
    ds = datasets.ImageFolder(os.path.join(DATA, "test"), transform=tf)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4)
    xs, ys = [], []
    with torch.no_grad():
        for x, yb in loader:
            xs.append(x.to(DEVICE))
            ys.append(yb.numpy())
    X = torch.cat(xs)
    y9 = np.concatenate(ys)

    rows = []
    for held in CLASSES:
        keep = [c for c in CLASSES if c != held]
        held_idx = CLASSES.index(held)
        p = os.path.join(p3_paths.P3_MODELS, f"loco_v3_{held}_best.pth")
        ckpt = torch.load(p, map_location=DEVICE, weights_only=False)
        from research_models import HybridMS
        model = HybridMS(num_classes=len(keep),
                         use_se=ckpt["model_kwargs"].get("use_se", True))
        model.load_state_dict(ckpt["state_dict"])
        model.to(DEVICE)
        model.eval()
        T_star = ckpt["T_star"]

        outs = []
        with torch.no_grad():
            for i in range(0, X.shape[0], 64):
                outs.append(model(X[i:i + 64]))
        logits = torch.cat(outs)
        probs_t1 = F.softmax(logits, 1)
        probs_ts = F.softmax(logits / T_star, 1)

        known_mask = y9 != held_idx
        true8 = np.array([keep.index(CLASSES[i]) for i in y9[known_mask]])
        ece_t1 = ece(probs_t1[known_mask].cpu(),
                     torch.from_numpy(true8))
        ece_ts = ece(probs_ts[known_mask].cpu(),
                     torch.from_numpy(true8))
        # sanity: mean confidence & accuracy on known (should be ~0.99/0.986)
        conf_mean = float(probs_t1[known_mask].max(1).values.mean())
        acc_known = float((probs_t1[known_mask].argmax(1).cpu().numpy()
                          == true8).mean())
        # sanity: energy AUROC vs saved npz
        en = (-torch.logsumexp(logits, dim=1)).cpu().numpy()
        unknown = known_mask.astype(int)  # 0=unknown... careful:
        unknown = (y9 == held_idx).astype(int)
        au_en = float(RE._auroc(en, unknown))
        npz_path = os.path.join(p3_paths.P3_RESULTS,
                               f"openset_v3_scores_{held}.npz")
        npz_ok = None
        if os.path.exists(npz_path):
            npz = np.load(npz_path)
            npz_ok = bool(np.allclose(en, npz["energy"], atol=1e-4))

        rows.append({"held_out": held, "T_star": round(T_star, 4),
                    "ece_known_t1": round(ece_t1, 4),
                    "ece_known_tstar": round(ece_ts, 4),
                    "mean_conf_known": round(conf_mean, 4),
                    "acc_known": round(acc_known, 4),
                    "energy_auroc_recomputed": round(au_en, 4),
                    "npz_en_reproduced": npz_ok})
        print(f"[ece] {held:10s} T*={T_star:.3f} ECE@T1={ece_t1:.4f} "
              f"ECE@T*={ece_ts:.4f} conf={conf_mean:.4f} "
              f"acc={acc_known:.4f} en_AUROC={au_en:.4f} "
              f"npz_match={npz_ok}", flush=True)
        del model
        torch.cuda.empty_cache()

    summary = {
        "note": "ECE corrected (8-class label remap). First-run ECE "
                "values in openset_loco_v3.json are INVALID (bug); "
                "all other v3 metrics unaffected.",
        "mean_ece_known_t1": round(
            float(np.mean([r["ece_known_t1"] for r in rows])), 4),
        "mean_ece_known_tstar": round(
            float(np.mean([r["ece_known_tstar"] for r in rows])), 4),
        "mean_conf_known": round(
            float(np.mean([r["mean_conf_known"] for r in rows])), 4),
        "n_npz_reproduced": sum(1 for r in rows if r["npz_en_reproduced"]),
    }
    out_json = os.path.join(p3_paths.P3_RESULTS,
                           "openset_v3_ece_corrected.json")
    with open(out_json, "w") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2)
    out_csv = os.path.join(p3_paths.P3_RESULTS,
                          "openset_v3_ece_corrected.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\n=== SUMMARY ===", json.dumps(summary, indent=2), flush=True)
    print(f"saved {out_json} and {out_csv}", flush=True)


if __name__ == "__main__":
    main()