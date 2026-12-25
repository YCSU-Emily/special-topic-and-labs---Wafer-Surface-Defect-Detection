#!/usr/bin/env python
"""p3_ood_eval_pruned.py — OOD detection for E3-selected structured
pruning (conv_10pct) applied to the 9 LOCO fold models.

Why a separate script: the main OOD matrix (p3_ood_eval.py) covers the
precision/quantization variants on CPU/GPU; pruned fold models need
per-fold pruning + fine-tuning first (E3 proved pruning REQUIRES FT:
pre-FT conv_30pct collapsed to 0.2735 on the classification model).
This script produces the DEPLOYABLE form (post-FT) and writes to
DISJOINT files so it can run concurrently with the main OOD pass:
  - checkpoints/pruning/folds/ms_pruned_conv_10pct_ft_fold_{fold}.pth
  - results/ood/folds/pruned_ft__{fold}.json
  - results/ood/p3_ood_feats_{fold}_pruned_ft.npz / _scores_...npz
  - results/ood/p3_ood_results_pruned.json   (merged into
    p3_ood_results.json by a later explicit step — no write races)

FT protocol: EXACT E3 replica — train split only (8-class subset of the
fold, labels remapped), augment_rotation=True, 10 epochs, Adam lr=1e-4,
bs=16, focal gamma=2, seed=42, best-by-valid selection, valid used for
selection only. Test: single post-freeze pass (frozen protocol).
"""
import copy
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_lib as L                                    # noqa: E402
import p3_e3_pruning as E3                            # noqa: E402
import p3_ood_eval as OE                              # noqa: E402  (helpers)
from research_models import FocalLoss                 # noqa: E402

SCRIPT = "phase4/p3/scripts/p3_ood_eval_pruned.py"
VARIANT = "pruned_ft"
RATIO = 0.10            # conv_10pct — E3 pre-registered selection
OOD_DIR = L.DIRS["res_ood"]
FOLDS_DIR = os.path.join(OOD_DIR, "folds")
CKPT_DIR = os.path.join(L.DIRS["ckpt_pruning"], "folds")
L.ensure_dirs()
os.makedirs(FOLDS_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)
L.disable_mha_fastpath()


class FoldSubset(Dataset):
    """ImageFolder subset excluding the held-out class, labels remapped
    to 0..7 in keep-order (identical semantics to the fold training)."""

    def __init__(self, ds, held_idx):
        self.ds = ds
        self.items = [(p, t if t < held_idx else t - 1)
                      for p, t in ds.samples if t != held_idx]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        from PIL import Image
        p, t = self.items[i]
        img = Image.open(p).convert("RGB")
        return self.ds.transform(img), t


def build_pruned_fold(fold):
    """Per-fold conv_10pct pruning with THIS fold's own importance masks
    (E3 primitives, frozen recipe: b1/b2/b3 output channels + lat/b4
    input channels follow; d_model stays 128)."""
    orig, _ = L.build_original(L.LOCO_CKPT[fold], L.GPU)
    sd = orig.state_dict()
    c1 = int(round(32 * (1 - RATIO)))
    c2 = int(round(64 * (1 - RATIO)))
    c3 = int(round(96 * (1 - RATIO)))
    cfg = {"m1": E3.topk_idx(E3.conv_importance(sd["b1.0.weight"]), c1),
           "m2": E3.topk_idx(E3.conv_importance(sd["b2.0.weight"]), c2),
           "m3": E3.topk_idx(E3.conv_importance(sd["b3.0.weight"]), c3)}
    pm = E3.PrunedHybridMS(num_classes=8, d_model=128, nhead=4,
                           num_encoder_layers=3, dim_feedforward=256,
                           grid=14, dropout=0.1, use_se=True,
                           c1=c1, c2=c2, c3=c3)
    E3.transfer_weights(orig, pm, cfg)
    pm.eval()
    return orig, pm, {"c1": c1, "c2": c2, "c3": c3,
                      "importance_keep": {k: v.tolist()
                                          for k, v in cfg.items()}}


def valid_accuracy(model, held_idx, bs=64):
    from torchvision import datasets
    vds = FoldSubset(datasets.ImageFolder(
        os.path.join(L.DATA, "valid"),
        transform=L.common.get_transforms(False)), held_idx)
    ld = DataLoader(vds, batch_size=bs, shuffle=False, num_workers=4)
    model = model.to(L.GPU).eval()
    correct = 0
    with torch.no_grad():
        for x, y in ld:
            p = model(x.to(L.GPU)).argmax(1).cpu()
            correct += int((p == y).sum())
    return correct / len(vds)


def fold_finetune(model, held_idx, epochs=10, lr=1e-4, bs=16, seed=42):
    """EXACT E3 FT protocol on the fold's 8-class subset."""
    from torchvision import datasets
    L.set_seed(seed)
    train_ds = datasets.ImageFolder(os.path.join(L.DATA, "train"),
                                   transform=L.common.get_transforms(
                                       augment_rotation=True))
    valid_ds = datasets.ImageFolder(os.path.join(L.DATA, "valid"),
                                   transform=L.common.get_transforms(False))
    L.log_access(SCRIPT, "train", "pruned-fold finetune loader "
                    "(8-class subset, train-only)", n_files=len(train_ds.samples))
    L.log_access(SCRIPT, "valid", "pruned-fold finetune best-selection",
                 n_files=len(valid_ds.samples))
    tds, vds = FoldSubset(train_ds, held_idx), FoldSubset(valid_ds, held_idx)
    train_ld = DataLoader(tds, batch_size=bs, shuffle=True, num_workers=4,
                          generator=torch.Generator().manual_seed(seed))
    valid_ld = DataLoader(vds, batch_size=64, shuffle=False, num_workers=4)
    model = model.to(L.GPU)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = FocalLoss(gamma=2.0)
    best_acc, best_sd = -1.0, None
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        run, n = 0.0, 0
        for x, y in train_ld:
            x, y = x.to(L.GPU), y.to(L.GPU)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            run += float(loss) * x.shape[0]
            n += x.shape[0]
        model.eval()
        correct = 0
        with torch.no_grad():
            for x, y in valid_ld:
                p = model(x.to(L.GPU)).argmax(1).cpu()
                correct += int((p == y).sum())
        acc = correct / len(vds)
        if acc > best_acc:
            best_acc, best_sd = acc, copy.deepcopy(model.state_dict())
        L.log(f"    ep{ep + 1}/{epochs} loss={run / n:.4f} "
              f"valid={acc:.4f} best={best_acc:.4f} "
              f"({time.time() - t0:.0f}s)")
    model.load_state_dict(best_sd)
    return model, best_acc


def run_fold(fold):
    t0 = time.time()
    fpath = os.path.join(FOLDS_DIR, f"{VARIANT}__{fold}.json")
    if os.path.exists(fpath):
        L.log(f"{VARIANT}/{fold}: cached (resume)")
        return json.load(open(fpath))
    held_idx = L.CLASSES.index(fold)
    keep = [c for c in L.CLASSES if c != fold]
    orig, pm, dims = build_pruned_fold(fold)
    # pre-FT diagnostic (E3: pruning without FT can collapse; recorded)
    pre_acc = valid_accuracy(pm, held_idx)
    pm, post_acc = fold_finetune(pm, held_idx)
    # persist the new model checkpoint (rule: keep every new ckpt)
    ck_path = os.path.join(
        CKPT_DIR, f"ms_pruned_conv_10pct_ft_fold_{fold}.pth")
    torch.save({"state_dict": pm.state_dict(),
                "meta": {"fold": fold, "held_idx": held_idx, "keep": keep,
                         "recipe": f"conv pruning {RATIO:.0%} + FT (E3 protocol)",
                         "dims": {k: dims[k] for k in ("c1", "c2", "c3")},
                         "importance_keep": dims["importance_keep"],
                         "pre_ft_valid_acc": pre_acc,
                         "post_ft_best_valid_acc": post_acc,
                         "ft_protocol": "10 ep, Adam lr=1e-4, bs=16, "
                                        "focal gamma=2, seed=42, "
                                        "augment_rotation=True, "
                                        "best-by-valid, train-only"}},
               ck_path)
    # ---- features + OOD metrics (GPU fp32, P3RepHook) ----
    feats, ys9 = {}, {}
    logits_test = None
    for split in ("train", "valid", "test"):
        lg, ft, ys = L.extract_feats(pm, split, L.GPU, bs=64,
                                     hook_cls=L.P3RepHook, script=SCRIPT)
        feats[split], ys9[split] = ft, ys
        if split == "test":
            logits_test = lg
    fold_dict, dump = L.ood_fold_metrics(feats, ys9, logits_test,
                                         held_idx, keep)
    np.savez(os.path.join(OOD_DIR, f"p3_ood_feats_{fold}_{VARIANT}.npz"),
             **{f"{s}_{r}": feats[s][r].numpy()
                for s in feats for r in feats[s]},
             **{f"{s}_y9": ys9[s] for s in ys9},
             held_idx=held_idx, keep_classes=np.array(keep),
             variant=VARIANT, fold=fold)
    np.savez(os.path.join(OOD_DIR, f"p3_ood_scores_{fold}_{VARIANT}.npz"),
             variant=VARIANT, fold=fold, **dump)
    zf = np.load(os.path.join(OE.P2_DIR, f"p2_feats_{fold}.npz"))
    zs = np.load(os.path.join(OE.P2_DIR, f"p2_phase1_scores_{fold}.npz"))
    drift = L.drift_diagnostics(torch.from_numpy(zf["test_cls"]),
                                feats["test"]["cls"],
                                zs["cls_maha_test"], dump["cls_maha_test"])
    acct = L.variant_accounting(pm)
    rec = {"variant": VARIANT, "fold": fold,
           "note": "E3-selected conv_10pct pruning applied per-fold with "
                   "each fold's own importance masks + E3-protocol FT "
                   "(deployable post-FT form); pre-FT acc recorded as "
                   "diagnostic",
           "dims": {k: dims[k] for k in ("c1", "c2", "c3")},
           "pre_ft_valid_acc": round(pre_acc, 4),
           "post_ft_best_valid_acc": round(post_acc, 4),
           "checkpoint": ck_path,
           "accounting": {"quantized_modules":
                          len(acct["quantized_modules"]),
                          "total_parameters": acct["total_parameters"]},
           "reps_captured": sorted(feats["test"].keys()),
           "gap_source": "se hook",
           "fold_metrics": fold_dict,
           "per_class_cls_maha": OE.per_class_breakdown(dump, fold_dict,
                                                         held_idx),
           "drift_vs_fp32": drift,
           "seconds": round(time.time() - t0, 1)}
    L.json_dump(rec, fpath)
    L.log(f"{VARIANT}/{fold}: pre_ft={pre_acc:.4f} post_ft={post_acc:.4f} "
          f"auroc_cls_maha={fold_dict.get('auroc_cls_maha')} "
          f"tpr5={fold_dict.get('tpr_at_fpr5_cls_maha')} "
          f"({rec['seconds']}s)")
    return rec


def main():
    L.require_frozen(SCRIPT)
    recs = [run_fold(fold) for fold in L.FOLDS]
    agg = OE.aggregate(VARIANT, recs)
    fm = L.require_frozen(SCRIPT)
    thr = fm["preregistered_thresholds"]
    au = agg.get("auroc_cls_maha")
    tp = agg.get("tpr_at_fpr5_cls_maha")
    verdict = ("PASS" if au is not None and tp is not None
               and au >= thr["ood_maha_cls_auroc_mean_min"]
               and tp >= thr["ood_maha_cls_tpr_at_fpr5_mean_min"]
               else "FAIL")
    drift = {}
    for k in ("cos_mean", "cos_min", "spearman_scores"):
        vals = [r["drift_vs_fp32"][k] for r in recs if r.get("drift_vs_fp32")]
        if vals:
            drift[k] = round(float(np.mean(vals)), 6)
    out = {"variant": VARIANT, "folds": recs, "aggregate": agg,
           "verdict": verdict, "drift_mean": drift,
           "pre_ft_diagnostic": [r["pre_ft_valid_acc"] for r in recs],
           "post_ft_valid": [r["post_ft_best_valid_acc"] for r in recs]}
    L.json_dump(out, os.path.join(OOD_DIR, "p3_ood_results_pruned.json"))
    L.log(f"== {VARIANT}: verdict={verdict} auroc_cls_maha={au} "
          f"tpr5={tp} | pre_ft={[r['pre_ft_valid_acc'] for r in recs]}")


if __name__ == "__main__":
    main()