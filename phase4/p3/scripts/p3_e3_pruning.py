#!/usr/bin/env python
"""p3_e3_pruning.py — E3: structured pruning (feasibility-gated).

Architecture study (frozen BEFORE execution):
  - conv channel pruning: b1/b2/b3 output channels scaled by ratio;
    lat2/lat3 input channels follow; d_model stays 128 so positional
    embedding, residual connections, LayerNorm and the head remain
    dimension-compatible (user requirement §E3.5).
  - FFN hidden pruning: dim_feedforward 256 -> round(256*(1-r)).
  - attention head pruning: 4 heads -> 2 ONLY. 10/20/30% head ratios
    are ARCHITECTURALLY INFEASIBLE: d_model=128 requires head_dim to
    be an integer divisor (128/3, 128/4*0.7... non-integer); from 4
    heads only 2 (=-50% heads) or 1 (=-75%) are valid. Recorded, not
    forced.
  - unstructured zero-masking is NOT used (would not shrink tensors).

Importance: per-output-channel L1 (conv), per-hidden-unit L1 (FFN),
per-head L1 over in_proj q/k/v blocks + out_proj columns (head).

Fine-tuning protocol (FROZEN): train split only, rotation augmentation
(common.get_transforms(True) — the repo's training transform), FocalLoss
(gamma=2), Adam lr=1e-4, bs=16, 10 epochs, best-by-VALID selection,
seed=42. Test never touched.
"""
import copy
import json
import os
import subprocess
import sys
import time
import warnings

import numpy as np
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_lib as L                                     # noqa: E402
import research_models                                  # noqa: E402

FocalLoss = research_models.FocalLoss

LOG = os.path.join(L.DIRS["logs"], "p3_e3_pruning.log")
_logf = open(LOG, "w")


def log(msg):
    L.log(msg)
    _logf.write(str(msg) + "\n")
    _logf.flush()


# --------------------------------------------------------------- arch -----
class PrunedHybridMS(nn.Module):
    """HybridMS with parameterized conv channels / FFN width / head count.
    Forward is IDENTICAL to HybridMS (research_models.py, read-only)."""

    def __init__(self, num_classes=9, d_model=128, nhead=4,
                 num_encoder_layers=3, dim_feedforward=256, grid=14,
                 dropout=0.1, use_se=True, c1=32, c2=64, c3=96):
        super().__init__()
        from research_models import SEChannelAttention
        self.grid = grid
        self.n_tokens = grid * grid
        self.use_se = use_se
        self.d_model = d_model
        self.c1, self.c2, self.c3 = c1, c2, c3
        self.b1 = nn.Sequential(nn.Conv2d(3, c1, 3, padding=1), nn.ReLU(),
                               nn.MaxPool2d(2))
        self.b2 = nn.Sequential(nn.Conv2d(c1, c2, 3, padding=1), nn.ReLU(),
                               nn.MaxPool2d(2))
        self.b3 = nn.Sequential(nn.Conv2d(c2, c3, 3, padding=1), nn.ReLU(),
                               nn.MaxPool2d(2))
        self.b4 = nn.Sequential(nn.Conv2d(c3, d_model, 3, padding=1),
                               nn.ReLU())
        self.lat2 = nn.Conv2d(c2, d_model, 1)
        self.lat3 = nn.Conv2d(c3, d_model, 1)
        self.pool = nn.AdaptiveAvgPool2d((grid, grid))
        self.se = SEChannelAttention(d_model) if use_se else nn.Identity()
        self.proj = nn.Linear(d_model, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_tokens + 1,
                                                  d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, norm_first=True,
            activation="gelu")
        self.encoder = nn.TransformerEncoder(encoder_layer,
                                             num_layers=num_encoder_layers,
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x):
        f1 = self.b1(x)
        f2 = self.b2(f1)
        f3 = self.b3(f2)
        f4 = self.b4(f3)
        fused = self.pool(f4) + self.pool(self.lat3(f3)) \
            + self.pool(self.lat2(f2))
        fused = self.se(fused)
        B = fused.shape[0]
        tokens = fused.flatten(2).transpose(1, 2)
        tokens = self.proj(tokens) + self.pos_embed[:, 1:, :]
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls + self.pos_embed[:, :1, :], tokens], dim=1)
        for layer in self.encoder.layers:
            x = layer(x)
        cls_out = self.norm(x[:, 0, :])
        return self.head(cls_out)


# --------------------------------------------------------- importance -----
def conv_importance(w):
    return w.abs().sum(dim=(1, 2, 3))          # per output channel


def topk_idx(imp, k):
    return torch.topk(imp, k).indices.sort().values


def ffn_importance(w1):
    return w1.abs().sum(dim=1)                 # (ff,) per hidden unit


def head_importance(layers, d, nhead):
    hd = d // nhead
    imp = torch.zeros(nhead)
    for layer in layers:
        attn = layer.self_attn
        W = attn.in_proj_weight                 # (3d, d)
        Wo = attn.out_proj.weight                # (d, d)
        for h in range(nhead):
            s = 0.0
            for sec in range(3):                # q, k, v blocks
                r0 = sec * d + h * hd
                s += float(W[r0:r0 + hd, :].abs().sum())
            s += float(Wo[:, h * hd:(h + 1) * hd].abs().sum())
            imp[h] += s
    return imp


# ---------------------------------------------------------- transfer ------
def transfer_weights(orig, pruned, cfg):
    """Copy weights from original HybridMS into PrunedHybridMS applying
    the structured masks. cfg: dict with keys conv/ffn/head masks."""
    sd = orig.state_dict()
    psd = {}
    c1m, c2m, c3m = cfg.get("m1"), cfg.get("m2"), cfg.get("m3")
    ffm = cfg.get("mff")
    hm = cfg.get("mh")
    d = 128
    nhead_o = 4
    for name, p in pruned.named_parameters():
        if name not in sd:
            raise KeyError(f"missing source param {name}")
        w = sd[name]
        if name.startswith("b1.0."):
            w = w[c1m] if c1m is not None else w
        elif name.startswith("b2.0."):
            if c2m is not None:
                w = w[c2m]
                if w.dim() > 1 and c1m is not None:
                    w = w[:, c1m]
        elif name.startswith("b3.0."):
            if c3m is not None:
                w = w[c3m]
                if w.dim() > 1 and c2m is not None:
                    w = w[:, c2m]
        elif name.startswith("b4.0."):
            if c3m is not None and w.dim() > 1:
                w = w[:, c3m]
        elif name.startswith("lat2."):
            if c2m is not None and w.dim() > 1:
                w = w[:, c2m]
        elif name.startswith("lat3."):
            if c3m is not None and w.dim() > 1:
                w = w[:, c3m]
        elif ".linear1." in name and ffm is not None:
            if name.endswith("weight"):
                w = w[ffm]
            else:
                w = w[ffm]
        elif ".linear2." in name and ffm is not None:
            w = w[:, ffm] if w.dim() > 1 else w
        elif ".in_proj_weight" in name and hm is not None:
            hd = d // nhead_o
            # q/k/v sections, each with kept heads in ascending order
            parts = []
            for sec in range(3):
                slices = [torch.arange(sec * d + h * hd,
                                       sec * d + (h + 1) * hd)
                          for h in hm.tolist()]
                parts.append(torch.cat(slices))
            w = torch.cat([w[p] for p in parts], dim=0)
        elif ".in_proj_bias" in name and hm is not None:
            hd = d // nhead_o
            parts = []
            for sec in range(3):
                slices = [torch.arange(sec * d + h * hd,
                                       sec * d + (h + 1) * hd)
                          for h in hm.tolist()]
                parts.append(torch.cat(slices))
            w = torch.cat([w[p] for p in parts], dim=0)
        elif ".out_proj.weight" in name and hm is not None:
            hd = d // nhead_o
            cols = torch.cat([torch.arange(h * hd, (h + 1) * hd)
                             for h in hm.tolist()])
            w = w[:, cols]
        # out_proj.bias, proj, pos_embed, cls_token, norm, head, se: full
        psd[name] = w
    missing, unexpected = pruned.load_state_dict(psd, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    return pruned


# ------------------------------------------------------------- configs -----
# NOTE (feasibility finding, recorded before execution): attention-head
# pruning is NOT run as a compression config. With d_model fixed at 128
# (required for positional-embedding / residual / LayerNorm compatibility),
# reducing head count 4->2 is head-MERGING: in_proj/out_proj shapes are
# unchanged (3*128 x 128), so parameters and FLOPs do NOT decrease — the
# intervention has zero compression value. True head-count reduction would
# require changing d_model (= unstructured dimension selection with
# ambiguous importance criteria), which violates the structured-pruning
# rules. Head importance IS computed and recorded (analysis evidence).
CONFIGS = {
    "conv_10pct": dict(kind="conv", ratio=0.10),
    "conv_20pct": dict(kind="conv", ratio=0.20),
    "conv_30pct": dict(kind="conv", ratio=0.30),
    "ffn_10pct": dict(kind="ffn", ratio=0.10),
    "ffn_20pct": dict(kind="ffn", ratio=0.20),
    "ffn_30pct": dict(kind="ffn", ratio=0.30),
}


def build_config(name, spec, orig):
    sd = orig.state_dict()
    d = 128
    cfg = {}
    kw = {}
    if spec["kind"] == "conv":
        r = spec["ratio"]
        c1 = int(round(32 * (1 - r)))
        c2 = int(round(64 * (1 - r)))
        c3 = int(round(96 * (1 - r)))
        kw.update(c1=c1, c2=c2, c3=c3)
        cfg["m1"] = topk_idx(conv_importance(sd["b1.0.weight"]), c1)
        cfg["m2"] = topk_idx(conv_importance(sd["b2.0.weight"]), c2)
        cfg["m3"] = topk_idx(conv_importance(sd["b3.0.weight"]), c3)
        actual = 1 - (c1 + c2 + c3) / (32 + 64 + 96)
    elif spec["kind"] == "ffn":
        r = spec["ratio"]
        ff = int(round(256 * (1 - r)))
        kw.update(dim_feedforward=ff)
        # importance = max/mean over layers of per-hidden-unit L1
        imp = torch.zeros(256)
        for i in range(3):
            imp += ffn_importance(sd[f"encoder.layers.{i}.linear1.weight"])
        cfg["mff"] = topk_idx(imp, ff)
        actual = 1 - ff / 256
    elif spec["kind"] == "head":
        kw.update(nhead=2)
        imp = head_importance(
            [orig.encoder.layers[i] for i in range(3)], d, 4)
        keep = torch.topk(imp, 2).indices.sort().values
        cfg["mh"] = keep
        actual = 0.5
    else:
        raise ValueError(spec["kind"])
    kw2 = dict(kw)
    pm = PrunedHybridMS(num_classes=9, d_model=d,
                        nhead=kw2.pop("nhead", 4),
                        num_encoder_layers=3,
                        dim_feedforward=kw2.pop("dim_feedforward", 256),
                        grid=14, dropout=0.1, use_se=False, **kw2)
    transfer_weights(orig, pm, cfg)
    # init stats copied? conv/ffn/head weights transferred; pos_embed,
    # cls_token, proj, norm, head copied via state_dict path in
    # transfer_weights (they are in sd under same names)
    return pm, {"dims": kw, "actual_ratio": round(float(actual), 4),
                 "importance_keep": {k: v.tolist() for k, v in cfg.items()
                                     if k.startswith("m")}}


# ------------------------------------------------------------- finetune ---
def finetune(model, epochs=10, lr=1e-4, bs=16, seed=42):
    from torchvision import datasets
    from torch.utils.data import DataLoader
    L.set_seed(seed)
    train_ds = datasets.ImageFolder(os.path.join(L.DATA, "train"),
                                   transform=L.common.get_transforms(
                                       augment_rotation=True))
    valid_ds = datasets.ImageFolder(os.path.join(L.DATA, "valid"),
                                   transform=L.common.get_transforms(False))
    L.log_access("p3_e3_pruning", "train", "finetune loader",
                 n_files=len(train_ds.samples))
    L.log_access("p3_e3_pruning", "valid", "finetune best-selection",
                 n_files=len(valid_ds.samples))
    train_ld = DataLoader(train_ds, batch_size=bs, shuffle=True,
                          num_workers=4, generator=torch.Generator()
                          .manual_seed(seed))
    valid_ld = DataLoader(valid_ds, batch_size=64, shuffle=False,
                          num_workers=4)
    device = L.GPU
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = FocalLoss(gamma=2.0)
    best_acc, best_sd = -1.0, None
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        run = 0.0
        n = 0
        for x, y in train_ld:
            x, y = x.to(device), y.to(device)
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
                p = model(x.to(device)).argmax(1).cpu()
                correct += int((p == y).sum())
        acc = correct / len(valid_ds)
        if acc > best_acc:
            best_acc = acc
            best_sd = copy.deepcopy(model.state_dict())
        log(f"    ep{ep + 1}/{epochs} train_loss={run / n:.4f} "
            f"valid_acc={acc:.4f} best={best_acc:.4f} "
            f"({time.time() - t0:.0f}s)")
    model.load_state_dict(best_sd)
    return model, best_acc, best_sd


# ---------------------------------------------------------------- main ----
def main():
    L.ensure_dirs()
    head = subprocess.run(["git", "-C", L.ROOT, "rev-parse", "--short",
                           "HEAD"], capture_output=True, text=True).stdout
    base = L.CKPT_ORIG["cls_model"]
    orig, ck = L.build_original(base, "cpu")
    ref = torch.load(os.path.join(L.DIRS["res_comp"], "e0_valid_logits.pt"),
                     weights_only=False)

    # ---- round-trip feasibility check: pruned arch @ original dims must
    # reproduce FP32 logits EXACTLY (dimensional compatibility proof) ----
    pm0 = PrunedHybridMS(num_classes=9, d_model=128, nhead=4,
                         num_encoder_layers=3, dim_feedforward=256, grid=14,
                         dropout=0.1, use_se=False)
    pm0.load_state_dict(orig.state_dict(), strict=True)
    pm0.eval()                      # CRITICAL: fresh modules default to
                                     # training mode (dropout would fire)
    x = torch.randn(4, 3, 224, 224)
    with torch.no_grad():
        rt = float((orig(x) - pm0(x)).abs().max())
    log(f"ROUND-TRIP: PrunedHybridMS@original-dims vs HybridMS max|d|="
        f"{rt} (must be 0.0)")
    assert rt == 0.0, "architecture round-trip failed — abort E3"

    out = {"experiment": "E3_structured_pruning", "git_head": head.strip(),
           "seed": L.SEED, "roundtrip_max_abs_diff": rt,
           "head_pruning_analysis": {
               "decision": "NOT RUN as compression config",
               "reason": "with d_model=128 fixed (positional-embedding/"
                         "residual/LayerNorm compatibility), head-count "
                         "reduction 4->2 is head-merging: in_proj/out_proj "
                         "shapes unchanged -> zero param/FLOP reduction. "
                         "True head reduction requires d_model change = "
                         "unstructured dimension selection (prohibited "
                         "as 'structured' pruning).",
               "head_importance_per_layer": None},  # filled below
           "finetune_protocol": {"split": "train", "augment": "rotation "
                                 "(common.get_transforms(True))",
                                 "loss": "FocalLoss(gamma=2)",
                                 "optimizer": "Adam lr=1e-4", "bs": 16,
                                 "epochs": 10, "selection": "best-by-valid",
                                 "seed": 42},
           "configs": {}}
    results = out["configs"]

    # head importance analysis (evidence for the NOT-RUN decision)
    hi = head_importance([orig.encoder.layers[i] for i in range(3)], 128, 4)
    out["head_pruning_analysis"]["head_importance_per_layer"] = {
        "head_L1_importance": [round(float(v), 1) for v in hi],
        "rank": [int(r) for r in torch.argsort(torch.argsort(hi,
                                                          descending=True))]}
    log("head importance analysis: " +
        str([round(float(v), 1) for v in hi]))

    for name, spec in CONFIGS.items():
        log(f"=== {name} ===")
        pm, meta = build_config(name, spec, orig)
        n_par = L.n_params(pm)
        # FLOPs
        from torch.utils.flop_counter import FlopCounterMode
        x1 = torch.randn(1, 3, 224, 224)
        with torch.no_grad(), FlopCounterMode(display=False) as fcm:
            pm(x1)
        flops = fcm.get_total_flops()
        # pre-FT valid eval
        ckpt_pre = os.path.join(L.DIRS["ckpt_pruning"],
                                f"ms_pruned_{name}_preft.pth")
        saved_pre = L.save_variant(pm, ckpt_pre, base, f"e3_{name}_preft",
                                  extra_meta=meta)
        pm.eval()                    # classify_logits does not set mode
        logits, preds, ys, c2i = L.classify_logits(pm, "valid", "cpu",
                                                   script="p3_e3_pruning")
        m_pre = L.classification_metrics(logits, preds, ys, c2i,
                                         ref_preds=ref["preds"],
                                         ref_logits=ref["logits"])
        log(f"  params={n_par:,} ({100 * n_par / 646953:.1f}% of FP32) "
            f"FLOPs={flops:,} pre-FT acc={m_pre['accuracy']}")
        # fine-tune
        pm_ft, best_acc, best_sd = finetune(copy.deepcopy(pm))
        ckpt_ft = os.path.join(L.DIRS["ckpt_pruning"],
                               f"ms_pruned_{name}_ft.pth")
        saved_ft = L.save_variant(pm_ft, ckpt_ft, base, f"e3_{name}_ft",
                                  extra_meta=dict(meta, finetuned=True,
                                                  best_valid_acc=best_acc))
        logits, preds, ys, c2i = L.classify_logits(pm_ft, "valid", "cpu",
                                                   script="p3_e3_pruning")
        m_post = L.classification_metrics(logits, preds, ys, c2i,
                                          ref_preds=ref["preds"],
                                          ref_logits=ref["logits"])
        log(f"  post-FT acc={m_post['accuracy']} (best_val={best_acc}) "
            f"f1={m_post['macro_f1']} agree="
            f"{m_post['prediction_agreement_with_ref']} "
            f"ckpt={saved_ft['size_bytes']}B")
        results[name] = {"meta": meta, "params": n_par,
                         "param_fraction": round(n_par / 646953, 4),
                         "flops_bs1": flops,
                         "flops_vs_fp32": round(flops / out.get(
                             "flops_bs1_fp32", 1301350656), 4),
                         "valid_pre_ft": m_pre, "valid_post_ft": m_post,
                         "checkpoint_pre_ft": saved_pre,
                         "checkpoint_ft": saved_ft}

    out["flops_bs1_fp32"] = 1301350656
    L.json_dump(out, os.path.join(L.DIRS["res_comp"], "p3_e3_pruning.json"))
    log("E3 COMPLETE")
    _logf.close()


if __name__ == "__main__":
    main()