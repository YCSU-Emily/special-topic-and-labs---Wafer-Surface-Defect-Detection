#!/usr/bin/env python
"""p3_lib.py — shared infrastructure for Phase 4 P3 compression experiments.

Design constraints (frozen, see phase4/reports/p3_compression_design_zh_TW.md):
  - Phase 1-3 code/results and ALL original checkpoints are READ-ONLY.
  - Every write goes under phase4/p3/ (or phase4/reports/ for the final report).
  - Calibration: TRAIN split only, class-balanced, seed 42, manifest + sha256.
  - Valid: selection only. Test: single run after freeze manifest exists.
  - OOD: exact reuse of the frozen P2/P3 code path (p2_phase1 imports,
    RE._auroc parity, valid-known q95 threshold protocol).
"""
import copy
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------- paths ----
HERE = os.path.dirname(os.path.abspath(__file__))          # phase4/p3/scripts
P3 = os.path.abspath(os.path.join(HERE, ".."))              # phase4/p3
ROOT = os.path.abspath(os.path.join(P3, "..", ".."))        # project root
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "phase3", "src"))
sys.path.insert(0, os.path.join(ROOT, "phase4", "src"))
sys.path.insert(0, os.path.join(ROOT, "phase2", "src"))

import common                                    # noqa: E402
import research_eval as RE                         # noqa: E402
from p2_phase1 import (MultiRepHook, fit_maha, maha_scores,   # noqa: E402
                       knn_scores, cosine_scores, fpr95, REPS,
                       MAHA_EPS, KNN_K)
from sklearn.metrics import average_precision_score         # noqa: E402

SEED = 42
CLASSES = list(common.EXPECTED_CLASSES)
DATA = common.DEFAULT_DATA_ROOT
FOLDS = CLASSES                       # loco_v3 fold = held-out class
GPU = "cuda" if torch.cuda.is_available() else "cpu"


def disable_mha_fastpath():
    """PyTorch's MHA sparsity fast path (nn/modules/transformer.py) reads
    self.linear1.weight etc. as ATTRIBUTES. For a dynamically-quantized
    Linear, .weight is a METHOD, so the fast-path device check raises
    AttributeError. Disabling the fast path is the documented, correct
    workaround (it is a pure optimization; numerics are unchanged). We
    disable it GLOBALLY for every P3 variant — including the FP32 E0
    baseline — so all comparisons are apples-to-apples. Recorded as an
    environment/backend finding; Phase 1-3 code is NOT modified."""
    try:
        torch.backends.mha.set_fastpath_enabled(False)
        return True
    except Exception:
        return False


# Apply once at import so every entrypoint is consistent.
FASTPATH_OFF = disable_mha_fastpath()

CKPT_ORIG = {
    "cls_model": os.path.join(ROOT, "phase3", "models",
                              "ms_nose_rot_caug_best.pth"),
    "cls_alt": os.path.join(ROOT, "phase3", "models", "e7_caug_best.pth"),
}
LOCO_CKPT = {f: os.path.join(ROOT, "phase3", "models",
                             f"loco_v3_{f}_best.pth") for f in FOLDS}

DIRS = {
    "ckpt_fp16": os.path.join(P3, "checkpoints", "fp16"),
    "ckpt_bf16": os.path.join(P3, "checkpoints", "bf16"),
    "ckpt_int8": os.path.join(P3, "checkpoints", "int8"),
    "ckpt_pruning": os.path.join(P3, "checkpoints", "pruning"),
    "ckpt_combined": os.path.join(P3, "checkpoints", "combined"),
    "ckpt_training": os.path.join(P3, "checkpoints", "training"),
    "calib": os.path.join(P3, "calibration"),
    "res_cls": os.path.join(P3, "results", "classification"),
    "res_ood": os.path.join(P3, "results", "ood"),
    "res_bench": os.path.join(P3, "results", "benchmark"),
    "res_comp": os.path.join(P3, "results", "compression"),
    "figs": os.path.join(P3, "results", "figures"),
    "logs": os.path.join(P3, "logs"),
    "audits": os.path.join(P3, "audits"),
    "configs": os.path.join(P3, "configs", "experiment_configs"),
}
ACCESS_LOG = os.path.join(P3, "logs", "access_log.jsonl")


def ensure_dirs():
    for d in list(DIRS.values()):
        os.makedirs(d, exist_ok=True)


def log(msg):
    print(f"[p3 {time.strftime('%H:%M:%S')}]", msg, flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def json_dump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=str)
    return path


def set_seed(seed=SEED):
    common.set_seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)


# ------------------------------------------------------------ access log ---
def log_access(script, split, purpose, n_files=None):
    rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "script": script,
           "split": split, "purpose": purpose, "n_files": n_files}
    with open(ACCESS_LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")


def imagefolder(split, transform=None, script="?", classes=None):
    """ImageFolder with access logging (test split is loudly logged).
    classes != None -> subset to those classes (labels keep original
    class_to_idx mapping via ds.samples filtering)."""
    from torchvision import datasets
    tf = transform if transform is not None else common.get_transforms(False)
    ds = datasets.ImageFolder(os.path.join(DATA, split), transform=tf)
    if classes is not None:
        keep = set(classes)
        idx = [i for i, (p, _) in enumerate(ds.samples)
               if os.path.basename(os.path.dirname(p)) in keep]
        ds.samples = [ds.samples[i] for i in idx]
        ds.targets = [ds.targets[i] for i in idx]
        ds.classes = sorted(set(os.path.basename(os.path.dirname(p))
                                for p, _ in ds.samples))
        ds.class_to_idx = {c: ds.classes.index(c) for c in ds.classes}
    log_access(script, split, "ImageFolder load",
               n_files=len(ds.samples))
    return ds


# ---------------------------------------------------------- model basics ---
def load_ckpt(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=False)


def build_original(ckpt_path, device="cpu"):
    ck = load_ckpt(ckpt_path, device)
    model = common.build_model_from_ckpt(ck, device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def state_param_count(sd):
    return sum(v.numel() for v in sd.values() if hasattr(v, "numel"))


def variant_accounting(model):
    """Actual quantized-module accounting (never claim INT8 without this)."""
    counts = {}
    q_params = 0
    tot_params = 0
    for name, m in model.named_modules():
        tn = type(m).__name__
        counts[tn] = counts.get(tn, 0) + 1
    for name, p in model.named_parameters():
        n = p.numel()
        tot_params += n
        if "weight" in name or "bias" in name:
            # packed quantized params carry qscheme in module, not param;
            # detect via parent module type instead (done below)
            pass
    # quantized parameter bytes: walk quantized modules
    import torch.ao.nn.quantized as aqn
    q_mods = []
    for name, m in model.named_modules():
        if isinstance(m, (aqn.dynamic.Linear, aqn.Linear, aqn.Conv2d,
                          aqn.Conv3d)):
            w = m.weight()
            q_mods.append({"module": name or "<root>",
                           "type": type(m).__name__,
                           "packed_numel": w.numel(),
                           "dtype": str(w.dtype)})
    return {"module_type_counts": counts, "quantized_modules": q_mods,
            "total_parameters": tot_params}


def save_variant(model, out_path, base_ckpt, variant, extra_meta=None,
                dtype_note=None):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sd = {k: v.detach().cpu() if hasattr(v, "detach") else v
          for k, v in model.state_dict().items()}
    meta = {"base_ckpt": os.path.relpath(base_ckpt, ROOT),
            "base_ckpt_sha256": sha256_file(base_ckpt),
            "variant": variant, "seed": SEED,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "state_dict_keys": len(sd)}
    if extra_meta:
        meta.update(extra_meta)
    torch.save({"state_dict": sd, "meta": meta}, out_path)
    return {"path": os.path.relpath(out_path, ROOT),
            "size_bytes": os.path.getsize(out_path),
            "sha256": sha256_file(out_path),
            "state_params": state_param_count(sd),
            "dtype_note": dtype_note}


# ------------------------------------------------------------- variants ----
def make_cast(model, dtype):
    m = copy.deepcopy(model).to(dtype)
    return m


def make_dynamic_int8(model):
    from torch.ao.quantization import quantize_dynamic
    m = copy.deepcopy(model).cpu()
    m = quantize_dynamic(m, {nn.Linear}, dtype=torch.qint8)
    return m


def calib_loader(classes, manifest, bs=64, num_workers=2):
    """DataLoader over the frozen calibration manifest (TRAIN only)."""
    from torch.utils.data import DataLoader
    paths = []
    for cls in classes:
        paths += manifest["per_class"][cls]["files"]
    ds = _ManifestDataset(paths, common.get_transforms(False))
    log_access("calibration", "train", "calibration manifest loader",
               n_files=len(paths))
    return DataLoader(ds, batch_size=bs, shuffle=False,
                      num_workers=num_workers)


class _ManifestDataset(torch.utils.data.Dataset):
    def __init__(self, paths, transform):
        from PIL import Image
        self.paths = paths
        self.tf = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image
        import torchvision.transforms as T
        img = Image.open(self.paths[i]).convert("RGB")
        x = self.tf(img) if self.tf else T.ToTensor()(img)
        return x, 0


def make_static_int8_eager(model, calib_batches):
    """Eager-mode PTQ. *** NOT SUPPORTED in this build (torch 2.14.1+cu130,
    RTX 5090 host): quantized::conv2d.new and quantized::linear raise
    NotImplementedError on CPU (fbgemm/x86 kernels compiled out); evidence
    in results/compression/p3_quant_probe.json. Kept for the audit trail.
    Use make_static_int8_fx instead. ***"""
    qmodel = copy.deepcopy(model).cpu()
    qmodel.eval()
    qmodel.qconfig = torch.ao.quantization.get_default_qconfig("x86")
    prepared = torch.ao.quantization.prepare(qmodel, inplace=False)
    with torch.no_grad():
        for x, _ in calib_batches:
            prepared(x)
    quantized = torch.ao.quantization.convert(prepared, inplace=False)
    return quantized


def calib_loader_from_manifest(classes, bs=64, num_workers=0):
    """Deterministic calibration loader over the frozen TRAIN-only manifest.
    num_workers=0 + shuffle=False -> identical batch order every run, so
    observer statistics (and the quantized model) are reproducible."""
    from torch.utils.data import DataLoader
    manifest_path = os.path.join(L_CALIB_DIR, "calibration_manifest.json")
    manifest = json.load(open(manifest_path))
    paths = []
    for cls in classes:
        paths += [f["path"] for f in manifest["per_class"][cls]["files"]]
    ds = _ManifestDataset([os.path.join(ROOT, p) for p in paths],
                          common.get_transforms(False))
    log_access("calibration", "train", "calibration loader (manifest)",
               n_files=len(paths))
    return DataLoader(ds, batch_size=bs, shuffle=False,
                      num_workers=num_workers)


L_CALIB_DIR = os.path.join(P3, "calibration")


def make_static_int8_fx(model, calib_loader, mode="full"):
    """FX graph-mode static PTQ (the ONLY working static path in this
    build). mode='full': Conv2d+Linear INT8. mode='conv_only': partitioned
    — Conv2d INT8, all Linear/LayerNorm/etc. stay FP32 (module boundaries
    float -> frozen P2 hook pipeline sees float features)."""
    from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
    from torch.ao.quantization import QConfigMapping
    qmodel = copy.deepcopy(model).cpu().eval()
    qc = torch.ao.quantization.get_default_qconfig("x86")
    if mode == "full":
        qmap = QConfigMapping().set_global(qc)
    elif mode == "conv_only":
        qmap = QConfigMapping()
        for name, m in qmodel.named_modules():
            if isinstance(m, nn.Conv2d):
                qmap.set_module_name(name, qc)
    else:
        raise ValueError(mode)
    example = next(iter(calib_loader))[0]
    prepared = prepare_fx(qmodel, qmap, (example,))
    with torch.no_grad():
        for x, _ in calib_loader:
            prepared(x)
    fx = convert_fx(prepared)
    return fx


def fx_qdq_node_count(fx_model):
    """Count quantize/dequantize nodes in the FX graph (user requirement:
    check for qdq overhead)."""
    n_q = n_dq = 0
    for node in fx_model.graph.nodes:
        tn = str(node.target)
        if "quantize_per_tensor" in tn or "quantize_per_channel" in tn:
            n_q += 1
        if "dequantize" in tn:
            n_dq += 1
    return {"quantize_nodes": n_q, "dequantize_nodes": n_dq,
            "graph_nodes": len(list(fx_model.graph.nodes))}


# -------------------------------------------------------- classification ---
@torch.no_grad()
def classify_logits(model, split, device, bs=64, in_dtype=None,
                    cast_inputs=False, script="?", transform=None):
    """Run model over a split; return logits(float32), preds, labels.
    in_dtype + cast_inputs=False -> autocast (FP32 weights, GPU only).
    in_dtype + cast_inputs=True  -> weight-cast model: inputs cast,
    plain forward (no autocast)."""
    from torch.utils.data import DataLoader
    tf = transform if transform is not None else common.get_transforms(False)
    ds = imagefolder(split, tf, script=script)
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4)
    dev_model = next(model.parameters()).device
    logits, preds, ys = [], [], []
    for x, yb in loader:
        x = x.to(dev_model)
        if in_dtype is not None and not cast_inputs \
                and dev_model.type == "cuda":
            with torch.autocast(dev_model.type, dtype=in_dtype):
                lg = model(x)
        else:
            if in_dtype is not None:
                x = x.to(in_dtype)
            lg = model(x)
        logits.append(lg.float().cpu())
        preds.append(lg.argmax(1).cpu())
        ys.append(yb.numpy())
    return (torch.cat(logits), torch.cat(preds), np.concatenate(ys),
            ds.class_to_idx)


def classification_metrics(logits, preds, ys, class_to_idx,
                           ref_preds=None, ref_logits=None,
                           class_order=None):
    order = class_order or [class_to_idx[c] for c in CLASSES]
    inv = {order[i]: i for i in range(len(order))}
    y = np.array([inv[int(v)] for v in ys])
    p = np.array([inv[int(v)] for v in preds.numpy()])
    n = len(CLASSES)
    acc = float((y == p).mean())
    recall, f1 = [], []
    cm = np.bincount(y * n + p, minlength=n * n).reshape(n, n).astype(
        np.int64)
    for c in range(n):
        tp = int(cm[c, c])
        sup = int(cm[c, :].sum())
        pred_c = int(cm[:, c].sum())
        rec = tp / sup if sup else float("nan")
        prec = tp / pred_c if pred_c else float("nan")
        f1c = (2 * prec * rec / (prec + rec)) if (pred_c and sup
                                                  and prec + rec > 0) else 0.0
        recall.append(rec)
        f1.append(f1c)
    out = {"accuracy": round(acc, 4),
           "macro_f1": round(float(np.nanmean(f1)), 4),
           "per_class_recall": {CLASSES[c]: round(recall[c], 4)
                                for c in range(n)},
           "worst_class_recall": round(float(np.nanmin(recall)), 4),
           "confusion_matrix": cm.tolist(),
           "n": len(y)}
    if ref_preds is not None:
        rp = np.array([inv[int(v)] for v in ref_preds.numpy()])
        out["prediction_agreement_with_ref"] = round(float((p == rp).mean()), 4)
    if ref_logits is not None:
        rl = ref_logits.float().cpu().numpy()
        l = logits.float().cpu().numpy()
        d = np.abs(l - rl)
        out["logit_mae_vs_ref"] = round(float(d.mean()), 6)
        out["logit_max_abs_diff_vs_ref"] = round(float(d.max()), 6)
    return out


# ------------------------------------------------------------------ OOD ----
def _to_float(t):
    """Dequantize-if-needed: FX-converted models deliver quint8/qint8
    activations at quantized module boundaries (verified in probes).
    .dequantize() is exact w.r.t. the quantized value. Float tensors pass
    through unchanged (identity for FP32/FP16/BF16/dynamic-INT8 variants,
    so the frozen P2 pipeline semantics are preserved)."""
    if getattr(t, "is_quantized", False):
        return t.dequantize().detach()
    return t.detach()


class P3RepHook:
    """Mirror of the frozen p2_phase1.MultiRepHook (same three capture
    points, same spatial-mean gap) with dequantize-on-capture so FX
    graph-mode static INT8 models can feed the SAME P2 OOD pipeline.
    For float models this is behaviorally identical to MultiRepHook.

    FX functionalization fallback (probe evidence: p3_ood_probe.json /
    p3_ood_probe.log): in FX graph mode the `se` module is functionalized
    and its forward hook NEVER fires, while head/norm/proj remain called
    modules. The proj module's input is exactly the SE output tokens
    ((B,196,128) == se_output.flatten(2).transpose(1,2) per HybridMS
    forward), so when the se hook did not fire, GAP is recovered from the
    proj pre-hook input via reshape+spatial mean — the SAME mathematical
    capture point as P2's gap (verified: grid=14, 196=14*14)."""

    def __init__(self, model):
        self.cls = self.penult = self.gap = None
        self._gap_proj_input = None
        self._se_fired = False
        self.h1 = model.head.register_forward_pre_hook(
            lambda m, i: setattr(self, "cls", _to_float(i[0])))
        self.h2 = model.norm.register_forward_pre_hook(
            lambda m, i: setattr(self, "penult", _to_float(i[0])))
        se = getattr(model, "se", None)
        if se is not None and not isinstance(se, torch.nn.Identity):
            def _se_hook(m, i, o):
                self.gap = _to_float(o).mean(dim=(2, 3))
                self._se_fired = True
            self.h3 = se.register_forward_hook(_se_hook)
        else:
            self.h3 = None
        proj = getattr(model, "proj", None)
        if proj is not None:
            self.h4 = proj.register_forward_pre_hook(
                lambda m, i: setattr(self, "_gap_proj_input",
                                    _to_float(i[0])))
        else:
            self.h4 = None

    def finalize(self):
        """Call after each forward: when the se hook never fired (FX
        functionalization), recompute gap from THIS batch's proj input —
        overwriting, never re-appending a stale previous-batch tensor."""
        if not self._se_fired and self._gap_proj_input is not None:
            t = self._gap_proj_input
            B, T, D = t.shape
            grid = int(round(T ** 0.5))
            if grid * grid == T:
                self.gap = (t.transpose(1, 2)
                            .reshape(B, D, grid, grid).mean(dim=(2, 3)))

    def remove(self):
        self.h1.remove()
        self.h2.remove()
        if self.h3 is not None:
            self.h3.remove()
        if self.h4 is not None:
            self.h4.remove()


@torch.no_grad()
def extract_feats(model, split, device, bs=64, in_dtype=None, script="?",
                  hook_cls=None, cast_inputs=False):
    """Device-aware replica of p2_phase1.extract_multirep (same hook
    capture points, transforms, bs). hook_cls: MultiRepHook (frozen FP32
    path) or P3RepHook (quantized variants). Returns (logits, feats, ys).
    cast_inputs=True -> weight-cast model: inputs cast, plain forward
    (no autocast), mirroring classify_logits semantics."""
    from torch.utils.data import DataLoader
    ds = imagefolder(split, common.get_transforms(False), script=script)
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4)
    dev_model = next(model.parameters()).device
    HookCls = hook_cls or MultiRepHook
    logits_l, cls_l, pen_l, gap_l, ys = [], [], [], [], []
    hook = HookCls(model)
    for x, yb in loader:
        x = x.to(dev_model)
        if in_dtype is not None and dev_model.type == "cuda" \
                and not cast_inputs:
            with torch.autocast(dev_model.type, dtype=in_dtype):
                lg = model(x)
        else:
            if in_dtype is not None:
                x = x.to(in_dtype)
            lg = model(x)
        if hasattr(hook, "finalize"):
            hook.finalize()   # FX gap-from-proj fallback (P3RepHook only)
        logits_l.append(lg.detach().float().cpu())
        for name, lst in (("cls", cls_l), ("penult", pen_l), ("gap", gap_l)):
            v = getattr(hook, name, None)
            if v is not None:
                lst.append(v.detach().float().cpu())
        ys.append(yb.numpy())
    hook.remove()
    cat = lambda ls: torch.cat(ls)
    # Reps whose hook never fired (FX functionalization) are simply
    # absent from feats; ood_fold_metrics computes over present reps and
    # the caller records the missing ones as N/A (never silently dropped)
    feats = {}
    if cls_l:
        feats["cls"] = cat(cls_l)
    if pen_l:
        feats["penult"] = cat(pen_l)
    if gap_l:
        feats["gap"] = cat(gap_l)
    if cls_l and gap_l:
        feats["concat"] = torch.cat([cat(cls_l), cat(gap_l)], dim=1)
    return cat(logits_l), feats, np.concatenate(ys)


def ood_fold_metrics(feats, ys9, logits, held_idx, keep):
    """EXACT replica of the p2_phase1 per-fold metric block (lines
    202-259): known-filter, remap, fit on train-known, valid-known q95
    threshold, RE._auroc parity, AUPR/FPR95/TPR@FPR5.
    feats: dict split-> {rep->tensor}; returns (fold_dict, score_dump)."""
    tr_mask = ys9["train"] != held_idx
    va_mask = ys9["valid"] != held_idx
    tr_y = np.array([keep.index(CLASSES[i]) for i in ys9["train"][tr_mask]])
    va_y = np.array([keep.index(CLASSES[i]) for i in ys9["valid"][va_mask]])
    # FX graph-mode functionalizes the SE module -> gap/concat hooks never
    # fire (probe evidence: p3_ood_probe.json). Variants may supply a
    # SUBSET of REPS; metrics are computed for the reps present, and the
    # missing ones are reported as N/A (recorded, never silently dropped).
    reps = [r for r in REPS
            if r in feats.get("train", {}) and feats["train"][r] is not None]
    train_feats = {r: feats["train"][r][tr_mask] for r in reps}
    valid_feats = {r: feats["valid"][r][va_mask] for r in reps}
    test_feats = {r: feats["test"][r] for r in reps}
    te_y9 = ys9["test"]
    unknown = (te_y9 == held_idx).astype(int)
    known_mask = unknown == 0
    true8 = np.array([keep.index(CLASSES[i]) if i != held_idx else -1
                       for i in te_y9])
    if logits is not None:
        known_acc = float((logits.argmax(1).numpy()[known_mask]
                           == true8[known_mask]).mean())
        known_acc = round(known_acc, 4)
    else:
        # logits not available (P2 cache path) -> caller cites P2's
        # stored per-fold known_class_accuracy instead
        known_acc = None
    fold = {"held_out": CLASSES[held_idx], "n_known_test": int(known_mask.sum()),
            "n_unknown_test": int(unknown.sum()),
            "known_class_accuracy": known_acc}
    dump = {"y_test": te_y9, "y_valid": ys9["valid"], "held_idx": held_idx}
    for r in reps:
        means, P = fit_maha(train_feats[r], tr_y, len(keep))
        bank = train_feats[r]
        for split, fts in (("test", test_feats[r]), ("valid", valid_feats[r])):
            s = {"maha": maha_scores(fts, means, P),
                 "knn": knn_scores(fts, bank),
                 "cosine": cosine_scores(fts, means)}
            for m, v in s.items():
                dump[f"{r}_{m}_{split}"] = v.numpy()
        for m in ("maha", "knn", "cosine"):
            te_s = dump[f"{r}_{m}_test"]
            va_s = dump[f"{r}_{m}_valid"]
            au = float(RE._auroc(te_s, unknown))
            thr = float(np.quantile(va_s, 0.95))
            tpr_fpr5 = float((te_s[~known_mask] > thr).mean())
            fold[f"auroc_{r}_{m}"] = round(au, 4)
            fold[f"aupr_{r}_{m}"] = round(float(
                average_precision_score(unknown, te_s)), 4)
            fold[f"fpr95_{r}_{m}"] = round(fpr95(te_s, unknown), 4)
            fold[f"tpr_at_fpr5_{r}_{m}"] = round(tpr_fpr5, 4)
            fold[f"thr_valid_{r}_{m}"] = round(thr, 4)
    return fold, dump


def drift_diagnostics(fp32_feats, var_feats, fp32_scores, var_scores):
    """Feature/score drift: cosine sim per sample (cls), spearman of
    scores, mean/std shift. Diagnostic only — never a selection input."""
    from scipy.stats import spearmanr
    a = fp32_feats.numpy()
    b = var_feats.numpy()
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1)
                            * np.linalg.norm(b, axis=1) + 1e-12)
    rho = float(spearmanr(fp32_scores, var_scores).statistic)
    return {"cos_mean": round(float(cos.mean()), 6),
            "cos_min": round(float(cos.min()), 6),
            "spearman_scores": round(rho, 6),
            "score_mean_shift": round(float(var_scores.mean()
                                            - fp32_scores.mean()), 6),
            "score_std_ratio": round(float(var_scores.std()
                                           / (fp32_scores.std() + 1e-12)), 6)}


# ------------------------------------------------------------- freeze ------
FREEZE_PATH = os.path.join(P3, "results", "freeze_manifest.json")


def freeze_exists():
    return os.path.exists(FREEZE_PATH)


def require_frozen(script):
    if not freeze_exists():
        raise RuntimeError(f"{script}: freeze manifest missing — test "
                           "evaluation refused")
    fm = json.load(open(FREEZE_PATH))
    log(f"freeze manifest OK (frozen_at={fm.get('frozen_at')}, "
        f"git={fm.get('git_head')})")
    return fm


# ------------------------------------------------------------- benchmark ---
def cuda_time_zone(fn, iters):
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for s, e in zip(starts, ends):
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    return np.array([s.elapsed_time(e) for s, e in zip(starts, ends)])