"""model_registry.py — registry of the REAL trained checkpoints in this repo.

Every entry maps to an existing checkpoint file and is rebuilt with the
EXACT recipe used by the frozen P3 test evaluation
(phase4/p3/scripts/p3_classification_eval.py, commit d9a5b19). Research
code and artifacts are READ-ONLY; this module only imports them.

Design notes
------------
* Lazy loading: each model is built ONCE on first use and cached
  (thread-safe). Quantized/FX variants are CPU-only — GPU INT8 kernels
  are NOT SUPPORTED in this build (torch 2.14.1+cu130 / RTX 5090;
  evidence: phase4/p3/results/compression/p3_quant_probe.json).
* Metrics shown in the UI come from the REAL P3 test evaluation
  (phase4/p3/results/classification/p3_test_evaluation.json) — never
  fabricated. Fields without recorded data are reported as null (N/A).
* p3_lib is imported for the frozen recipes (build_original,
  make_dynamic_int8, make_static_int8_fx, calib_loader_from_manifest).
  p3_lib has NO module-level side effects except disabling the MHA
  fast path — which is exactly what P3 did globally, so numerics stay
  apples-to-apples with the recorded results.
* PrunedHybridMS comes from webapp/backend/pruned_arch.py (verbatim
  copy; p3_e3_pruning.py cannot be imported because it truncates an
  original P3 log at module level).
"""
import hashlib
import json
import os
import sys
import threading
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))       # webapp/backend
WEBAPP = os.path.abspath(os.path.join(HERE, ".."))     # webapp/
ROOT = os.path.abspath(os.path.join(WEBAPP, ".."))    # project root

# Read-only import paths (same layout p3_lib uses).
for _p in (os.path.join(ROOT, "src"),
           os.path.join(ROOT, "phase4", "p3", "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common                                          # noqa: E402
import p3_lib as L                                     # noqa: E402

if __package__ in (None, ""):        # standalone execution fallback
    sys.path.insert(0, HERE)
    from pruned_arch import PrunedHybridMS              # noqa: E402
else:                                 # package import (backend.model_registry)
    from .pruned_arch import PrunedHybridMS             # noqa: E402

CLASSES = list(common.EXPECTED_CLASSES)
BASE_CKPT = os.path.join(ROOT, "phase3", "models",
                         "ms_nose_rot_caug_best.pth")
FT_CKPT_REL = "phase4/p3/checkpoints/pruning/ms_pruned_conv_10pct_ft.pth"
DIMS = {"c1": 29, "c2": 58, "c3": 86}          # conv_10pct (E3 selection)
P3_TEST_JSON = os.path.join(
    ROOT, "phase4/p3/results/classification/p3_test_evaluation.json")
FREEZE_JSON = os.path.join(ROOT, "phase4/p3/results/freeze_manifest.json")
GPU = "cuda" if torch.cuda.is_available() else "cpu"
INPUT_SIZE = (224, 224)


def _abs(rel):
    return os.path.join(ROOT, rel)


def _resolve_device(policy):
    """policy: 'auto' -> GPU when available else CPU; 'cpu' -> CPU."""
    if policy == "cpu":
        return "cpu"
    return GPU if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------
# Builders — mirror p3_classification_eval.py VARIANTS recipes exactly.
# Each returns (model, in_dtype) where in_dtype is the input cast applied
# for weight-cast variants (cast_inputs=True semantics), else None.
# --------------------------------------------------------------------------
def _b_fp32(device):
    m, _ = L.build_original(BASE_CKPT, device)
    return m, None


def _b_cast(ckpt_rel, dtype):
    def f(device):
        dev = _resolve_device(device)
        m, _ = L.build_original(BASE_CKPT, dev)
        sd = torch.load(_abs(ckpt_rel), map_location=dev,
                        weights_only=False)["state_dict"]
        m.load_state_dict({k: v.to(dev) for k, v in sd.items()})
        return m.to(dtype), dtype
    return f


def _b_dynamic(ckpt_rel, base):
    def f(device):
        m = base("cpu")
        dq = L.make_dynamic_int8(m)          # deepcopy + cpu + quantize
        sd = torch.load(_abs(ckpt_rel), map_location="cpu",
                        weights_only=False)["state_dict"]
        dq.load_state_dict(sd)
        return dq, None
    return f


def _b_fx(ckpt_rel, mode):
    def f(device):
        m, _ = L.build_original(BASE_CKPT, "cpu")
        calib = L.calib_loader_from_manifest(L.CLASSES, bs=64,
                                             num_workers=0)
        fx = L.make_static_int8_fx(m, calib, mode=mode)
        sd = torch.load(_abs(ckpt_rel), map_location="cpu",
                        weights_only=False)["state_dict"]
        fx.load_state_dict(sd)
        return fx, None
    return f


def _b_pruned(ckpt_rel, dtype=None):
    def f(device):
        pm = PrunedHybridMS(num_classes=9, d_model=128, nhead=4,
                            num_encoder_layers=3, dim_feedforward=256,
                            grid=14, dropout=0.1, use_se=False,
                            c1=DIMS["c1"], c2=DIMS["c2"], c3=DIMS["c3"])
        sd = torch.load(_abs(ckpt_rel), map_location="cpu",
                        weights_only=False)["state_dict"]
        pm.load_state_dict(sd, strict=True)
        pm.eval()
        dev = _resolve_device(device)
        pm = pm.to(dev)
        if dtype is not None:
            pm = pm.to(dtype)
        return pm, dtype
    return f


def _b_pruned_fx(ckpt_rel):
    def f(device):
        # base: bare pruned FP32 model from the E3 FT checkpoint
        pm = PrunedHybridMS(num_classes=9, d_model=128, nhead=4,
                            num_encoder_layers=3, dim_feedforward=256,
                            grid=14, dropout=0.1, use_se=False,
                            c1=DIMS["c1"], c2=DIMS["c2"], c3=DIMS["c3"])
        sd_ft = torch.load(_abs(FT_CKPT_REL), map_location="cpu",
                           weights_only=False)["state_dict"]
        pm.load_state_dict(sd_ft, strict=True)
        pm.eval()
        calib = L.calib_loader_from_manifest(L.CLASSES, bs=64,
                                             num_workers=0)
        fx = L.make_static_int8_fx(pm, calib, mode="full")
        sd_fx = torch.load(_abs(ckpt_rel), map_location="cpu",
                           weights_only=False)["state_dict"]
        fx.load_state_dict(sd_fx)
        return fx, None
    return f


# --------------------------------------------------------------------------
# Registry definitions (10 loadable variants of the frozen P3 family).
# 'variant_key' = key in p3_test_evaluation.json (REAL test metrics).
# --------------------------------------------------------------------------
def _registry():
    return [
        {
            "id": "fp32_baseline",
            "name": "HybridMS FP32 Baseline",
            "family": "Baseline",
            "architecture": "HybridMS (CNN 3->32->64->96->128 + FPN laterals "
                            "+ 14x14 multi-scale tokens + CLS + 3-layer "
                            "Transformer encoder, d_model=128, 4 heads)",
            "ckpt": BASE_CKPT,
            "ckpt_rel": "phase3/models/ms_nose_rot_caug_best.pth",
            "variant_key": "fp32_baseline",
            "recipe": "common.build_model_from_ckpt (model_type=hybrid_ms, "
                      "use_se=False)",
            "device_policy": "auto",
            "dtype": "float32",
            "cast_inputs": False,
            "builder": _b_fp32,
        },
        {
            "id": "fp16_cast",
            "name": "HybridMS FP16 Weight-Cast",
            "family": "Precision (P3 E1a)",
            "architecture": "HybridMS, weights cast to float16",
            "ckpt": _abs("phase4/p3/checkpoints/fp16/ms_nose_rot_caug_fp16"
                         ".pth"),
            "ckpt_rel": "phase4/p3/checkpoints/fp16/"
                        "ms_nose_rot_caug_fp16.pth",
            "variant_key": "e1a_fp16_cast",
            "recipe": "build base + load cast state_dict + .to(float16); "
                      "inputs cast to float16 (cast_inputs=True)",
            "device_policy": "auto",
            "dtype": "float16",
            "cast_inputs": True,
            "builder": _b_cast("phase4/p3/checkpoints/fp16/"
                               "ms_nose_rot_caug_fp16.pth", torch.float16),
        },
        {
            "id": "bf16_cast",
            "name": "HybridMS BF16 Weight-Cast",
            "family": "Precision (P3 E1b)",
            "architecture": "HybridMS, weights cast to bfloat16",
            "ckpt": _abs("phase4/p3/checkpoints/bf16/ms_nose_rot_caug_bf16"
                         ".pth"),
            "ckpt_rel": "phase4/p3/checkpoints/bf16/"
                        "ms_nose_rot_caug_bf16.pth",
            "variant_key": "e1b_bf16_cast",
            "recipe": "build base + load cast state_dict + .to(bfloat16); "
                      "inputs cast to bfloat16 (cast_inputs=True)",
            "device_policy": "auto",
            "dtype": "bfloat16",
            "cast_inputs": True,
            "builder": _b_cast("phase4/p3/checkpoints/bf16/"
                               "ms_nose_rot_caug_bf16.pth",
                               torch.bfloat16),
        },
        {
            "id": "dynamic_int8",
            "name": "HybridMS Dynamic INT8 (Linear)",
            "family": "Quantization (P3 E2a)",
            "architecture": "HybridMS + quantize_dynamic({Linear}, qint8)",
            "ckpt": _abs("phase4/p3/checkpoints/int8/"
                         "ms_nose_rot_caug_dynint8.pth"),
            "ckpt_rel": "phase4/p3/checkpoints/int8/"
                        "ms_nose_rot_caug_dynint8.pth",
            "variant_key": "e2a_dynamic_int8",
            "recipe": "fp32 CPU base -> quantize_dynamic -> load saved "
                      "quantized state_dict; CPU-only (GPU INT8 kernels "
                      "NOT SUPPORTED in this build)",
            "device_policy": "cpu",
            "dtype": "int8 (Linear weights, dynamic)",
            "cast_inputs": False,
            "builder": _b_dynamic("phase4/p3/checkpoints/int8/"
                                 "ms_nose_rot_caug_dynint8.pth",
                                 lambda d: _b_fp32("cpu")[0]),
        },
        {
            "id": "static_fx_full",
            "name": "HybridMS Static INT8 (FX full)",
            "family": "Quantization (P3 E2b)",
            "architecture": "HybridMS + FX graph-mode static PTQ "
                            "(Conv2d+Linear INT8)",
            "ckpt": _abs("phase4/p3/checkpoints/int8/"
                         "ms_nose_rot_caug_e2b_static_int8_fx_full.pth"),
            "ckpt_rel": "phase4/p3/checkpoints/int8/"
                        "ms_nose_rot_caug_e2b_static_int8_fx_full.pth",
            "variant_key": "e2b_static_fx_full",
            "recipe": "fp32 CPU base -> make_static_int8_fx(mode='full', "
                      "frozen TRAIN-only calibration manifest) -> load "
                      "saved converted state_dict; CPU-only",
            "device_policy": "cpu",
            "dtype": "int8 (FX graph mode)",
            "cast_inputs": False,
            "builder": _b_fx("phase4/p3/checkpoints/int8/"
                            "ms_nose_rot_caug_e2b_static_int8_fx_full.pth",
                            "full"),
        },
        {
            "id": "static_fx_conv_only",
            "name": "HybridMS Static INT8 (FX conv-only)",
            "family": "Quantization (P3 E2b)",
            "architecture": "HybridMS + FX static PTQ, Conv2d INT8 only "
                            "(Linear/LayerNorm stay FP32)",
            "ckpt": _abs("phase4/p3/checkpoints/int8/"
                         "ms_nose_rot_caug_e2b_static_int8_fx_conv_only"
                         ".pth"),
            "ckpt_rel": "phase4/p3/checkpoints/int8/"
                        "ms_nose_rot_caug_e2b_static_int8_fx_conv_only.pth",
            "variant_key": "e2b_static_fx_conv_only",
            "recipe": "fp32 CPU base -> make_static_int8_fx(mode="
                      "'conv_only', frozen calibration manifest) -> load "
                      "saved converted state_dict; CPU-only",
            "device_policy": "cpu",
            "dtype": "int8 (FX graph mode, conv only)",
            "cast_inputs": False,
            "builder": _b_fx("phase4/p3/checkpoints/int8/"
                            "ms_nose_rot_caug_e2b_static_int8_fx_conv_only"
                            ".pth", "conv_only"),
        },
        {
            "id": "pruned_conv10_ft",
            "name": "Pruned-10% Conv + Fine-Tuned",
            "family": "Pruning (P3 E3)",
            "architecture": "PrunedHybridMS c1=29, c2=58, c3=86 "
                             "(d_model=128 unchanged), fine-tuned 10 epochs "
                             "on TRAIN with rotation augmentation",
            "ckpt": _abs("phase4/p3/checkpoints/pruning/"
                         "ms_pruned_conv_10pct_ft.pth"),
            "ckpt_rel": "phase4/p3/checkpoints/pruning/"
                        "ms_pruned_conv_10pct_ft.pth",
            "variant_key": "e3_pruned_conv_10pct_ft",
            "recipe": "PrunedHybridMS(DIMS) + load state_dict strict=True",
            "device_policy": "auto",
            "dtype": "float32",
            "cast_inputs": False,
            "builder": _b_pruned("phase4/p3/checkpoints/pruning/"
                                 "ms_pruned_conv_10pct_ft.pth"),
        },
        {
            "id": "pruned_fp16",
            "name": "Pruned-10% + FP16  (best compression)",
            "family": "Combined (P3 E4a)",
            "architecture": "PrunedHybridMS (c1=29,c2=58,c3=86) + fp16 "
                            "weight cast",
            "ckpt": _abs("phase4/p3/checkpoints/combined/"
                         "ms_pruned_conv_10pct_fp16.pth"),
            "ckpt_rel": "phase4/p3/checkpoints/combined/"
                        "ms_pruned_conv_10pct_fp16.pth",
            "variant_key": "e4a_pruned_fp16",
            "recipe": "PrunedHybridMS(DIMS) + load state_dict + .to("
                      "float16); inputs cast to float16",
            "device_policy": "auto",
            "dtype": "float16",
            "cast_inputs": True,
            "builder": _b_pruned("phase4/p3/checkpoints/combined/"
                                "ms_pruned_conv_10pct_fp16.pth",
                                torch.float16),
        },
        {
            "id": "pruned_dynint8",
            "name": "Pruned-10% + Dynamic INT8",
            "family": "Combined (P3 E4b)",
            "architecture": "PrunedHybridMS + quantize_dynamic({Linear}, "
                            "qint8)",
            "ckpt": _abs("phase4/p3/checkpoints/combined/"
                         "ms_pruned_conv_10pct_dynint8.pth"),
            "ckpt_rel": "phase4/p3/checkpoints/combined/"
                        "ms_pruned_conv_10pct_dynint8.pth",
            "variant_key": "e4b_pruned_dynint8",
            "recipe": "pruned fp32 CPU base -> quantize_dynamic -> load "
                      "saved quantized state_dict; CPU-only",
            "device_policy": "cpu",
            "dtype": "int8 (Linear weights, dynamic)",
            "cast_inputs": False,
            "builder": _b_dynamic("phase4/p3/checkpoints/combined/"
                                 "ms_pruned_conv_10pct_dynint8.pth",
                                 lambda d: _b_pruned(FT_CKPT_REL)("cpu")[0]),
        },
        {
            "id": "pruned_fxstatic",
            "name": "Pruned-10% + Static INT8 (FX full)",
            "family": "Combined (P3 E4c)",
            "architecture": "PrunedHybridMS + FX graph-mode static PTQ "
                            "(Conv2d+Linear INT8)",
            "ckpt": _abs("phase4/p3/checkpoints/combined/"
                         "ms_pruned_conv_10pct_fxstatic.pth"),
            "ckpt_rel": "phase4/p3/checkpoints/combined/"
                        "ms_pruned_conv_10pct_fxstatic.pth",
            "variant_key": "e4c_pruned_fxstatic",
            "recipe": "pruned fp32 base (E3 FT ckpt) -> make_static_int8_"
                      "fx(mode='full', frozen calibration manifest) -> "
                      "load saved converted state_dict; CPU-only",
            "device_policy": "cpu",
            "dtype": "int8 (FX graph mode)",
            "cast_inputs": False,
            "builder": _b_pruned_fx("phase4/p3/checkpoints/combined/"
                                    "ms_pruned_conv_10pct_fxstatic.pth"),
        },
    ]


# --------------------------------------------------------------------------
# Loading state
# --------------------------------------------------------------------------
_CACHE = {}                       # id -> {"model":…, "in_dtype":…, "device":…, "params":…, "load_seconds":…}
_LOCK = threading.Lock()
_METRICS = None
_FREEZE = None


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _state_param_count(path):
    """Parameter count straight from the checkpoint's state_dict (never
    estimated). Quantized checkpoints report packed-param element counts."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    return sum(v.numel() for v in sd.values() if hasattr(v, "numel"))


def load_metrics():
    """REAL dataset-level metrics from the frozen P3 test evaluation."""
    global _METRICS, _FREEZE
    if _METRICS is None:
        d = json.load(open(P3_TEST_JSON))
        _METRICS = {k: v for k, v in d["results"].items()
                    if isinstance(v, dict) and "accuracy" in v}
    if _FREEZE is None:
        _FREEZE = json.load(open(FREEZE_JSON))
    return _METRICS, _FREEZE


def registry():
    """Full registry metadata (no model building). Metrics + sizes + sha
    are attached; parameters are computed from the checkpoint state_dict."""
    metrics, freeze = load_metrics()
    out = []
    for e in _registry():
        m = dict(e)
        m.pop("builder", None)
        vk = e["variant_key"]
        tm = metrics.get(vk, {})
        fz = freeze.get("variants", {}).get(vk, {})
        size = (os.path.getsize(e["ckpt"])
                if os.path.exists(e["ckpt"]) else None)
        entry = {
            "id": e["id"],
            "name": e["name"],
            "family": e["family"],
            "architecture": e["architecture"],
            "checkpoint": e["ckpt_rel"],
            "checkpoint_exists": os.path.exists(e["ckpt"]),
            "model_size_bytes": size if size is not None
                               else fz.get("size_bytes"),
            "recipe": e["recipe"],
            "device_policy": e["device_policy"],
            "dtype": e["dtype"],
            "input": {"width": INPUT_SIZE[0], "height": INPUT_SIZE[1],
                       "channels": 3,
                       "preprocessing": "RGB -> Resize((224,224)) -> "
                                        "ToTensor (no normalization; "
                                        "identical to training/eval "
                                        "pipeline, src/common.py "
                                        "get_transforms(False))"},
            "output": "9 class logits (softmax applied for display "
                      "probabilities)",
            "num_classes": 9,
            "classes": CLASSES,
            "metrics_source": "phase4/p3/results/classification/"
                              "p3_test_evaluation.json (P3 post-freeze "
                              "single-pass TEST evaluation)",
            "test_accuracy": tm.get("accuracy"),
            "test_macro_f1": tm.get("macro_f1"),
            "test_worst_class_recall": tm.get("worst_class_recall"),
            "test_per_class_recall": tm.get("per_class_recall"),
            "eval_device_recorded": tm.get("device"),
            "eval_dtype_recorded": tm.get("compute_dtype"),
            "eval_seconds_recorded": tm.get("eval_seconds"),
            "valid_accuracy_recorded": fz.get("valid_accuracy"),
            "freeze_recipe": fz.get("recipe"),
            "loaded": e["id"] in _CACHE,
        }
        out.append(entry)
    return out


def get_model(model_id):
    """Lazy-load (once) and cache. Returns (model, in_dtype, device)."""
    with _LOCK:
        if model_id in _CACHE:
            c = _CACHE[model_id]
            return c["model"], c["in_dtype"], c["device"]
        entry = next((e for e in _registry() if e["id"] == model_id), None)
        if entry is None:
            raise KeyError(model_id)
        if not os.path.exists(entry["ckpt"]):
            raise FileNotFoundError(entry["ckpt"])
        device = _resolve_device(entry["device_policy"])
        t0 = time.time()
        model, in_dtype = entry["builder"](device)
        model.eval()
        params = _state_param_count(entry["ckpt"])
        _CACHE[model_id] = {"model": model, "in_dtype": in_dtype,
                           "device": str(next(model.parameters()).device)
                           if any(True for _ in model.parameters())
                           else device,
                           "params": params,
                           "load_seconds": round(time.time() - t0, 2)}
        c = _CACHE[model_id]
        return c["model"], c["in_dtype"], c["device"]


def loaded_info(model_id):
    c = _CACHE.get(model_id)
    if c is None:
        return None
    return {"device": c["device"], "parameters": c["params"],
            "load_seconds": c["load_seconds"]}


def loaded_ids():
    return sorted(_CACHE.keys())


def unload_all():
    with _LOCK:
        _CACHE.clear()


def sha256_of(model_id):
    entry = next((e for e in _registry() if e["id"] == model_id), None)
    if entry is None or not os.path.exists(entry["ckpt"]):
        return None
    return _sha256(entry["ckpt"])
