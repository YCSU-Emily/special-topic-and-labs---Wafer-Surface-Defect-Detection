"""inference.py — REAL model inference for the web app.

Every prediction comes from an actual forward pass of a real
checkpoint in this repository (webapp/backend/model_registry.py).
No simulated results, no random numbers, no fabricated metrics.

* logits -> softmax(float32) for display probabilities (the models are
  trained with CrossEntropyLoss and evaluated with argmax in the
  research code; softmax is the standard probability transform for
  display and does not alter the predicted class).
* Inference time is measured around the forward pass with CUDA
  synchronization when running on GPU (so the number is real).
* Device/dtype actually used are reported per prediction.
"""
import time

import torch

from . import image_processor as IP
from . import model_registry as MR


class ModelLoadError(RuntimeError):
    """Raised when a registered model cannot be loaded (rule: failures
    must be surfaced clearly, never hidden)."""


def _forward_with_timing(model, x, device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(x)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    return logits, ms


@torch.no_grad()
def predict(model_id: str, pil_img, angle_deg: float = 0.0) -> dict:
    """Full pipeline: rotate (real pixels) -> preprocess -> forward."""
    try:
        model, in_dtype, device = MR.get_model(model_id)
    except KeyError as exc:
        raise KeyError(f"Unknown model id: {exc}") from exc
    except Exception as exc:
        raise ModelLoadError(
            f"Model '{model_id}' failed to load: {exc}") from exc

    rotated = IP.rotate_image(pil_img, angle_deg)
    x = IP.preprocess(rotated, dtype=in_dtype).unsqueeze(0).to(device)

    logits, ms = _forward_with_timing(model, x, device)
    logits_f = logits.float().cpu().squeeze(0)
    if not torch.isfinite(logits_f).all():
        raise ModelLoadError(
            f"Model '{model_id}' produced non-finite logits — result "
            "refused (never reported as a valid prediction).")
    probs = torch.softmax(logits_f, dim=-1)
    pred_idx = int(torch.argmax(logits_f).item())
    classes = MR.CLASSES

    param_device = device
    return {
        "model_id": model_id,
        "model_name": next((e["name"] for e in MR.registry()
                            if e["id"] == model_id), model_id),
        "predicted_class": classes[pred_idx],
        "class_index": pred_idx,
        "confidence": round(float(probs[pred_idx].item()), 6),
        "is_normal": classes[pred_idx] == "Normal",
        "probabilities": {c: round(float(probs[i].item()), 6)
                          for i, c in enumerate(classes)},
        "inference_time_ms": round(ms, 3),
        "rotation_angle_deg": round(float(angle_deg) % 360.0, 2),
        "device": param_device,
        "input_tensor_dtype": str(in_dtype) if in_dtype is not None
                            else "torch.float32",
        "input_resolution": "3x224x224",
        "image_before_rotation": IP.image_info(pil_img),
        "image_after_rotation": IP.image_info(rotated),
    }


def predict_multi(model_ids, pil_img, angle_deg: float = 0.0):
    """Sequential multi-model inference on ONE image (comparison)."""
    results = []
    for mid in model_ids:
        try:
            results.append(predict(mid, pil_img, angle_deg))
        except (KeyError, ModelLoadError) as exc:
            results.append({"model_id": mid, "error": str(exc)})
    return results


def rotation_test(model_id: str, pil_img, angles=(0.0, 90.0, 180.0, 270.0)):
    """Real inference at each angle on the SAME image. Results are
    measured — rotation invariance is NOT assumed."""
    out = []
    for a in angles:
        try:
            out.append(predict(model_id, pil_img, a))
        except (KeyError, ModelLoadError) as exc:
            out.append({"model_id": model_id, "rotation_angle_deg": a,
                        "error": str(exc)})
    return out
