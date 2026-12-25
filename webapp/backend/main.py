"""main.py — FastAPI backend for the WAFER AI inspection platform.

Run (from the project root, with the mmipVLM conda env active):
    uvicorn webapp.backend.main:app --reload --host 0.0.0.0 --port 8000

Or from inside webapp/ with the backend package on the path:
    cd webapp && uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000

All predictions are REAL forward passes of the repository's trained
checkpoints (see model_registry.py). Nothing is simulated.
"""
import os
import sys
import tempfile
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

HERE = os.path.dirname(os.path.abspath(__file__))       # webapp/backend
WEBAPP = os.path.abspath(os.path.join(HERE, ".."))      # webapp/
ROOT = os.path.abspath(os.path.join(WEBAPP, ".."))     # project root
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if WEBAPP not in sys.path:
    sys.path.insert(0, WEBAPP)

from backend import db as DB                             # noqa: E402
from backend import image_processor as IP               # noqa: E402
from backend import model_registry as MR                # noqa: E402
from backend.inference import (ModelLoadError, predict,  # noqa: E402
                               predict_multi, rotation_test)

app = FastAPI(
    title="WAFER AI — Intelligent Surface Defect Detection System",
    description="Real inference from the repository's trained wafer-defect "
                "classification checkpoints (HybridMS family, P1/P3 research "
                "artifacts). No simulated results.",
    version="1.0.0",
)

FRONTEND_DIR = os.path.join(WEBAPP, "frontend")


@app.on_event("startup")
def _startup():
    DB.init_db()


def _valid_ids():
    return [e["id"] for e in MR.registry()]


def _check_model(model_id: str):
    if model_id not in _valid_ids():
        raise HTTPException(
            status_code=404,
            detail={"error": f"Unknown model id '{model_id}'.",
                    "valid_ids": _valid_ids()})


def _parse_angle(angle) -> float:
    try:
        a = float(angle)
    except (TypeError, ValueError):
        raise HTTPException(status_code=422,
                            detail="rotation_angle must be a number.")
    if a != a:  # NaN
        raise HTTPException(status_code=422,
                            detail="rotation_angle must be finite.")
    return a % 360.0


@app.get("/api/health")
def health():
    import torch
    return {
        "status": "ok",
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0)
                    if torch.cuda.is_available() else None,
        "torch_version": torch.__version__,
        "models_registered": len(_valid_ids()),
        "models_loaded": MR.loaded_ids(),
        "database": os.path.relpath(DB.DB_PATH, ROOT),
        "database_ok": os.access(DB.STORAGE, os.W_OK),
    }


@app.get("/api/models")
def models():
    return {"models": MR.registry(), "classes": MR.CLASSES,
            "primary_model": "fp32_baseline"}


@app.get("/api/models/{model_id}")
def model_detail(model_id: str):
    _check_model(model_id)
    entry = next(e for e in MR.registry() if e["id"] == model_id)
    entry = dict(entry)
    entry["sha256"] = MR.sha256_of(model_id)
    entry["loaded_info"] = MR.loaded_info(model_id)
    return entry


@app.get("/api/model-info")
def model_info():
    """Dashboard 'Model Information' card — REAL data only."""
    entry = next(e for e in MR.registry()
                 if e["id"] == "fp32_baseline")
    return {
        "model_name": "HybridMS (ms_nose_rot_caug)",
        "architecture": entry["architecture"],
        "num_classes": 9,
        "classes": MR.CLASSES,
        "input_resolution": "224x224x3 (RGB, Resize+ToTensor, no norm)",
        "checkpoint": entry["checkpoint"],
        "checkpoint_size_bytes": entry["model_size_bytes"],
        "checkpoint_sha256": MR.sha256_of("fp32_baseline"),
        "model_status": "ready" if entry["checkpoint_exists"]
                        else "MISSING",
        "test_accuracy": entry["test_accuracy"],
        "test_macro_f1": entry["test_macro_f1"],
        "metrics_source": entry["metrics_source"],
        "registry_size": len(_valid_ids()),
        "device": "cuda" if MR.GPU == "cuda" else "cpu",
    }


async def _read_upload(file: UploadFile):
    data = await file.read()
    try:
        img = IP.load_image(data, file.filename)
    except IP.ImageError as exc:
        raise HTTPException(status_code=400,
                            detail={"error": str(exc)}) from exc
    return data, img, file.filename


@app.post("/api/predict")
async def api_predict(file: UploadFile = File(...),
                      model_id: str = Form("fp32_baseline"),
                      rotation_angle: float = Form(0.0),
                      save_image: bool = Form(False)):
    _check_model(model_id)
    angle = _parse_angle(rotation_angle)
    data, img, filename = await _read_upload(file)

    try:
        result = predict(model_id, img, angle)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail={"error": str(exc)})
    except ModelLoadError as exc:
        raise HTTPException(status_code=500,
                            detail={"error": str(exc),
                                    "note": "model load/inference failure "
                                            "is surfaced, never hidden"})

    original_path = rotated_path = None
    if save_image:
        tmp = os.path.join(tempfile.gettempdir(),
                           f"wafer_{uuid.uuid4().hex}")
        os.makedirs(tmp, exist_ok=True)
        original_path = os.path.join(tmp, "original" +
                                     os.path.splitext(filename or ".png")[1])
        with open(original_path, "wb") as f:
            f.write(data)
        rotated = IP.rotate_image(img, angle)
        rotated_path = os.path.join(tmp, "rotated.png")
        rotated.save(rotated_path)

    rid = DB.save_inspection(result, image_name=filename,
                             file_size_bytes=len(data),
                             save_images=save_image,
                             original_path=original_path,
                             rotated_path=rotated_path)
    result["inspection_id"] = rid
    result["image_saved"] = bool(save_image)
    return result


@app.post("/api/compare")
async def api_compare(file: UploadFile = File(...),
                      model_ids: str = Form("fp32_baseline"),
                      rotation_angle: float = Form(0.0)):
    ids = [m.strip() for m in model_ids.split(",") if m.strip()]
    if not ids:
        raise HTTPException(status_code=422, detail="model_ids empty.")
    for mid in ids:
        _check_model(mid)
    angle = _parse_angle(rotation_angle)
    _, img, filename = await _read_upload(file)
    results = predict_multi(ids, img, angle)
    return {"image_name": filename, "rotation_angle_deg": angle,
            "results": results}


@app.post("/api/rotation-test")
async def api_rotation_test(file: UploadFile = File(...),
                            model_id: str = Form("fp32_baseline"),
                            angles: str = Form("0,90,180,270")):
    _check_model(model_id)
    try:
        angle_list = [float(a.strip()) for a in angles.split(",")
                      if a.strip()]
    except ValueError:
        raise HTTPException(status_code=422,
                            detail="angles must be comma-separated numbers")
    if not angle_list:
        raise HTTPException(status_code=422, detail="angles empty.")
    _, img, filename = await _read_upload(file)
    results = rotation_test(model_id, img, angle_list)
    consistent = len({r.get("predicted_class") for r in results
                      if "predicted_class" in r}) == 1
    return {"image_name": filename, "model_id": model_id,
            "note": "Measured results — rotation invariance is NOT "
                    "assumed. Model was trained with +/-180 deg rotation "
                    "augmentation (phase3 config).",
            "all_angles_same_prediction": consistent,
            "results": results}


@app.get("/api/history")
def api_history(class_filter: str | None = None, sort: str = "desc",
               limit: int = 500):
    return {"records": DB.list_inspections(class_filter, sort, limit),
            "classes": MR.CLASSES}


@app.get("/api/history/export.csv")
def api_history_csv():
    return PlainTextResponse(
        DB.export_csv(),
        media_type="text/csv",
        headers={"Content-Disposition":
                 "attachment; filename=wafer_inspections.csv"})


@app.get("/api/history/{inspection_id}")
def api_history_detail(inspection_id: int):
    rec = DB.get_inspection(inspection_id)
    if rec is None:
        raise HTTPException(status_code=404,
                            detail={"error": "inspection not found"})
    return rec


@app.delete("/api/history/all")
def api_history_delete_all():
    n = DB.delete_all()
    return {"deleted": n}


@app.delete("/api/history/{inspection_id}")
def api_history_delete(inspection_id: int):
    ok = DB.delete_inspection(inspection_id)
    if not ok:
        raise HTTPException(status_code=404,
                            detail={"error": "inspection not found"})
    return {"deleted": inspection_id}


@app.get("/api/statistics")
def api_statistics():
    return DB.statistics()


# ---- static frontend (mounted LAST so /api/* wins) ------------------------
# Optional user-saved images live under webapp/storage/ (gitignored);
# they are served read-only so the History detail view can show them.
os.makedirs(DB.STORAGE, exist_ok=True)
app.mount("/storage", StaticFiles(directory=DB.STORAGE), name="storage")
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True),
          name="frontend")


@app.exception_handler(Exception)
async def _unhandled(request, exc):
    return JSONResponse(status_code=500,
                        content={"error": f"Internal error: {exc}"})
