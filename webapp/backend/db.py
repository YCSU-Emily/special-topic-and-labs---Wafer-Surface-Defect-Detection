"""db.py — SQLite persistence for inspection history.

Storage layout (all under webapp/storage/, gitignored):
    inspections.db            — metadata for every successful inspection
    uploads/<id>/             — ONLY when the user explicitly opts in
                                (save_image=True); never by default
                                (privacy rule: original wafer photos are
                                not stored permanently unless the user
                                explicitly asks).
"""
import csv
import io
import json
import os
import shutil
import sqlite3
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))      # webapp/backend
WEBAPP = os.path.abspath(os.path.join(HERE, ".."))     # webapp/
STORAGE = os.path.join(WEBAPP, "storage")
UPLOADS = os.path.join(STORAGE, "uploads")
DB_PATH = os.path.join(STORAGE, "inspections.db")

_LOCK = threading.Lock()

_SCHEMA = """
CREATE TABLE IF NOT EXISTS inspections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    image_name TEXT,
    model_id TEXT NOT NULL,
    model_name TEXT,
    predicted_class TEXT NOT NULL,
    class_index INTEGER,
    confidence REAL,
    inference_time_ms REAL,
    rotation_angle REAL,
    device TEXT,
    input_tensor_dtype TEXT,
    input_resolution TEXT,
    image_width INTEGER,
    image_height INTEGER,
    rotated_width INTEGER,
    rotated_height INTEGER,
    file_size_bytes INTEGER,
    probabilities_json TEXT,
    image_saved INTEGER DEFAULT 0,
    images_json TEXT
);
"""


def _connect():
    os.makedirs(STORAGE, exist_ok=True)
    os.makedirs(UPLOADS, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _LOCK:
        conn = _connect()
        conn.execute(_SCHEMA)
        conn.commit()
        conn.close()


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


# Column list + programmatically generated placeholders (20 columns) —
# hand-counted "?" strings previously mismatched (21 values for 20 cols).
_COLS = ("timestamp, image_name, model_id, model_name, predicted_class,"
         " class_index, confidence, inference_time_ms, rotation_angle,"
         " device, input_tensor_dtype, input_resolution, image_width,"
         " image_height, rotated_width, rotated_height, file_size_bytes,"
         " probabilities_json, image_saved, images_json")
_N_COLS = len(_COLS.split(","))
_INSERT = (f"INSERT INTO inspections ({_COLS}) VALUES "
           f"({','.join(['?'] * _N_COLS)})")


def _values_tuple(result, image_name, file_size_bytes, image_saved,
                   images_json):
    return (_now(), image_name, result["model_id"],
            result.get("model_name"), result["predicted_class"],
            result["class_index"], result["confidence"],
            result["inference_time_ms"], result["rotation_angle_deg"],
            result.get("device"), result.get("input_tensor_dtype"),
            result.get("input_resolution"),
            result["image_before_rotation"]["width"],
            result["image_before_rotation"]["height"],
            result["image_after_rotation"]["width"],
            result["image_after_rotation"]["height"],
            file_size_bytes,
            json.dumps(result["probabilities"], ensure_ascii=False),
            image_saved, images_json)


def _copy(src: str, dst: str) -> None:
    shutil.copyfile(src, dst)


def _row_to_dict(row: dict) -> dict:
    """Row -> API dict: parse stored JSON columns into plain objects."""
    d = dict(row)
    pj = d.pop("probabilities_json", None)
    ij = d.pop("images_json", None)
    try:
        d["probabilities"] = json.loads(pj) if pj else {}
    except (ValueError, TypeError):
        d["probabilities"] = {}
    try:
        d["images"] = json.loads(ij) if ij else {}
    except (ValueError, TypeError):
        d["images"] = {}
    return d


def list_inspections(class_filter: str | None = None, sort: str = "desc",
                     limit: int = 500) -> list:
    """Newest-first list (sort='asc' flips). Optional predicted-class
    filter. Used by GET /api/history and export_csv()."""
    q = "SELECT * FROM inspections"
    params: list = []
    if class_filter:
        q += " WHERE predicted_class=?"
        params.append(class_filter)
    q += " ORDER BY id " + ("ASC" if str(sort).lower() == "asc" else "DESC")
    q += " LIMIT ?"
    params.append(int(limit))
    with _LOCK:
        conn = _connect()
        rows = [_row_to_dict(dict(r))
                for r in conn.execute(q, params).fetchall()]
        conn.close()
    return rows


def save_inspection(result: dict, image_name: str | None = None,
                     file_size_bytes: int | None = None,
                     save_images: bool = False,
                     original_path: str | None = None,
                     rotated_path: str | None = None) -> int:
    """Insert one inspection record. Returns the new row id.
    Image files are written ONLY when save_images=True (explicit opt-in)."""
    if save_images:
        os.makedirs(UPLOADS, exist_ok=True)
        # id is assigned after insert; two-step write for image paths
        with _LOCK:
            conn = _connect()
            cur = conn.execute(
                _INSERT,
                _values_tuple(result, image_name, file_size_bytes, 1, None))
            rid = int(cur.lastrowid)
            conn.commit()
            conn.close()
        d = os.path.join(UPLOADS, str(rid))
        os.makedirs(d, exist_ok=True)
        paths = {}
        if original_path and os.path.exists(original_path):
            dst = os.path.join(d, "original" +
                               os.path.splitext(original_path)[1])
            _copy(original_path, dst)
            paths["original"] = os.path.relpath(dst, WEBAPP)
        if rotated_path and os.path.exists(rotated_path):
            dst = os.path.join(d, "rotated.png")
            _copy(rotated_path, dst)
            paths["rotated"] = os.path.relpath(dst, WEBAPP)
        with _LOCK:
            conn = _connect()
            conn.execute("UPDATE inspections SET images_json=? WHERE id=?",
                         (json.dumps(paths), rid))
            conn.commit()
            conn.close()
        return rid
    with _LOCK:
        conn = _connect()
        cur = conn.execute(
            _INSERT,
            _values_tuple(result, image_name, file_size_bytes, 0, None))
        rid = int(cur.lastrowid)
        conn.commit()
        conn.close()
        return rid


def get_inspection(inspection_id: int):
    with _LOCK:
        conn = _connect()
        row = conn.execute("SELECT * FROM inspections WHERE id=?",
                           (inspection_id,)).fetchone()
        conn.close()
    return _row_to_dict(dict(row)) if row else None


def delete_inspection(inspection_id: int) -> bool:
    with _LOCK:
        conn = _connect()
        cur = conn.execute("DELETE FROM inspections WHERE id=?",
                           (inspection_id,))
        conn.commit()
        conn.close()
    return cur.rowcount > 0


def delete_all() -> int:
    with _LOCK:
        conn = _connect()
        cur = conn.execute("DELETE FROM inspections")
        n = cur.rowcount
        conn.commit()
        conn.close()
    return n


def statistics() -> dict:
    with _LOCK:
        conn = _connect()
        total = conn.execute("SELECT COUNT(*) c FROM inspections").fetchone()
        normal = conn.execute(
            "SELECT COUNT(*) c FROM inspections WHERE predicted_class='Normal'"
        ).fetchone()
        last = conn.execute(
            "SELECT timestamp FROM inspections ORDER BY id DESC LIMIT 1"
        ).fetchone()
        recent = [dict(r) for r in conn.execute(
            "SELECT id, timestamp, image_name, model_id, model_name,"
            " predicted_class, confidence, inference_time_ms,"
            " rotation_angle, image_saved FROM inspections"
            " ORDER BY id DESC LIMIT 5").fetchall()]
        conn.close()
    return {"total_inspections": total["c"],
            "normal_wafers": normal["c"],
            "defective_wafers": total["c"] - normal["c"],
            "last_inspection_time": last["timestamp"] if last else None,
            "recent_inspections": recent}


def export_csv() -> str:
    rows = list_inspections(sort="asc", limit=100000)
    buf = io.StringIO()
    if not rows:
        return "id,timestamp,image_name,model_id,model_name," \
               "predicted_class,confidence,inference_time_ms," \
               "rotation_angle,device\n"
    cols = ["id", "timestamp", "image_name", "model_id", "model_name",
            "predicted_class", "class_index", "confidence",
            "inference_time_ms", "rotation_angle", "device",
            "input_tensor_dtype", "input_resolution", "image_width",
            "image_height", "rotated_width", "rotated_height",
            "file_size_bytes", "image_saved"]
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    return buf.getvalue()
