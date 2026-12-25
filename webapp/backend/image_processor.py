"""image_processor.py — REAL image rotation + model preprocessing.

Rotation is applied to the actual pixel data with PIL (never a CSS-only
trick): the rotated image is what gets fed to the model. The original
image is never mutated — rotation operates on a copy, so repeated
rotations never compound quality loss on the source.

Preprocessing mirrors the EXACT training/evaluation pipeline of the
research code (src/common.py get_transforms(False)):
    RGB -> Resize((224, 224)) -> ToTensor     (NO normalization)
Nothing else is added or changed.

Rotation conventions
--------------------
* Angle is degrees, counter-clockwise positive (PIL convention).
* Multiples of 90 are exact (no interpolation loss beyond resampling
  of pixel grid; 90/180/270 use expand=True so nothing is cropped).
* Arbitrary angles: expand=True keeps the whole wafer inside the
  canvas (no cropping); corners are filled black (0,0,0). This is a
  documented limitation — the model was trained with ±180° rotation
  augmentation + contrast jitter, so moderate angles are expected to
  be handled, but every angle's actual result is measured, never
  assumed (see /api/rotation-test).
"""
import io

from PIL import Image, UnidentifiedImageError
import torchvision.transforms as T

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg"}
MAX_BYTES = 25 * 1024 * 1024          # 25 MB upload cap

# Eval preprocessing EXACTLY as the research code (no normalization).
PREPROCESS = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
])

BLACK = (0, 0, 0)


class ImageError(ValueError):
    """Raised for invalid / unsupported uploads."""


def load_image(data: bytes, filename: str | None = None) -> Image.Image:
    """Validate + decode an uploaded image. Raises ImageError."""
    if not data:
        raise ImageError("Empty file.")
    if len(data) > MAX_BYTES:
        raise ImageError(f"File too large (>{MAX_BYTES // (1024*1024)} MB).")
    if filename:
        ext = ("." + filename.rsplit(".", 1)[-1].lower()) \
            if "." in filename else ""
        if ext and ext not in ALLOWED_EXTENSIONS:
            raise ImageError(
                f"Unsupported file type '{ext}'. Allowed: PNG, JPG, JPEG.")
    try:
        img = Image.open(io.BytesIO(data))
        img.verify()                      # raises on corrupt data
        img = Image.open(io.BytesIO(data))  # re-open after verify
        return img.convert("RGB")
    except ImageError:
        raise
    except Exception as exc:
        raise ImageError(f"Cannot decode image: {exc}") from exc


def rotate_image(img: Image.Image, angle_deg: float) -> Image.Image:
    """Rotate a COPY of the image by angle_deg (CCW-positive degrees).

    expand=True so the full wafer stays inside the canvas (no cropping);
    arbitrary angles get a black background fill (documented limitation).
    """
    angle = float(angle_deg) % 360.0
    if angle == 0.0:
        return img.copy()
    # Multiples of 90: exact quarter/half turns (resample irrelevant but
    # kept explicit). Arbitrary angles: bicubic + black fill.
    return img.rotate(angle, resample=Image.Resampling.BICUBIC,
                      expand=True, fillcolor=BLACK)


def preprocess(img: Image.Image, dtype=None):
    """Research pipeline: Resize((224,224)) + ToTensor, no normalization.
    If dtype is given (weight-cast variants), cast the tensor to it —
    mirroring P3 cast_inputs=True semantics."""
    x = PREPROCESS(img)
    if dtype is not None:
        x = x.to(dtype)
    return x


def image_info(img: Image.Image) -> dict:
    return {"width": img.width, "height": img.height,
            "mode": img.mode, "format": img.format}
