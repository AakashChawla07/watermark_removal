"""Image and mask loading/saving. Alpha channels are split off on load and restored on save."""
from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from .config import MAX_SIDE

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def load_image(src: str | Path | bytes) -> tuple[np.ndarray, np.ndarray | None]:
    """Return (bgr, alpha). EXIF orientation is applied. alpha is None if the image is opaque."""
    try:
        img = Image.open(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src)
        img = ImageOps.exif_transpose(img)
    except Exception as e:  # PIL raises many types
        raise ValueError(f"cannot read image: {e}") from e

    alpha = None
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = np.asarray(img.convert("RGBA"))
        if rgba[..., 3].min() < 255:
            alpha = rgba[..., 3].copy()
        rgb = rgba[..., :3]
    else:
        rgb = np.asarray(img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), alpha


def encode_image(bgr: np.ndarray, alpha: np.ndarray | None = None, fmt: str = "png") -> bytes:
    fmt = fmt.lower().lstrip(".")
    fmt = {"jpg": "jpeg", "tif": "tiff"}.get(fmt, fmt)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if alpha is not None and fmt in ("png", "webp", "tiff"):
        img = Image.fromarray(np.dstack([rgb, alpha]))
    else:
        img = Image.fromarray(rgb)
    buf = io.BytesIO()
    kw = {"quality": 95} if fmt in ("jpeg", "webp") else {}
    img.save(buf, format=fmt.upper(), **kw)
    return buf.getvalue()


def save_image(path: str | Path, bgr: np.ndarray, alpha: np.ndarray | None = None,
               fmt: str | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode_image(bgr, alpha, fmt or path.suffix or "png"))


def check_size(bgr: np.ndarray, max_side: int = MAX_SIDE) -> tuple[bool, float]:
    """(ok, scale) where scale shrinks the image to fit max_side (1.0 if ok)."""
    side = max(bgr.shape[:2])
    return side <= max_side, min(1.0, max_side / side)


def resize_to_max(bgr: np.ndarray, alpha: np.ndarray | None, max_side: int = MAX_SIDE):
    ok, s = check_size(bgr, max_side)
    if ok:
        return bgr, alpha
    size = (round(bgr.shape[1] * s), round(bgr.shape[0] * s))
    bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
    if alpha is not None:
        alpha = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
    return bgr, alpha


def load_mask(src: str | Path | bytes, shape: tuple[int, int] | None = None) -> np.ndarray:
    """Load a mask (any image; nonzero/bright = watermark). Rescaled to `shape` (h, w) if given."""
    img = Image.open(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src)
    if img.mode in ("RGBA", "LA"):
        a = np.asarray(img.convert("RGBA"))
        g = np.where(a[..., 3] > 0, np.asarray(img.convert("L")), 0)
    else:
        g = np.asarray(img.convert("L"))
    mask = np.where(g > 127, 255, 0).astype(np.uint8)
    if shape is not None and mask.shape != tuple(shape[:2]):
        from .mask import rescale
        mask = rescale(mask, shape)
    return mask


def save_mask(path: str | Path, mask: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", mask)
    if not ok:
        raise ValueError("failed to encode mask")
    path.write_bytes(buf.tobytes())


def iter_images(folder: Path):
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            yield p
