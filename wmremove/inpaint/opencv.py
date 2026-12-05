"""OpenCV inpainting (Telea / Navier-Stokes), run on padded crops around each mask region."""
from __future__ import annotations

import cv2
import numpy as np

from ..mask import binarize, components

_FLAGS = {"telea": cv2.INPAINT_TELEA, "ns": cv2.INPAINT_NS}


def inpaint(bgr: np.ndarray, mask: np.ndarray, method: str = "telea", radius: int = 5,
            progress=None) -> np.ndarray:
    mask = binarize(mask)
    out = bgr.copy()
    boxes = components(mask, pad=max(8, 3 * radius))
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        crop_m = mask[y0:y1, x0:x1]
        res = cv2.inpaint(bgr[y0:y1, x0:x1], crop_m, radius, _FLAGS[method])
        sel = crop_m > 0
        out[y0:y1, x0:x1][sel] = res[sel]
        if progress:
            progress(i + 1, len(boxes))
    return out
