"""Undo alpha blending I = a*W + (1-a)*J  =>  J = (I - a*W) / (1 - a)."""
from __future__ import annotations

import numpy as np

from ..config import WatermarkModel
from ..mask import binarize, dilate
from .opencv import inpaint as cv_inpaint

ALPHA_MAX = 0.85  # above this the background is too far gone to recover; inpaint instead


def reverse(bgr: np.ndarray, wm: WatermarkModel, radius: int = 5) -> np.ndarray:
    a = wm.alpha.astype(np.float32)[..., None]
    I = bgr.astype(np.float32)
    J = (I - a * wm.color) / np.maximum(1.0 - a, 1e-3)
    sel = binarize(wm.mask) > 0
    out = bgr.copy()
    out[sel] = np.clip(J, 0, 255).round().astype(np.uint8)[sel]
    opaque = np.where((wm.alpha >= ALPHA_MAX) & sel, 255, 0).astype(np.uint8)
    if opaque.any():
        out = cv_inpaint(out, dilate(opaque, 1), "telea", radius)
    return out
