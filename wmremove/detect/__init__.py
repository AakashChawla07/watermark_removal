"""Detection entry point: single-image dispatch and the Auto strategy."""
from __future__ import annotations

import numpy as np

from ..config import Detection, DetectMode, DetectParams, WatermarkModel
from ..mask import dilate
from .corner import detect_corner
from .multi import detect_shared
from .tiled import detect_tiled
from .translucent import detect_translucent

__all__ = ["detect", "detect_shared"]

TILED_WINS = 0.6  # a confident grid explains the whole image, so nothing else is needed


def _auto(bgr: np.ndarray, params: DetectParams) -> Detection:
    tiled = detect_tiled(bgr, params)
    if tiled.confidence >= TILED_WINS:
        return tiled

    # Below this confidence a detector's result is more likely a photo detail than a watermark.
    tau = 0.55 - 0.3 * (params.sensitivity - 0.5)
    hits = [d for d in (detect_corner(bgr, params), detect_translucent(bgr, params))
            if d.confidence >= tau]
    if not hits:
        return Detection(np.zeros(bgr.shape[:2], np.uint8), 0.0, DetectMode.AUTO,
                         "nothing found automatically: raise sensitivity or mark it by hand")
    mask = hits[0].mask.copy()
    for d in hits[1:]:
        mask |= d.mask
    notes = "; ".join(f"{d.mode.value}: {d.notes}" for d in hits)
    return Detection(mask, max(d.confidence for d in hits), DetectMode.AUTO, notes)


def detect(bgr: np.ndarray, mode: DetectMode | str = DetectMode.AUTO,
           params: DetectParams | None = None) -> Detection:
    """Find a watermark in one image. The mask is grown by params.dilate_px."""
    params = params or DetectParams()
    mode = DetectMode(mode)
    if mode == DetectMode.AUTO:
        det = _auto(bgr, params)
    else:
        det = {DetectMode.CORNER: detect_corner, DetectMode.TRANSLUCENT: detect_translucent,
               DetectMode.TILED: detect_tiled}[mode](bgr, params)
    det.mask = dilate(det.mask, params.dilate_px)
    return det
