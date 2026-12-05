"""Multi-image watermark estimation, after Dekel et al. (2017), "On the Effectiveness of
Visible Watermarks". Across different photos the content's gradients cancel in a median, while
those of an identical watermark remain. Blending I = a*W + (1-a)*J can then be fitted."""
from __future__ import annotations

import cv2
import numpy as np

from ..config import DetectParams, WatermarkModel
from ..mask import dilate, remove_small
from .common import ellipse, fill_holes, signed_gradients, to_gray
from .tiled import edges_to_mask

MIN_IMAGES = 3
MAX_SAMPLES = 20  # more adds little accuracy and costs a lot of memory


def _shared_mask(images: list[np.ndarray], params: DetectParams) -> np.ndarray:
    grads = [signed_gradients(to_gray(im)) for im in images]
    mx = np.median(np.stack([g[0] for g in grads]), axis=0)
    my = np.median(np.stack([g[1] for g in grads]), axis=0)
    h, w = images[0].shape[:2]
    k = max(5, min(h, w) // 50)  # must span a stroke, so that its two edges join up
    mask = edges_to_mask(np.hypot(mx, my), params.sensitivity, k,
                         max(8, int(params.min_area_frac * h * w)))
    return remove_small(mask, max(8, int(params.min_area_frac * h * w)))


def _fit_alpha(images: list[np.ndarray], mask: np.ndarray):
    """Return (alpha, color), or (None, None) if the blending model doesn't fit."""
    grown = dilate(mask, 2)
    backgrounds = [cv2.inpaint(im, grown, 5, cv2.INPAINT_TELEA) for im in images]
    sel = mask > 0
    core = cv2.erode(mask, ellipse(3)) > 0  # away from anti-aliased edges alpha is about constant
    if core.sum() < 50:
        core = sel

    # Global fit per channel on the stroke cores: I = c + (1 - a) * J, with c = a * W
    I_core = np.concatenate([im[core] for im in images]).astype(np.float64)
    J_core = np.concatenate([b[core] for b in backgrounds]).astype(np.float64)
    color = np.zeros(3, np.float32)
    alphas = []
    for ch in range(3):
        slope, icpt = np.polyfit(J_core[:, ch], I_core[:, ch], 1)
        a = float(np.clip(1.0 - slope, 1e-3, 1.0))
        alphas.append(a)
        color[ch] = np.clip(icpt / a, 0, 255)
    if np.median(alphas) < 0.03:
        return None, None

    # With the color fixed, each pixel's alpha is a projection of (I-J) onto (W-J).
    num = np.zeros(mask.shape, np.float64)
    den = np.zeros(mask.shape, np.float64)
    for im, bg in zip(images, backgrounds):
        J = bg.astype(np.float64)
        d = color.astype(np.float64) - J
        num += ((im.astype(np.float64) - J) * d).sum(axis=2)
        den += (d * d).sum(axis=2)
    alpha = np.clip(num / np.maximum(den, 1e-6), 0, 1).astype(np.float32)
    alpha = cv2.medianBlur(alpha, 3)
    alpha[~sel] = 0
    return alpha, color


def detect_shared(images: list[np.ndarray], params: DetectParams | None = None) -> WatermarkModel:
    """Estimate one watermark shared by same-sized images. Alpha is None if the fit fails."""
    params = params or DetectParams()
    if len(images) < MIN_IMAGES:
        raise ValueError(f"shared mode needs at least {MIN_IMAGES} images, got {len(images)}")
    if len({im.shape[:2] for im in images}) != 1:
        raise ValueError("shared mode needs images of the same size")
    step = max(1, len(images) // MAX_SAMPLES)
    sample = images[::step][:MAX_SAMPLES]

    mask = _shared_mask(sample, params)
    if not mask.any():
        return WatermarkModel(mask)
    alpha, color = _fit_alpha(sample, mask)
    mask = dilate(mask, params.dilate_px)
    if alpha is None:
        return WatermarkModel(mask)
    return WatermarkModel(mask, alpha, np.broadcast_to(color, (*mask.shape, 3)).copy())
