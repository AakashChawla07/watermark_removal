"""Corner logo/text detector: look for regions near the borders with an outlier density of
thin high-contrast strokes, compared with same-sized blocks elsewhere in the image."""
from __future__ import annotations

import cv2
import numpy as np

from ..config import Detection, DetectMode, DetectParams
from ..mask import remove_small
from .common import downscale, ellipse, robust_z, stroke_response, to_gray

RW, RH = 0.30, 0.18  # corner region size as a fraction of width/height


def _regions(w, h):
    rw, rh = int(w * RW), int(h * RH)
    cx = (w - rw) // 2
    return {
        "top-left": (0, 0, rw, rh), "top-right": (w - rw, 0, w, rh),
        "bottom-left": (0, h - rh, rw, h), "bottom-right": (w - rw, h - rh, w, h),
        "bottom-center": (cx, h - rh, cx + rw, h), "top-center": (cx, 0, cx + rw, rh),
    }


def _stroke_map(gray, sens):
    h, w = gray.shape
    k = max(7, min(h, w) // 45)
    white, black = stroke_response(gray, k)
    resp = np.maximum(white, black)
    z = robust_z(resp)
    zt = 9.0 - 6.0 * sens  # sens 0.5 -> z > 6
    return (z > zt).astype(np.uint8) * 255, resp, k


def detect_corner(bgr: np.ndarray, params: DetectParams = DetectParams()) -> Detection:
    small, s = downscale(bgr)
    gray = to_gray(small)
    h, w = gray.shape
    strokes, resp, k = _stroke_map(gray, params.sensitivity)

    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 40, 120)
    min_cross = 9 - 6 * params.sensitivity  # sens 0.5 -> >= 6 stroke crossings along the line
    mask = np.zeros_like(strokes)
    found, best = [], 0.0
    for name, (x0, y0, x1, y1) in _regions(w, h).items():
        reg = strokes[y0:y1, x0:x1]
        ereg = edges[y0:y1, x0:x1]
        # join letters of a word/line into one blob
        line_k = cv2.getStructuringElement(cv2.MORPH_RECT, (k | 1, max(3, k // 3) | 1))
        # opening first strips thin lines/edges of the photo that would otherwise glue onto the text
        core = cv2.morphologyEx(reg, cv2.MORPH_OPEN, ellipse(5))
        groups = cv2.morphologyEx(core, cv2.MORPH_CLOSE, line_k)
        n, lab, st, _ = cv2.connectedComponentsWithStats(groups, connectivity=8)
        for i in range(1, n):
            gx, gy, gw, gh, area = st[i]
            fill = area / max(1, gw * gh)
            # a text line: wide, moderately tall, solid after closing (rejects thin/diagonal lines)
            if not (gw >= 2 * gh and max(8, 0.012 * h) <= gh <= 0.12 * h and fill >= 0.35):
                continue
            inner = ereg[gy:gy + gh, gx:gx + gw] & np.where(lab[gy:gy + gh, gx:gx + gw] == i, 255, 0).astype(np.uint8)
            edens = np.count_nonzero(inner) / max(1, area)
            # count edge crossings along a few horizontal scanlines (letters => many)
            rows = inner[[gh // 3, gh // 2, 2 * gh // 3]] > 0
            cross = np.median([np.count_nonzero(np.diff(r.astype(np.int8)) == 1) for r in rows])
            if edens < 0.08 or cross < min_cross:
                continue
            found.append(name)
            best = max(best, cross)
            # final mask: original strokes near the detected line (keeps thin serifs/outlines)
            near = cv2.dilate(np.where(lab == i, 255, 0).astype(np.uint8), ellipse(5))
            mask[y0:y1, x0:x1] |= (reg & near) | np.where(lab == i, 255, 0).astype(np.uint8)
    found = sorted(set(found))

    if found:
        mask = cv2.dilate(mask, ellipse(3))
    conf = float(np.clip(0.4 + 0.05 * (best - min_cross), 0, 1)) if found else 0.0
    if s != 1.0:
        mask = np.where(cv2.resize(mask, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR) > 64, 255, 0).astype(np.uint8)
    notes = f"marks in: {', '.join(found)}" if found else "no corner mark found"
    return Detection(mask, conf, DetectMode.CORNER, notes)
