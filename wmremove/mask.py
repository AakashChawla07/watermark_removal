"""Mask utilities."""
from __future__ import annotations

import cv2
import numpy as np


def binarize(m: np.ndarray, thresh: int = 127) -> np.ndarray:
    return np.where(m > thresh, 255, 0).astype(np.uint8)


def empty_like(bgr: np.ndarray) -> np.ndarray:
    return np.zeros(bgr.shape[:2], np.uint8)


def combine(base: np.ndarray, add: np.ndarray | None = None,
            subtract: np.ndarray | None = None) -> np.ndarray:
    """(base OR add) AND NOT subtract."""
    out = binarize(base).copy()
    if add is not None:
        out = cv2.bitwise_or(out, binarize(add))
    if subtract is not None:
        out[binarize(subtract) > 0] = 0
    return out


def dilate(mask: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return mask.copy()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask, k)


def rescale(mask: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    h, w = shape[:2]
    if mask.shape[:2] == (h, w):
        return mask.copy()
    interp = cv2.INTER_NEAREST if (w > mask.shape[1]) else cv2.INTER_AREA
    return binarize(cv2.resize(mask, (w, h), interpolation=interp))


def overlay(bgr: np.ndarray, mask: np.ndarray, color=(0, 0, 255), alpha: float = 0.45) -> np.ndarray:
    out = bgr.copy()
    sel = mask > 0
    if sel.any():
        tint = np.empty_like(bgr)
        tint[:] = color
        out[sel] = cv2.addWeighted(bgr, 1 - alpha, tint, alpha, 0)[sel]
    return out


def remove_small(mask: np.ndarray, min_area: int) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binarize(mask), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return np.where(keep[lab], 255, 0).astype(np.uint8)


def components(mask: np.ndarray, pad: int) -> list[tuple[int, int, int, int]]:
    """Padded bounding boxes (x0, y0, x1, y1) of mask regions, overlapping boxes merged."""
    h, w = mask.shape[:2]
    n, _, stats, _ = cv2.connectedComponentsWithStats(binarize(mask), connectivity=8)
    boxes = []
    for i in range(1, n):
        x, y, bw, bh = stats[i, :4]
        boxes.append([max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad)])
    merged = True
    while merged:
        merged = False
        out: list[list[int]] = []
        for b in boxes:
            for o in out:
                if b[0] < o[2] and o[0] < b[2] and b[1] < o[3] and o[1] < b[3]:
                    o[0], o[1] = min(o[0], b[0]), min(o[1], b[1])
                    o[2], o[3] = max(o[2], b[2]), max(o[3], b[3])
                    merged = True
                    break
            else:
                out.append(b)
        boxes = out
    return [tuple(b) for b in boxes]


def coverage(mask: np.ndarray) -> float:
    return float(np.count_nonzero(mask)) / mask.size
