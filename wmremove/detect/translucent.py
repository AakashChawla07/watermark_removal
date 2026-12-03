"""Translucent / centered watermark detector.

A semi-transparent mark shifts brightness by a near-constant amount along strokes that are
thinner than the letters' spacing. Top-hat filtering isolates such strokes; we then keep the
dominant coherent cluster (the watermark) and drop scattered natural highlights."""
from __future__ import annotations

import cv2
import numpy as np

from ..config import Detection, DetectMode, DetectParams
from ..mask import remove_small
from .common import downscale, ellipse, robust_z


def _candidates(resp: np.ndarray, sens: float, min_area: int) -> np.ndarray:
    z = robust_z(resp)
    cand = (z > (7.0 - 5.0 * sens)).astype(np.uint8) * 255  # sens 0.5 -> z > 4.5
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, ellipse(3))  # drop 1-2 px edges/noise
    return remove_small(cand, min_area)


def _best_cluster(cand: np.ndarray, k: int):
    """Largest stroke cluster (by stroke area), favouring the image centre."""
    h, w = cand.shape
    clusters = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, ellipse(k))
    n, lab, st, cen = cv2.connectedComponentsWithStats(clusters, connectivity=8)
    if n <= 1:
        return None, 0.0, 0.0
    total = max(1, np.count_nonzero(cand))
    best, best_score, best_share = None, 0.0, 0.0
    for i in range(1, n):
        share = np.count_nonzero(cand[lab == i]) / total
        dx = abs(cen[i][0] - w / 2) / (w / 2)
        dy = abs(cen[i][1] - h / 2) / (h / 2)
        centrality = 1.0 - 0.5 * min(1.0, max(dx, dy))
        score = share * centrality
        if score > best_score:
            best, best_score, best_share = i, score, share
    return (lab == best), best_score, best_share


def detect_translucent(bgr: np.ndarray, params: DetectParams = DetectParams()) -> Detection:
    small, s = downscale(bgr)
    L = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[..., 0]
    h, w = L.shape
    k = max(15, min(h, w) // 20)
    min_area = max(12, int(params.min_area_frac * h * w))
    # Alpha-normalised responses: blending toward white raises a pixel by a*(255-bg), toward
    # black lowers it by a*bg. Dividing by the headroom makes a constant-alpha mark uniform
    # regardless of the background behind it.
    g = cv2.GaussianBlur(L, (3, 3), 0).astype(np.float32)
    ker = ellipse(k)
    opened = cv2.morphologyEx(g, cv2.MORPH_OPEN, ker)
    closed = cv2.morphologyEx(g, cv2.MORPH_CLOSE, ker)
    white = (g - opened) / (255.0 - opened + 20.0)
    black = (closed - g) / (closed + 20.0)

    best = None
    for polarity, resp in (("light", white), ("dark", black)):
        cand = _candidates(resp, params.sensitivity, min_area)
        if not cand.any():
            continue
        region, score, share = _best_cluster(cand, k)
        if region is None:
            continue
        strokes = np.where(region, cand, 0).astype(np.uint8)
        frac = np.count_nonzero(strokes) / (h * w)
        # A real mark is several letter/logo parts (many components) sharing one alpha (low
        # variation of the normalised response); natural highlights are few and inconsistent.
        vals = resp[strokes > 0]
        vcv = float(np.std(vals) / (np.mean(vals) + 1e-6))
        parts = cv2.connectedComponents(strokes)[0] - 1
        conf = float(np.clip(0.25 * min(1.0, (parts - 2) / 5) + 0.35 * share
                             + 0.4 * (1.0 - min(1.0, vcv / 0.5)), 0, 1))
        if frac < 0.001 or frac > 0.35:
            conf *= 0.3
        if best is None or conf > best[0]:
            best = (conf, strokes, polarity, frac)

    if best is None:
        return Detection(np.zeros(bgr.shape[:2], np.uint8), 0.0, DetectMode.TRANSLUCENT,
                         "no translucent mark found")
    conf, strokes, polarity, frac = best
    # fill tiny gaps inside strokes so anti-aliased edges are covered
    strokes = cv2.morphologyEx(strokes, cv2.MORPH_CLOSE, ellipse(3))
    strokes = cv2.dilate(strokes, ellipse(3))
    if s != 1.0:
        strokes = np.where(cv2.resize(strokes, (bgr.shape[1], bgr.shape[0]),
                                      interpolation=cv2.INTER_LINEAR) > 64, 255, 0).astype(np.uint8)
    return Detection(strokes, conf, DetectMode.TRANSLUCENT,
                     f"{polarity} mark covering {frac:.1%} of the image")
