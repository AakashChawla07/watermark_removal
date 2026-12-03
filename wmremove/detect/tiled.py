"""Tiled / repeated watermark detector.

1. Autocorrelate the gradient magnitude to find the repeat period (lattice vectors v1, v2).
2. Shift the signed gradients by lattice translations and take the pixel-wise median: the
   repeated mark's gradients agree at every shift while the photo's content cancels out.
3. Threshold the magnitude of that median gradient -> watermark edges -> filled strokes."""
from __future__ import annotations

import cv2
import numpy as np

from ..config import Detection, DetectMode, DetectParams
from ..mask import remove_small
from .common import downscale, ellipse, signed_gradients, to_gray

MAX_SHIFTS = 14


def _autocorr(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Sum of the signed-gradient autocorrelations. Gradients are clipped so strong photo edges
    don't drown out a faint mark, and signed so that peaks are sharp only at exact repeats."""
    h, w = gx.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    clip = float(np.percentile(np.hypot(gx, gy), 97)) + 1e-6
    total = 0.0
    for g in (gx, gy):
        F = np.fft.rfft2(np.clip(g, -clip, clip) * win, s=(2 * h, 2 * w))  # zero-pad: linear corr.
        total = total + np.fft.irfft2(F * np.conj(F), s=(2 * h, 2 * w))
    ac = np.fft.fftshift(total)[h - h // 2: h + h // 2, w - w // 2: w + w // 2]
    return (ac / (ac.max() + 1e-9)).astype(np.float32)


def _find_lattice(gx: np.ndarray, gy: np.ndarray):
    """Return (v1, v2, strength, support), v as (dy, dx). A watermark grid repeats in two
    directions, so a lattice needs two non-collinear vectors, and the combinations of those
    vectors must also be peaks. A straight line in the photo only correlates along itself."""
    ac = _autocorr(gx, gy)
    ch, cw = ac.shape[0] // 2, ac.shape[1] // 2
    min_lag = max(16, int(0.05 * min(gx.shape)))
    yy, xx = np.mgrid[-ch:ac.shape[0] - ch, -cw:ac.shape[1] - cw]
    r = np.hypot(yy, xx)
    valid = (r >= min_lag) & (r <= 0.5 * min(gx.shape))
    detr = ac - cv2.GaussianBlur(ac, (0, 0), 3)  # keep only sharp peaks
    ref = detr[valid]
    floor = float(np.median(np.abs(ref - np.median(ref)))) * 1.4826 + 1e-9
    # half-plane only: the autocorrelation is symmetric
    half = (yy > 0) | ((yy == 0) & (xx > 0))
    peaks = (detr == cv2.dilate(detr, np.ones((5, 5), np.uint8))) & valid & half
    pys, pxs = np.nonzero(peaks)
    if pys.size == 0:
        return None, None, 0.0, 0.0
    vals = detr[pys, pxs] / floor
    order = np.argsort(vals)[::-1][:25]
    cands = [(int(pys[i] - ch), int(pxs[i] - cw), float(vals[i])) for i in order if vals[i] >= 6.0]

    # Short spurious peaks are common (lines in the photo, similar letters), so instead of trusting
    # the shortest peaks, try every pair and keep the one that best predicts the other peaks.
    dil = cv2.dilate(detr, np.ones((5, 5), np.uint8))
    max_r = 0.5 * min(gx.shape)
    best = (0.0, 0.0, None, None)  # (support, strength, v1, v2)
    for a in range(len(cands)):
        for b in range(a + 1, len(cands)):
            p, q = cands[a], cands[b]
            cross = abs(p[0] * q[1] - p[1] * q[0]) / (np.hypot(p[0], p[1]) * np.hypot(q[0], q[1]))
            if cross <= 0.35:
                continue
            need = 0.4 * min(p[2], q[2]) * floor
            hits = total = 0
            for i in range(-3, 4):
                for j in range(-3, 4):
                    dy, dx = i * p[0] + j * q[0], i * p[1] + j * q[1]
                    rr = np.hypot(dy, dx)
                    if (i, j) == (0, 0) or rr < min_lag or rr > max_r:
                        continue
                    y, x = dy + ch, dx + cw
                    if 0 <= y < ac.shape[0] and 0 <= x < ac.shape[1]:
                        total += 1
                        hits += dil[y, x] > need
            if total < 6:
                continue
            support, strength = hits / total, min(p[2], q[2])
            if (support, strength) > best[:2]:
                best = (support, strength, (p[0], p[1]), (q[0], q[1]))
    return best[2], best[3], best[1], best[0]


def _shift(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """out[y, x] = a[y + dy, x + dx], NaN outside."""
    h, w = a.shape
    out = np.full_like(a, np.nan)
    ys, ye = max(0, -dy), min(h, h - dy)
    xs, xe = max(0, -dx), min(w, w - dx)
    if ys < ye and xs < xe:
        out[ys:ye, xs:xe] = a[ys + dy:ye + dy, xs + dx:xe + dx]
    return out


def _lattice_shifts(v1, v2, shape):
    h, w = shape
    shifts = []
    rng = range(-4, 5)
    for i in rng:
        for j in (rng if v2 else [0]):
            dy = i * v1[0] + (j * v2[0] if v2 else 0)
            dx = i * v1[1] + (j * v2[1] if v2 else 0)
            if (dy, dx) != (0, 0) and abs(dy) < h * 0.8 and abs(dx) < w * 0.8:
                shifts.append((dy, dx))
    shifts.sort(key=lambda d: abs(d[0]) + abs(d[1]))
    return [(0, 0)] + shifts[:MAX_SHIFTS]


def consensus_gradient(gx: np.ndarray, gy: np.ndarray, shifts) -> np.ndarray:
    sx = np.stack([_shift(gx, dy, dx) for dy, dx in shifts])
    sy = np.stack([_shift(gy, dy, dx) for dy, dx in shifts])
    mx, my = np.nanmedian(sx, axis=0), np.nanmedian(sy, axis=0)
    return np.nan_to_num(np.hypot(mx, my))


def edges_to_mask(mag: np.ndarray, sens: float, k: int, min_area: int) -> np.ndarray:
    med = float(np.median(mag))
    mad = float(np.median(np.abs(mag - med))) * 1.4826 + 1e-6
    edge = ((mag - med) / mad > (8.0 - 6.0 * sens)).astype(np.uint8) * 255
    edge = remove_small(edge, min_area)
    # edges outline the strokes; closing fills each stroke between its two edges
    return cv2.morphologyEx(edge, cv2.MORPH_CLOSE, ellipse(k))


def detect_tiled(bgr: np.ndarray, params: DetectParams = DetectParams()) -> Detection:
    small, s = downscale(bgr)
    gray = to_gray(small)
    h, w = gray.shape
    gx, gy = signed_gradients(gray)
    v1, v2, strength, support = _find_lattice(gx, gy)
    empty = Detection(np.zeros(bgr.shape[:2], np.uint8), 0.0, DetectMode.TILED, "no repeating pattern")
    min_strength = 12.0 - 8.0 * params.sensitivity  # sens 0.5 -> 8 x noise floor
    if v1 is None or strength < min_strength or support < 0.6:
        return empty

    cons = consensus_gradient(gx, gy, _lattice_shifts(v1, v2, (h, w)))
    mask = edges_to_mask(cons, params.sensitivity, 5, max(8, int(params.min_area_frac * h * w)))
    frac = np.count_nonzero(mask) / mask.size
    if not 0.005 <= frac <= 0.7:  # a grid of marks covers a real share of the image, not all of it
        return empty

    conf = float(np.clip(0.3 + 0.5 * support + 0.2 * min(1.0, strength / (2 * min_strength)), 0, 1))
    if s != 1.0:
        mask = np.where(cv2.resize(mask, (bgr.shape[1], bgr.shape[0]),
                                   interpolation=cv2.INTER_LINEAR) > 64, 255, 0).astype(np.uint8)
    return Detection(mask, conf, DetectMode.TILED,
                     f"repeats every {abs(v1[1])}x{abs(v1[0])} / {abs(v2[1])}x{abs(v2[0])} px "
                     f"(at detection scale), covers {frac:.0%}")
