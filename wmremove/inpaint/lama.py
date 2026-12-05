"""LaMa inpainting via onnxruntime. The model works at a fixed 512x512, so it runs on crops and
memory stays at roughly one 512^2 inference regardless of image size."""
from __future__ import annotations

import cv2
import numpy as np

from ..mask import binarize

SIZE = 512
GRID_OVERLAP = 64
SOLID_SIDE = 384  # regions longer than this, and at least this filled, count as solid
SOLID_FILL = 0.4


def _run(session, rgb_crop: np.ndarray, mask_crop: np.ndarray) -> np.ndarray:
    """rgb uint8 hxwx3, mask uint8 hxw -> rgb uint8 hxwx3 (same size)."""
    h, w = mask_crop.shape
    img = cv2.resize(rgb_crop, (SIZE, SIZE), interpolation=cv2.INTER_AREA if max(h, w) > SIZE else cv2.INTER_CUBIC)
    m = cv2.resize(mask_crop, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
    # grow slightly so resampling never leaves a ring of watermark pixels outside the model's mask
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    feeds = {
        session.get_inputs()[0].name: (img.transpose(2, 0, 1)[None].astype(np.float32) / 255.0),
        session.get_inputs()[1].name: (m[None, None] > 0).astype(np.float32),
    }
    out = session.run(None, feeds)[0][0].transpose(1, 2, 0)
    if out.max() <= 1.5:  # some exports emit 0..1
        out = out * 255.0
    out = np.clip(out, 0, 255).astype(np.uint8)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA if max(h, w) < SIZE else cv2.INTER_CUBIC)


def _context_box(box, shape):
    """Expand a region by half its size on the long side, as square as the image allows."""
    H, W = shape[:2]
    x0, y0, x1, y1 = box
    side = int(max(x1 - x0, y1 - y0) * 1.5)
    sw, sh = min(side, W), min(side, H)
    sx = int(np.clip((x0 + x1) // 2 - sw // 2, 0, W - sw))
    sy = int(np.clip((y0 + y1) // 2 - sh // 2, 0, H - sh))
    return sx, sy, sx + sw, sy + sh


def _solid_regions(mask):
    """Regions too big and solid for a 512 tile: a tile inside one has nothing to work from."""
    out = []
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if max(w, h) > SOLID_SIDE and area / (w * h) >= SOLID_FILL:
            out.append(((x, y, x + w, y + h), lab == i))
    return out


def _grid(shape, mask):
    H, W = shape[:2]
    step = SIZE - GRID_OVERLAP

    def starts(n):
        if n <= SIZE:
            return [0]
        s = list(range(0, n - SIZE, step)) + [n - SIZE]
        return sorted(set(s))

    return [(x, y, min(x + SIZE, W), min(y + SIZE, H))
            for y in starts(H) for x in starts(W)
            if mask[y:y + SIZE, x:x + SIZE].any()]


def inpaint(bgr: np.ndarray, mask: np.ndarray, session, progress=None) -> np.ndarray:
    """Marks go through a native-resolution tile grid, which bounds the number of model runs
    (about 24 on a 2K image) however many letters there are. Large solid regions run first on
    one downscaled crop that includes their surroundings."""
    mask = binarize(mask)
    out = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    solid = _solid_regions(mask)
    rest = mask.copy()
    for _, sel in solid:
        rest[sel] = 0
    tiles = _grid(bgr.shape, rest)
    total, done = len(solid) + len(tiles), 0

    for box, sel in solid:
        x0, y0, x1, y1 = _context_box(box, bgr.shape)
        crop_sel = sel[y0:y1, x0:x1]
        res = _run(session, out[y0:y1, x0:x1], np.where(crop_sel, 255, 0).astype(np.uint8))
        out[y0:y1, x0:x1][crop_sel] = res[crop_sel]
        done += 1
        if progress:
            progress(done, total)

    if tiles:
        acc = np.zeros(out.shape, np.float32)
        wsum = np.zeros(out.shape[:2], np.float32)
        for x0, y0, x1, y1 in tiles:
            res = _run(session, out[y0:y1, x0:x1], rest[y0:y1, x0:x1]).astype(np.float32)
            # linear ramp weights so overlapping tiles blend without seams
            ry = np.minimum(np.arange(y1 - y0) + 1, np.arange(y1 - y0)[::-1] + 1).clip(max=GRID_OVERLAP)
            rx = np.minimum(np.arange(x1 - x0) + 1, np.arange(x1 - x0)[::-1] + 1).clip(max=GRID_OVERLAP)
            wt = np.outer(ry, rx).astype(np.float32)
            acc[y0:y1, x0:x1] += res * wt[..., None]
            wsum[y0:y1, x0:x1] += wt
            done += 1
            if progress:
                progress(done, total)
        sel = rest > 0
        out[sel] = (acc[sel] / wsum[sel][..., None]).round().astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
