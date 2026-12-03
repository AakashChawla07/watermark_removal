"""Synthetic watermarked images with known ground truth (no fixture files needed)."""
from __future__ import annotations

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX


def photo(seed: int, w: int = 1200, h: int = 800) -> np.ndarray:
    """A photo-like image: smooth gradients, blurred shapes, fine texture."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w, 3), np.float32)
    for c in range(3):
        a, b, d = rng.uniform(-0.15, 0.15, 3)
        img[..., c] = rng.uniform(60, 190) + a * xx + b * yy + d * np.sin(xx / rng.uniform(40, 200)) * 40
    for _ in range(25):
        color = rng.uniform(20, 235, 3).tolist()
        center = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        axes = (int(rng.integers(20, 250)), int(rng.integers(20, 250)))
        cv2.ellipse(img, center, axes, float(rng.uniform(0, 180)), 0, 360, color, -1)
    img = cv2.GaussianBlur(img, (0, 0), 3)
    for _ in range(10):
        p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        p2 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        cv2.line(img, p1, p2, rng.uniform(0, 255, 3).tolist(), int(rng.integers(1, 4)), cv2.LINE_AA)
    noise = cv2.GaussianBlur(rng.normal(0, 12, (h, w)).astype(np.float32), (0, 0), 1.2)
    img += noise[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


def _blend(img, layer_alpha, color):
    a = layer_alpha[..., None]
    out = img.astype(np.float32) * (1 - a) + np.array(color, np.float32) * a
    return np.clip(out, 0, 255).round().astype(np.uint8)


def _text_layer(shape, text, org, scale, thick):
    layer = np.zeros(shape[:2], np.uint8)
    cv2.putText(layer, text, org, FONT, scale, 255, thick, cv2.LINE_AA)
    return layer


def corner_mark(img, text="(c) PhotoStudio 2026"):
    h, w = img.shape[:2]
    scale = h / 800
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, max(2, int(2 * scale)))
    org = (w - tw - int(25 * scale), h - int(25 * scale))
    outline = _text_layer(img.shape, text, org, scale, max(2, int(2 * scale)) + 3)
    fill = _text_layer(img.shape, text, org, scale, max(2, int(2 * scale)))
    out = _blend(img, outline / 255.0 * 0.6, (0, 0, 0))
    out = _blend(out, fill / 255.0, (255, 255, 255))
    gt = np.where(outline > 0, 255, 0).astype(np.uint8)
    return out, gt


def center_mark(img, text="SAMPLE", opacity=0.35):
    h, w = img.shape[:2]
    scale = w / 260
    thick = max(4, int(w / 120))
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, thick)
    layer = _text_layer(img.shape, text, ((w - tw) // 2, (h + th) // 2), scale, thick)
    alpha = layer / 255.0 * opacity
    return _blend(img, alpha, (255, 255, 255)), np.where(layer > 0, 255, 0).astype(np.uint8), alpha


def tiled_mark(img, text="wmark", opacity=0.35, period=(220, 140)):
    h, w = img.shape[:2]
    layer = np.zeros((h, w), np.uint8)
    px, py = period
    for r, y in enumerate(range(-py, h + py, py)):
        off = (px // 2) if r % 2 else 0
        for x in range(-px + off, w + px, px):
            cv2.putText(layer, text, (x, y), FONT, 1.4, 255, 3, cv2.LINE_AA)
    alpha = layer / 255.0 * opacity
    return _blend(img, alpha, (255, 255, 255)), np.where(layer > 0, 255, 0).astype(np.uint8), alpha


def shared_set(n=5, w=900, h=600, opacity=0.4):
    """n different photos with the same translucent logo at the same place."""
    layer = np.zeros((h, w), np.uint8)
    cv2.putText(layer, "STOCKCO", (w // 2 - 200, h // 2 + 30), FONT, 3.0, 255, 9, cv2.LINE_AA)
    cv2.circle(layer, (w // 2 - 260, h // 2), 45, 255, 8, cv2.LINE_AA)
    alpha = layer / 255.0 * opacity
    clean = [photo(100 + i, w, h) for i in range(n)]
    marked = [_blend(c, alpha, (255, 255, 255)) for c in clean]
    return marked, clean, np.where(layer > 0, 255, 0).astype(np.uint8), alpha


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def recall(pred: np.ndarray, gt: np.ndarray) -> float:
    g = gt > 0
    return float(np.logical_and(pred > 0, g).sum() / max(1, g.sum()))
