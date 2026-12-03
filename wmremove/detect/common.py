"""Helpers shared by detectors."""
from __future__ import annotations

import cv2
import numpy as np

from ..config import DETECT_SIDE


def downscale(bgr: np.ndarray, side: int = DETECT_SIDE) -> tuple[np.ndarray, float]:
    s = min(1.0, side / max(bgr.shape[:2]))
    if s == 1.0:
        return bgr, 1.0
    return cv2.resize(bgr, (round(bgr.shape[1] * s), round(bgr.shape[0] * s)),
                      interpolation=cv2.INTER_AREA), s


def ellipse(k: int) -> np.ndarray:
    k = max(1, int(k)) | 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def stroke_response(gray: np.ndarray, kernel: int) -> tuple[np.ndarray, np.ndarray]:
    """Bright (white top-hat) and dark (black top-hat) thin-structure responses, float32."""
    k = ellipse(kernel)
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    white = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, k).astype(np.float32)
    black = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, k).astype(np.float32)
    return white, black


def robust_z(x: np.ndarray, ref: np.ndarray | None = None) -> np.ndarray:
    ref = x if ref is None else ref
    med = float(np.median(ref))
    mad = float(np.median(np.abs(ref - med))) * 1.4826 + 1e-6
    return (x - med) / mad


def fill_holes(mask: np.ndarray) -> np.ndarray:
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    cv2.drawContours(out, cnts, -1, 255, -1)
    return out


def signed_gradients(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    g = gray.astype(np.float32)
    return cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)


def to_gray(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
