"""Shared types. Image convention: uint8 BGR HxWx3; masks: uint8 HxW in {0, 255}."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

MAX_SIDE = 2560  # 2K: largest supported long side
DETECT_SIDE = 1024  # detectors work on a copy downscaled to this


class DetectMode(str, Enum):
    AUTO = "auto"
    CORNER = "corner"
    TRANSLUCENT = "translucent"
    TILED = "tiled"


class Method(str, Enum):
    TELEA = "telea"
    NS = "ns"
    LAMA = "lama"
    ALPHA = "alpha"


@dataclass
class DetectParams:
    sensitivity: float = 0.5  # 0..1, higher = more pixels flagged
    dilate_px: int = 3
    min_area_frac: float = 0.0005


@dataclass
class Detection:
    mask: np.ndarray
    confidence: float
    mode: DetectMode
    notes: str = ""


@dataclass
class WatermarkModel:
    mask: np.ndarray
    alpha: np.ndarray | None = None  # HxW float32 0..1
    color: np.ndarray | None = None  # HxWx3 float32 0..255 (BGR)


class ModelError(RuntimeError):
    """LaMa model could not be downloaded, verified, or loaded."""
