"""Removal entry point."""
from __future__ import annotations

import importlib.util

import numpy as np

from ..config import Method

def lama_installed() -> bool:
    return importlib.util.find_spec("onnxruntime") is not None


def available_methods() -> list[Method]:
    ms = [Method.TELEA, Method.NS]
    if lama_installed():
        ms.append(Method.LAMA)
    return ms


def remove(bgr: np.ndarray, mask: np.ndarray, method: Method | str = Method.TELEA, *,
           radius: int = 5, progress=None,
           model_progress=None) -> np.ndarray:
    """Return a copy of `bgr` with masked pixels filled. Pixels outside the mask are untouched."""
    method = Method(method)
    if not np.any(mask):
        return bgr.copy()

    if method == Method.LAMA:
        from ..models import get_session
        from .lama import inpaint as lama_inpaint
        return lama_inpaint(bgr, mask, get_session(model_progress), progress)

    from .opencv import inpaint as cv_inpaint
    return cv_inpaint(bgr, mask, method.value, radius, progress)
