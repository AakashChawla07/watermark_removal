"""Removal entry point."""
from __future__ import annotations

import importlib.util
import logging

import numpy as np

from ..config import Method, WatermarkModel

log = logging.getLogger(__name__)


def lama_installed() -> bool:
    return importlib.util.find_spec("onnxruntime") is not None


def available_methods() -> list[Method]:
    ms = [Method.TELEA, Method.NS]
    if lama_installed():
        ms.append(Method.LAMA)
    ms.append(Method.ALPHA)
    return ms


def remove(bgr: np.ndarray, mask: np.ndarray, method: Method | str = Method.TELEA, *,
           radius: int = 5, wm: WatermarkModel | None = None, progress=None,
           model_progress=None) -> np.ndarray:
    """Return a copy of `bgr` with masked pixels filled. Pixels outside the mask are untouched."""
    method = Method(method)
    if not np.any(mask):
        return bgr.copy()

    if method == Method.ALPHA:
        if wm is not None and wm.alpha is not None and wm.color is not None:
            from .alpha_reverse import reverse
            return reverse(bgr, wm, radius)
        log.warning("alpha reversal needs a multi-image watermark estimate; using telea")
        method = Method.TELEA

    if method == Method.LAMA:
        from ..models import get_session
        from .lama import inpaint as lama_inpaint
        return lama_inpaint(bgr, mask, get_session(model_progress), progress)

    from .opencv import inpaint as cv_inpaint
    return cv_inpaint(bgr, mask, method.value, radius, progress)
