"""LaMa ONNX model: lazy download, verification, and a process-wide session."""
from __future__ import annotations

import hashlib
import os
import threading
import urllib.request
from pathlib import Path
from typing import Callable

from .config import ModelError

MODEL_URL = os.environ.get(
    "WMREMOVE_MODEL_URL", "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx")
MODEL_SIZE = 208_044_816
MODEL_SHA256 = "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6"
MODEL_NAME = "lama_fp32.onnx"

_lock = threading.Lock()
_session = None


def model_dir() -> Path:
    return Path(os.environ.get("WMREMOVE_MODEL_DIR", Path.home() / ".cache" / "wmremove"))


def model_path() -> Path:
    return model_dir() / MODEL_NAME


def _custom_url() -> bool:
    return "WMREMOVE_MODEL_URL" in os.environ


def is_downloaded() -> bool:
    p = model_path()
    return p.is_file() and (_custom_url() or p.stat().st_size == MODEL_SIZE)


def ensure_model(progress: Callable[[int, int], None] | None = None) -> Path:
    """Download the model if missing. Writes to *.part, verifies, then renames atomically."""
    path = model_path()
    if is_downloaded():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    h = hashlib.sha256()
    try:
        req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "wmremove/0.1"})
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
            total = int(r.headers.get("Content-Length") or MODEL_SIZE)
            done = 0
            while chunk := r.read(1 << 20):
                f.write(chunk)
                h.update(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total)
        if not _custom_url():
            if done != MODEL_SIZE or h.hexdigest() != MODEL_SHA256:
                raise ModelError("downloaded model failed verification (size/hash mismatch)")
        os.replace(part, path)
    except ModelError:
        part.unlink(missing_ok=True)
        raise
    except Exception as e:
        part.unlink(missing_ok=True)
        raise ModelError(f"could not download LaMa model from {MODEL_URL}: {e}. "
                         "Check your connection and retry, or run `remove_wm.py download-model`.") from e
    return path


def _make_session():
    try:
        import onnxruntime as ort
    except ImportError as e:
        raise ModelError("onnxruntime is not installed. Run: pip install '.[ai]'") from e
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    try:
        # CPU on purpose: measured on Apple Silicon, CoreML took about 100 s for a mark on a 2K
        # image against about 8 s on CPU, with the same quality.
        return ort.InferenceSession(str(model_path()), opts, providers=["CPUExecutionProvider"])
    except Exception as e:
        raise ModelError(f"could not load LaMa model: {e}") from e


def get_session(progress: Callable[[int, int], None] | None = None):
    """Download (if needed) and load the model once per process."""
    global _session
    with _lock:
        if _session is None:
            ensure_model(progress)
            _session = _make_session()
        return _session


def unload() -> None:
    global _session
    with _lock:
        _session = None
