"""Detect and remove watermarks from images."""
from .config import Detection, DetectMode, DetectParams, Method, ModelError, WatermarkModel
from .detect import detect, detect_shared
from .inpaint import available_methods, remove

__all__ = ["Detection", "DetectMode", "DetectParams", "Method", "ModelError", "WatermarkModel",
           "available_methods", "detect", "detect_shared", "remove"]
