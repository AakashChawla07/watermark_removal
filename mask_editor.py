"""Streamlit component for editing the removal mask over the original image."""
from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from wmremove.mask import combine, rescale


_editor = st.components.v2.component(
    "mask_editor",
    html="""
        <div class="toolbar">
            <button type="button" class="undo">Undo</button>
            <button type="button" class="redo">Redo</button>
        </div>
        <div class="board">
            <img alt="Original image" draggable="false">
            <canvas aria-label="Watermark mask"></canvas>
            <div class="rectangle" hidden></div>
        </div>
    """,
    css="""
        .toolbar { display: flex; gap: .5rem; margin-bottom: .5rem; }
        button {
            padding: .25rem .75rem;
            border: 1px solid var(--st-border-color, #888);
            border-radius: .5rem;
            background: var(--st-background-color, white);
            color: var(--st-text-color, black);
            cursor: pointer;
        }
        button:disabled { opacity: .5; cursor: default; }
        .board { position: relative; max-width: 100%; overflow: hidden; }
        img { display: block; width: 100%; user-select: none; }
        canvas { position: absolute; inset: 0; width: 100%; height: 100%;
                 opacity: .6; touch-action: none; cursor: crosshair; }
        .rectangle { position: absolute; background: rgba(255, 0, 0, .6); pointer-events: none; }
    """,
    js=Path(__file__).with_suffix(".js").read_text(encoding="utf-8"),
)


def png_url(image: np.ndarray) -> str:
    _, encoded = cv2.imencode(".png", image)
    return "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")


def apply_edits(base_mask: np.ndarray, png: str) -> np.ndarray:
    """Apply the browser's edits to the full-resolution base, preserving its unedited pixels."""
    with Image.open(BytesIO(base64.b64decode(png.split(",", 1)[1]))) as image:
        edits = np.asarray(image.convert("RGBA"))
    red, blue, alpha = edits[..., 0], edits[..., 2], edits[..., 3]
    marked = alpha >= 128
    add = np.where(marked & (red > blue), 255, 0).astype(np.uint8)
    erase = np.where(marked & (blue >= red), 255, 0).astype(np.uint8)
    return combine(base_mask, rescale(add, base_mask.shape), rescale(erase, base_mask.shape))


def edit_mask(preview: np.ndarray, base_mask: np.ndarray, tool: str, brush: int, *, key: str) -> np.ndarray:
    height, width = preview.shape[:2]
    tint = np.zeros((height, width, 4), dtype=np.uint8)
    tint[..., 2] = 255
    tint[..., 3] = rescale(base_mask, (height, width))
    prior = st.session_state.get(key, {}).get("drawing") or {}
    result = _editor(
        key=key,
        data={"image": png_url(preview), "base": png_url(tint), "width": width, "height": height,
              "tool": tool, "brush": brush, "strokes": prior.get("strokes", []), "cursor": prior.get("cursor", 0)},
        default={"drawing": None},
        on_drawing_change=lambda: None,
    )
    if not result.drawing or not result.drawing["cursor"]:
        return base_mask
    return apply_edits(base_mask, result.drawing["png"])
