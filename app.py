"""Streamlit UI: upload an image, detect the watermark, fix the mask by hand, remove it.
Run with: streamlit run app.py"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas

from wmremove import DetectParams, Method, ModelError, available_methods, detect, remove
from wmremove.config import MAX_SIDE
from wmremove.io import check_size, encode_image, load_image, load_mask, resize_to_max
from wmremove.mask import combine, empty_like, overlay, rescale

CANVAS_WIDTH = 900
ADD_OPACITY = 0.6
ADD_COLOR = f"rgba(255, 0, 0, {ADD_OPACITY})"
ERASE_COLOR = "#0000ff"
MODES = {"Auto": "auto", "Corner logo / text": "corner", "Centered / translucent": "translucent",
         "Tiled / repeated": "tiled"}
METHOD_LABELS = {Method.TELEA: "OpenCV Telea (fast)", Method.NS: "OpenCV Navier-Stokes (fast)",
                 Method.LAMA: "LaMa AI (best for large marks)"}
OUTPUT_FORMATS = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}


@st.cache_data(show_spinner=False, max_entries=8)
def run_detect(data: bytes, shape: tuple, mode: str, sensitivity: float, dilate_px: int):
    """data + shape identify the working image; cached so slider moves don't recompute."""
    bgr = np.frombuffer(data, np.uint8).reshape(shape)
    det = detect(bgr, mode, DetectParams(sensitivity=sensitivity, dilate_px=dilate_px))
    return det.mask, det.confidence, det.notes


def to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def set_image(bgr: np.ndarray, alpha: np.ndarray | None, img_hash: str, name: str) -> None:
    s = st.session_state
    s.img_hash, s.bgr, s.alpha, s.name = img_hash, bgr, alpha, name
    s.base_mask = empty_like(bgr)
    s.det_info = None
    s.result = None
    s.imported_mask = None
    s.canvas_n = s.get("canvas_n", 0) + 1


def canvas_masks(image_data: np.ndarray | None, shape) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Split the canvas drawing into full-resolution add and erase masks. Strokes are stacked in
    drawing order, so what a pixel shows last is what the user meant."""
    if image_data is None:
        return None, None
    alpha = image_data[..., 3]
    red, blue = image_data[..., 0].astype(int), image_data[..., 2].astype(int)
    # Keep pixels with at least half coverage by the tool, including translucent red strokes.
    add = np.where((alpha >= 127.5 * ADD_OPACITY) & (red > blue), 255, 0).astype(np.uint8)
    erase = np.where((alpha >= 127.5) & (blue >= red), 255, 0).astype(np.uint8)
    return rescale(add, shape), rescale(erase, shape)


st.set_page_config(page_title="Watermark Remover", layout="wide")
st.title("Watermark Remover")

# ---------------------------------- sidebar ----------------------------------
with st.sidebar:
    upload = st.file_uploader("Image", type=["jpg", "jpeg", "png", "webp"])
    mode_label = st.selectbox("Detection mode", list(MODES))
    sensitivity = st.slider("Sensitivity", 0.0, 1.0, 0.5, 0.05,
                            help="Higher flags more of the image as watermark.")
    dilate_px = st.slider("Grow mask (px)", 0, 15, 3,
                          help="Covers the faint edges around the detected mark.")
    methods = [m for m in available_methods() if m in METHOD_LABELS]  # alpha is CLI-only
    method = st.selectbox("Removal method", methods, format_func=METHOD_LABELS.get)
    mask_file = st.file_uploader("Import a mask (optional)", type=["png"],
                                 help="White marks the watermark. Replaces the current base mask.")
    if Method.LAMA not in methods:
        st.caption("LaMa is unavailable. Install it with `pip install '.[ai]'`.")

if upload is None:
    st.info("Upload an image in the sidebar to begin.")
    st.stop()

data = upload.getvalue()
img_hash = hashlib.sha256(data).hexdigest()
if st.session_state.get("img_hash") != img_hash:
    try:
        bgr, alpha = load_image(data)
    except ValueError as e:
        st.session_state.pop("img_hash", None)
        st.error(f"Couldn't read that image: {e}")
        st.stop()
    set_image(bgr, alpha, img_hash, Path(upload.name).stem)

s = st.session_state
bgr, alpha = s.bgr, s.alpha
h, w = bgr.shape[:2]

if not check_size(bgr)[0]:
    st.warning(f"This image is {w}x{h}, larger than the {MAX_SIDE}px this tool is designed for.")
    if st.button(f"Downscale to {MAX_SIDE}px"):
        small, small_alpha = resize_to_max(bgr, alpha)
        set_image(small, small_alpha, img_hash, s.name)
        st.rerun()

if mask_file is not None:
    mask_hash = hashlib.sha256(mask_file.getvalue()).hexdigest()
    if s.imported_mask != mask_hash:
        try:
            s.base_mask = load_mask(mask_file.getvalue(), bgr.shape)
            s.imported_mask = mask_hash
            s.det_info = "Imported mask"
            s.canvas_n += 1
        except Exception as e:
            st.error(f"Couldn't read that mask: {e}")

# ---------------------------------- 1. detect ----------------------------------
st.subheader("1. Detect")
if st.button("Detect watermark", type="primary"):
    with st.spinner("Looking for a watermark..."):
        mask, conf, notes = run_detect(bgr.tobytes(), bgr.shape, MODES[mode_label], sensitivity, dilate_px)
    s.base_mask = mask
    s.det_info = f"Confidence {conf:.2f}. {notes}"
    s.result = None
if s.det_info:
    st.caption(s.det_info)
if s.det_info and not s.base_mask.any():
    st.warning("Nothing was found. Raise the sensitivity, try another mode, or mark it by hand below.")

# ---------------------------------- 2. refine ----------------------------------
st.subheader("2. Refine the mask")
st.caption("Red shows what will be removed. Paint to add to it. Eraser strokes show in blue and take "
           "parts away. Hover over the canvas for undo and redo.")
c1, c2, c3, c4 = st.columns([2, 2, 1, 1])
tool = c1.radio("Tool", ["Brush", "Rectangle", "Eraser"], horizontal=True)
brush = c2.slider("Brush size", 2, 80, 20, disabled=tool == "Rectangle")
if c3.button("Clear edits"):
    s.canvas_n += 1
    st.rerun()
if c4.button("Start from empty"):
    s.base_mask = empty_like(bgr)
    s.det_info = None
    s.canvas_n += 1
    st.rerun()

scale = min(1.0, CANVAS_WIDTH / w)
canvas_w, canvas_h = max(1, round(w * scale)), max(1, round(h * scale))
background = to_pil(cv2.resize(overlay(bgr, s.base_mask), (canvas_w, canvas_h),
                               interpolation=cv2.INTER_AREA))
color = ERASE_COLOR if tool == "Eraser" else ADD_COLOR
canvas = st_canvas(
    fill_color=ADD_COLOR,
    stroke_width=1 if tool == "Rectangle" else brush,
    stroke_color=color,
    background_image=background,
    height=canvas_h,
    width=canvas_w,
    drawing_mode="rect" if tool == "Rectangle" else "freedraw",
    return_image_data=True,
    key=f"canvas_{s.canvas_n}",
)
add, erase = canvas_masks(canvas.image_data, bgr.shape)
final_mask = combine(s.base_mask, add, erase)

# ---------------------------------- 3. remove ----------------------------------
st.subheader("3. Remove")
has_mask = bool(final_mask.any())
if not has_mask:
    st.caption("Detect a watermark or paint over one to enable removal.")

confirmed = True
if method == Method.LAMA:
    from wmremove.models import is_downloaded
    if not is_downloaded():
        confirmed = st.checkbox("Download the LaMa model (208 MB, once only). It is cached on this computer.")

if st.button("Remove watermark", type="primary", disabled=not (has_mask and confirmed)):
    status = st.empty()
    bar = st.progress(0.0, "Removing...")

    def on_progress(done: int, total: int) -> None:
        bar.progress(min(1.0, done / max(1, total)), f"Removing... region {done} of {total}")

    def on_download(done: int, total: int) -> None:
        bar.progress(min(1.0, done / max(1, total)),
                     f"Downloading model... {done >> 20} of {total >> 20} MB")

    try:
        s.result = remove(bgr, final_mask, method, progress=on_progress, model_progress=on_download)
    except ModelError as e:
        s.result = None
        status.error(str(e))
    bar.empty()

if s.result is not None:
    before, after = st.columns(2)
    before.image(to_pil(bgr), caption="Before", width="stretch")
    after.image(to_pil(s.result), caption="After", width="stretch")
    fmt_label = st.selectbox("Download format", list(OUTPUT_FORMATS))
    fmt = OUTPUT_FORMATS[fmt_label]
    d1, d2 = st.columns(2)
    d1.download_button("Download image", encode_image(s.result, alpha, fmt),
                       f"{s.name}_clean.{fmt}", f"image/{'jpeg' if fmt == 'jpg' else fmt}")
    d2.download_button("Download mask", encode_image(final_mask[..., None].repeat(3, 2)),
                       f"{s.name}_mask.png", "image/png")
