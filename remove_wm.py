#!/usr/bin/env python3
"""Command-line watermark removal. Accepts one image or a whole folder.

  remove_wm.py remove in.jpg out.jpg
  remove_wm.py remove ./photos ./clean --mode shared --method alpha
  remove_wm.py remove in.jpg out.jpg --mask mask.png --method lama
  remove_wm.py detect in.jpg mask.png
  remove_wm.py download-model
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from wmremove import (DetectParams, Method, ModelError, WatermarkModel, available_methods,
                      detect, detect_shared, remove)
from wmremove.config import MAX_SIDE
from wmremove.io import check_size, iter_images, load_image, load_mask, save_image, save_mask
from wmremove.mask import rescale

SHARED = "shared"
SIZE_TOLERANCE = 0.02  # images this close to the common size are resized to it in shared mode


def _bar(label: str):
    def show(done: int, total: int) -> None:
        pct = done / max(1, total)
        fill = int(pct * 30)
        print(f"\r{label} [{'#' * fill}{'.' * (30 - fill)}] {pct:4.0%}", end="", file=sys.stderr)
        if done >= total:
            print(file=sys.stderr)
    return show


def _pairs(src: Path, dst: Path, out_suffix: str | None = None) -> list[tuple[Path, Path]]:
    """(input, output) file pairs. A folder keeps its subfolder structure in the output."""
    if src.is_dir():
        if dst.is_file():
            raise ValueError(f"input is a folder but output is a file: {dst}")
        return [(p, (dst / p.relative_to(src)).with_suffix(out_suffix or p.suffix))
                for p in iter_images(src)]
    if not src.is_file():
        raise ValueError(f"input not found: {src}")
    return [(src, dst / (src.stem + (out_suffix or src.suffix)) if dst.is_dir() else dst)]


def _warn_size(path: Path, bgr: np.ndarray) -> None:
    if not check_size(bgr)[0]:
        print(f"warning: {path.name} is larger than {MAX_SIDE}px on its long side; "
              "processing as is, which may be slow", file=sys.stderr)


def _params(a) -> DetectParams:
    return DetectParams(sensitivity=a.sensitivity, dilate_px=a.dilate)


# ---- per-image work (top level so that it can run in a process pool) ----

def _remove_one(job) -> tuple[str, str, str]:
    """Return (input name, status, message). status: ok | skipped | failed."""
    src, dst, mode, method, radius, params, mask_arr, wm, mask_out = job
    try:
        bgr, alpha = load_image(src)
        _warn_size(src, bgr)
        note = ""
        if wm is not None:
            mask = rescale(wm.mask, bgr.shape)
            wm = _fit_model(wm, bgr.shape)
        elif mask_arr is not None:
            if mask_arr.shape != bgr.shape[:2]:
                print(f"warning: mask size differs from {src.name}; rescaling it", file=sys.stderr)
            mask = rescale(mask_arr, bgr.shape)
        else:
            det = detect(bgr, mode, params)
            mask, note = det.mask, f"confidence {det.confidence:.2f}, {det.notes}"
        if not np.any(mask):
            return str(src), "skipped", note or "mask is empty"
        if mask_out is not None:
            save_mask(mask_out, mask)
        progress = _bar(f"LaMa {src.name}") if method == Method.LAMA.value else None
        out = remove(bgr, mask, method, radius=radius, wm=wm, progress=progress,
                     model_progress=_bar("Downloading LaMa model") if progress else None)
        save_image(dst, out, alpha)
        return str(src), "ok", note
    except Exception as e:  # one bad file must not stop the batch
        return str(src), "failed", str(e)


def _fit_model(wm: WatermarkModel, shape) -> WatermarkModel:
    h, w = shape[:2]
    if wm.mask.shape == (h, w):
        return wm
    if wm.alpha is None:
        return WatermarkModel(rescale(wm.mask, shape))
    return WatermarkModel(rescale(wm.mask, shape),
                          cv2.resize(wm.alpha, (w, h), interpolation=cv2.INTER_LINEAR),
                          cv2.resize(wm.color, (w, h), interpolation=cv2.INTER_LINEAR))


def _shared_model(paths: list[Path], params: DetectParams) -> tuple[WatermarkModel, list[Path]]:
    """Estimate the shared watermark from the images closest to the most common size.
    Returns the model and the images whose size is too different to apply it to."""
    sizes = {}
    for p in paths:
        with_size = load_image(p)[0]
        sizes[p] = with_size.shape[:2]
    (h, w), _ = Counter(sizes.values()).most_common(1)[0]
    usable, skipped = [], []
    for p, (ih, iw) in sizes.items():
        close = abs(ih - h) / h <= SIZE_TOLERANCE and abs(iw - w) / w <= SIZE_TOLERANCE
        (usable if close else skipped).append(p)
    images = []
    for p in usable:
        bgr = load_image(p)[0]
        images.append(bgr if bgr.shape[:2] == (h, w)
                      else cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA))
    return detect_shared(images, params), skipped


def cmd_remove(a) -> int:
    src, dst = Path(a.input), Path(a.output)
    pairs = _pairs(src, dst)
    if not pairs:
        print(f"no images found in {src}", file=sys.stderr)
        return 2
    if a.method == Method.LAMA.value and Method.LAMA not in available_methods():
        print("error: LaMa needs onnxruntime. Run: pip install '.[ai]'", file=sys.stderr)
        return 2
    if a.mode == SHARED and a.mask:
        print("error: --mode shared and --mask can't be combined", file=sys.stderr)
        return 2

    params = _params(a)
    results: list[tuple[str, str, str]] = []
    if not a.overwrite:
        kept = []
        for s, d in pairs:
            if d.exists():
                results.append((str(s), "failed", f"output exists: {d} (use --overwrite)"))
            else:
                kept.append((s, d))
        pairs = kept

    mask_arr, wm, mode = None, None, a.mode
    if a.mask:
        mask_arr = load_mask(a.mask)
    if a.mode == SHARED:
        if len(pairs) < 3:
            print("error: --mode shared needs a folder with at least 3 images", file=sys.stderr)
            return 2
        print(f"estimating the shared watermark from {len(pairs)} images...", file=sys.stderr)
        wm, skipped = _shared_model([s for s, _ in pairs], params)
        if not wm.mask.any():
            print("error: no shared watermark found; try a higher --sensitivity", file=sys.stderr)
            return 1
        for p in skipped:
            results.append((str(p), "skipped", "size differs too much from the other images"))
        pairs = [(s, d) for s, d in pairs if s not in set(skipped)]
        if a.method == Method.ALPHA.value and wm.alpha is None:
            print("warning: couldn't fit the watermark's transparency; using telea", file=sys.stderr)
    method = a.method
    if method == Method.ALPHA.value and (wm is None or wm.alpha is None):
        if wm is None:
            print("warning: --method alpha only works with --mode shared; using telea", file=sys.stderr)
        method = Method.TELEA.value

    def mask_path(out: Path) -> Path | None:
        if not a.save_masks:
            return None
        name = out.relative_to(dst) if out.is_relative_to(dst) and out != dst else Path(out.name)
        return Path(a.save_masks) / name.with_suffix(".png")

    if a.save_masks and wm is not None:
        save_mask(Path(a.save_masks) / "shared_mask.png", wm.mask)

    jobs = [(s, d, mode, method, a.radius, params, mask_arr, wm, None if wm is not None else mask_path(d))
            for s, d in pairs]
    if a.jobs > 1 and method != Method.LAMA.value:
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            results += list(pool.map(_remove_one, jobs))
    else:
        results += [_remove_one(j) for j in jobs]  # LaMa: one at a time, model loaded once

    return _report(results)


def cmd_detect(a) -> int:
    params = _params(a)
    pairs = _pairs(Path(a.input), Path(a.mask_out), out_suffix=".png")
    if not pairs:
        print(f"no images found in {a.input}", file=sys.stderr)
        return 2
    results = []
    for s, d in pairs:
        try:
            bgr, _ = load_image(s)
            det = detect(bgr, a.mode, params)
            save_mask(d, det.mask)
            status = "ok" if det.mask.any() else "skipped"
            results.append((str(s), status, f"confidence {det.confidence:.2f}, {det.notes}"))
        except Exception as e:
            results.append((str(s), "failed", str(e)))
    return _report(results)


def cmd_download(_a) -> int:
    from wmremove.models import ensure_model, is_downloaded, model_path
    if is_downloaded():
        print(f"model already downloaded: {model_path()}")
        return 0
    try:
        print(f"model saved to {ensure_model(_bar('Downloading LaMa model'))}")
        return 0
    except ModelError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


def _report(results: list[tuple[str, str, str]]) -> int:
    for name, status, msg in results:
        print(f"{status:8}{name}" + (f"  ({msg})" if msg else ""))
    counts = Counter(r[1] for r in results)
    print(f"{counts['ok']} ok, {counts['skipped']} skipped, {counts['failed']} failed")
    return 1 if counts["failed"] else 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Detect and remove watermarks from images.")
    sub = ap.add_subparsers(dest="command", required=True)
    single = ["auto", "corner", "translucent", "tiled"]

    def common(p):
        p.add_argument("--sensitivity", type=float, default=0.5, help="0..1, higher flags more (default 0.5)")
        p.add_argument("--dilate", type=int, default=3, help="grow the mask by this many pixels (default 3)")

    r = sub.add_parser("remove", help="detect and remove a watermark")
    r.add_argument("input", help="image file or folder")
    r.add_argument("output", help="output file or folder")
    r.add_argument("--mode", choices=single + [SHARED], default="auto",
                   help="detection mode; 'shared' estimates one watermark from a whole folder")
    r.add_argument("--method", choices=[m.value for m in Method], default="telea")
    r.add_argument("--mask", help="use this mask image instead of detecting")
    r.add_argument("--radius", type=int, default=5, help="OpenCV inpainting radius (default 5)")
    r.add_argument("--save-masks", metavar="DIR", help="also save the masks used to this folder")
    r.add_argument("--overwrite", action="store_true", help="replace existing output files")
    r.add_argument("--jobs", type=int, default=1, help="parallel images, OpenCV methods only (default 1)")
    common(r)
    r.set_defaults(func=cmd_remove)

    d = sub.add_parser("detect", help="only write the detected mask (dry run)")
    d.add_argument("input", help="image file or folder")
    d.add_argument("mask_out", help="output mask file or folder")
    d.add_argument("--mode", choices=single, default="auto")
    common(d)
    d.set_defaults(func=cmd_detect)

    m = sub.add_parser("download-model", help="download the LaMa model ahead of time")
    m.set_defaults(func=cmd_download)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return a.func(a)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
