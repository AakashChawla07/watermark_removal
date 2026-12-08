# Watermark Removal Tool: Design

Based on `REQUIREMENTS.md`. Decisions made after the brainstorm:

| Decision | Choice | Why |
|---|---|---|
| Python | 3.12 virtual environment | PyTorch and the Streamlit drawing component (`streamlit-drawable-canvas`) may not support 3.14 yet |
| AI inpainting | **LaMa as ONNX, run with `onnxruntime`** (no PyTorch) | onnxruntime is about 50 MB versus about 700 MB for torch, and uses less RAM at runtime |
| Model download | **Lazy**: downloaded the first time LaMa is selected, then cached. Plus an explicit `download-model` CLI command | Users who only use OpenCV never pay for the 208 MB model. Nothing is loaded at startup |
| Max image size | 2560 px on the long side (2K). Larger images trigger an offer to downscale | Keeps OpenCV under 3 s and the UI responsive |
| Batch / multi-image | **CLI only** | The UI stays single-image and simple |
| Drawing canvas | `streamlit-drawable-canvas` 0.13.x | Maintained again (latest release Sept 2026) and supports Streamlit 1.66 |
| LaMa provider (changed in implementation) | **CPU only** | Measured on Apple Silicon at 2K: CoreML about 100 s, CPU about 8 s, same quality |
| LaMa crops (changed in implementation) | **512 native-resolution grid**, plus one downscaled crop for large solid regions | One crop per letter took 466 s on a tiled 2K image; the grid takes about 65 s |

---

## 1. Architecture

```mermaid
flowchart LR
    subgraph Frontends
        UI[app.py<br/>Streamlit UI]
        CLI[remove_wm.py<br/>argparse CLI]
    end
    subgraph Core["wmremove/ (core package, no UI code)"]
        IO[io.py<br/>load / save / limits]
        DET[detect/<br/>corner · translucent · tiled · multi]
        MASK[mask.py<br/>combine · dilate · overlay · scale]
        INP[inpaint/<br/>opencv · lama · alpha_reverse]
        MOD[models.py<br/>download · cache · ORT session]
    end
    UI --> IO & DET & MASK & INP
    CLI --> IO & DET & MASK & INP & MOD
    INP -->|lama only| MOD
    MOD -->|first use| HF[(Hugging Face<br/>LaMa-ONNX 208 MB)]
    MOD --> CACHE[(~/.cache/wmremove/)]
```

Rules:
- The core package never imports `streamlit`. Both frontends are thin layers over it.
- `onnxruntime` is imported only inside `inpaint/lama.py`, at call time. If it is missing,
  `available_methods()` leaves out `lama`.
- Image convention everywhere: `np.uint8` BGR, shape HxWx3. Any alpha channel is split off on load,
  carried separately, and put back on save. Masks are `np.uint8` HxW with values 0 or 255.

## 2. Project layout

```
watermark_removal/
├── pyproject.toml          # deps; extra [ai] = onnxruntime; extra [dev] = pytest
├── app.py                  # Streamlit UI
├── remove_wm.py            # CLI entry point
├── wmremove/
│   ├── __init__.py         # public API re-exports
│   ├── config.py           # dataclasses and enums below
│   ├── io.py
│   ├── mask.py
│   ├── models.py
│   ├── detect/
│   │   ├── __init__.py     # detect(), dispatch and the auto strategy
│   │   ├── corner.py
│   │   ├── translucent.py
│   │   ├── tiled.py
│   │   └── multi.py        # multi-image (CLI only)
│   └── inpaint/
│       ├── __init__.py     # remove(), available_methods()
│       ├── opencv.py
│       ├── lama.py
│       └── alpha_reverse.py
└── tests/
    ├── synth.py            # builds watermarked test images with known ground-truth masks
    ├── test_detect.py
    ├── test_inpaint.py
    ├── test_mask.py
    └── test_cli.py
```

## 3. Interfaces (contracts only)

```python
# config.py
class DetectMode(str, Enum):  AUTO, CORNER, TRANSLUCENT, TILED
class Method(str, Enum):      TELEA, NS, LAMA, ALPHA

@dataclass
class DetectParams:
    sensitivity: float = 0.5      # 0..1, higher flags more pixels as watermark
    dilate_px: int = 3            # grow the mask so faint edges are covered too
    min_area_frac: float = 0.0005 # drop regions smaller than this fraction of the image

@dataclass
class Detection:
    mask: np.ndarray              # HxW uint8 {0,255}
    confidence: float             # 0..1
    mode: DetectMode              # which detector produced it
    notes: str = ""               # shown to the user, e.g. "period 180x120 px"

@dataclass
class WatermarkModel:             # output of the multi-image estimate
    mask: np.ndarray
    alpha: np.ndarray | None      # HxW float32 0..1
    color: np.ndarray | None      # HxWx3 float32 (the watermark's own color)

# io.py
def load_image(path_or_bytes) -> tuple[np.ndarray, np.ndarray | None]   # (bgr, alpha)
def save_image(path, bgr, alpha=None, fmt=None) -> None
def check_size(bgr, max_side=2560) -> tuple[bool, float]                 # (ok, suggested scale)
def load_mask(path, shape) -> np.ndarray      # resizes with INTER_NEAREST if shapes differ
def save_mask(path, mask) -> None

# detect/__init__.py
def detect(bgr, mode=DetectMode.AUTO, params=DetectParams()) -> Detection
def detect_shared(images: list[np.ndarray], params) -> WatermarkModel   # needs >= 3 images

# mask.py
def combine(base, add=None, subtract=None) -> np.ndarray   # (base OR add) AND NOT subtract
def dilate(mask, px) -> np.ndarray
def overlay(bgr, mask, color=(0,0,255), alpha=0.45) -> np.ndarray
def rescale(mask, shape) -> np.ndarray        # always INTER_NEAREST, then re-threshold
def components(mask, pad) -> list[tuple[int,int,int,int]]   # merged, padded bounding boxes

# inpaint/__init__.py
def available_methods() -> list[Method]
def remove(bgr, mask, method=Method.TELEA, *, radius=5,
           wm: WatermarkModel | None = None, progress=None) -> np.ndarray

# models.py
def model_path() -> Path                       # ~/.cache/wmremove/lama_fp32.onnx
def is_downloaded() -> bool
def ensure_model(progress: Callable[[int,int],None] | None = None) -> Path
def get_session() -> "ort.InferenceSession"    # created once per process, then reused
```

`progress` callbacks are plain `(done, total)` functions, so the UI can pass a function that
updates `st.progress` and the CLI can pass one that prints a text progress bar.

## 4. Detection algorithms

All detectors work on a copy downscaled to at most 1024 px on the long side (for speed), then scale
the mask back up with `mask.rescale`. `sensitivity` is mapped to each detector's threshold.

### 4.1 Corner (`corner.py`)
1. Look at four corner regions (25% of the width × 20% of the height) and, as a fifth candidate,
   a band along the bottom center.
2. For each region, compute edge density (Canny) and text-like blobs (MSER, filtered by aspect
   ratio and stroke-width consistency).
3. Score each region against the median edge density of the whole image. Keep the regions
   whose score is a clear outlier (more than k·MAD above the median, where k depends on sensitivity).
4. Build the mask: in each kept region, apply morphological close to the edges and MSER blobs
   to join letters, then fill the holes.
5. Confidence comes from the outlier margin.

### 4.2 Translucent / centered (`translucent.py`)
Semi-transparent marks shift brightness slightly and lower color saturation along thin strokes.
1. Convert to Lab and HSV.
2. Apply white top-hat and black top-hat to the L channel (kernel about 2–4% of the image size).
   This isolates bright or dark strokes that are thinner than the kernel.
3. Combine with a low-saturation cue (S below the local mean), then apply an adaptive threshold.
4. Keep connected components by area and solidity, and prefer components near the center
   or with consistent stroke width.
5. Confidence comes from the stroke-width consistency and the area of the components kept.

### 4.3 Tiled (`tiled.py`)
1. Compute the gradient magnitude G (Sobel) of the gray image.
2. Autocorrelate G with an FFT. Find the strongest non-zero peaks, which give the repeat
   period vectors (v1, v2). If no peak beats the noise floor, return confidence ≈ 0.
3. Align every tile cell with (v1, v2) and take the pixel-wise **median** of G. The real content
   averages out and the repeated watermark's edges remain. This gives the template.
4. Threshold the template, then tile it across the image at the detected period and phase. Refine
   the phase with `matchTemplate` and fill the stroke regions to produce the mask.
5. Confidence comes from the peak strength relative to the noise floor.

### 4.4 Auto (`detect/__init__.py`)
Runs all three detectors. If tiled confidence ≥ 0.6, the tiled result wins outright, because
it explains the whole image. Otherwise the result is the union of corner and translucent masks
with confidence ≥ τ, where τ is lowered by sensitivity. The `notes` field says which detectors
contributed.

### 4.5 Multi-image (`multi.py`, CLI only)
The method follows Dekel et al. (2017), *On the Effectiveness of Visible Watermarks*.
1. Group the input images by size. Images that differ from the most common size by less than 2%
   are resized to it; the rest are skipped with a warning.
2. Take the median of the x/y gradients across the images. The watermark's gradients stay
   consistent while the content's gradients cancel out. Threshold the result to get the mask.
3. Estimate the watermark's alpha and color:
   - For each image, estimate the background J inside the mask using OpenCV inpainting.
   - Solve I = α·W + (1−α)·J per pixel with least squares across all images, which gives α and W.
4. Return a `WatermarkModel`. The alpha and color are used by `Method.ALPHA`.
   If the fit is poor (high residual), set `alpha=None` and fall back to inpainting.

## 5. Removal pipeline

```mermaid
flowchart TD
    A[bgr + mask] --> B{method}
    B -->|telea / ns| C[components with pad 2·radius]
    C --> D[cv2.inpaint on each crop]
    B -->|lama| E[ensure_model → get_session]
    E --> F[plan crops: components, padded 1.5×<br/>or a 512 grid with 64 px overlap if mask > 25% of image]
    F --> G[resize crop to 512² → ONNX run → resize back]
    G --> H[paste masked pixels only, with a feathered edge]
    B -->|alpha| I{wm.alpha present?}
    I -->|no| C
    I -->|yes| J["J = (I − α·W)/(1 − α)"]
    J --> K[pixels with α > 0.85 → telea cleanup]
    D & H & K --> Z[result bgr + original alpha]
```

- **LaMa crops.** Marks run on overlapping 512 tiles at native resolution, skipping tiles with no mask,
  so a 2K image needs at most about 24 runs however many letters the mark has. Regions over 384 px and
  at least 40% filled run first on one downscaled crop with surroundings, because a tile inside
  one would have nothing to work from. Peak memory measured at 1.04 GB on a 2K image.
- **Execution provider:** CPU only. CoreML was measured about 12x slower on Apple Silicon with the same quality.
- **Pasting back:** only the masked pixels are replaced, with no feathering. Blending at the edge would mix
  watermark pixels back in. Everything outside the mask stays exactly as it was.

The flowchart above predates these two changes; where they differ, this list is correct.

## 6. Model management (`models.py`)
- Source: `https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx`
  (208,044,816 bytes, checked on 2026-11-03). The URL, expected size and SHA-256 hash are constants
  that can be overridden with the `WMREMOVE_MODEL_URL` and `WMREMOVE_MODEL_DIR` environment variables.
- Download: streamed in 1 MB chunks to `*.part` with progress reporting. The file is size- and
  hash-checked, then renamed into place in one atomic step, so an interrupted download never
  leaves a corrupt model. A failed check deletes the partial file and raises `ModelError`
  with a clear message.
- When it happens:
  - **UI:** nothing at startup. The first time the user clicks Remove with LaMa selected, they
    confirm the 208 MB download, see a progress bar, and the model is cached from then on.
    The session is held in a module-level variable, so it loads once per server process.
  - **CLI:** `--method lama` downloads the model automatically if it is missing (with a progress bar).
    `remove_wm.py download-model` downloads it ahead of time, for example before going offline.
- Memory: the ONNX session is created only when LaMa is first used, never when the program starts.

## 7. Streamlit UI (`app.py`, single image)

```
┌ Sidebar ───────────────────┐ ┌ Main ───────────────────────────────────────────────┐
│ Upload image               │ │ ① Detect   [Detect watermark]  confidence 0.82 ·notes│
│ Detection mode  [Auto ▾]   │ │   original | mask overlay                           │
│ Sensitivity     ──●──      │ │ ② Refine mask                                       │
│ Mask grow (px)  ─●───      │ │   Tool: (•) Brush ( ) Rectangle ( ) Eraser          │
│ Removal method  [Telea ▾]  │ │   Brush size ─●──   [Clear edits] [Use empty mask]  │
│  (LaMa: "208 MB download   │ │   ┌───────── canvas (image + overlay) ──────────┐   │
│   on first use")           │ │   └─────────────────────────────────────────────┘   │
│ Import mask (.png)         │ │ ③ Remove   [Remove watermark]                       │
└────────────────────────────┘ │   before | after (comparison)                       │
                               │   [Download image] [Download mask]                  │
                               └─────────────────────────────────────────────────────┘
```

- **Canvas and scaling:** the canvas shows the image scaled to at most 900 px wide, with the auto
  mask drawn as a red overlay. The user's strokes are rasterised at that display size, then scaled
  back up to full resolution with `mask.rescale`.
- **Add vs. erase:** the canvas has one stroke layer, with the color encoding the action. Brush and
  rectangle draw in pure red (add), and the eraser draws in pure blue (subtract), with
  antialiasing removed by thresholding. The final mask is `combine(auto, add=red, subtract=blue)`.
  The canvas toolbar's built-in undo and redo cover FR-3.5.
- **State** lives in `st.session_state`: `img_hash`, `bgr`, `alpha`, `auto_mask`, `canvas_key`,
  `result`. Uploading a new image (a new hash) resets everything. "Clear edits" changes
  `canvas_key`, which gives a fresh canvas.
- **Caching:** results are cached with `st.cache_data`, keyed on the image hash and parameters,
  so moving a slider doesn't rerun a detection that has already been computed.

## 8. CLI (`remove_wm.py`)

```
remove_wm.py remove INPUT OUTPUT [--mode auto|corner|translucent|tiled|shared]
                                 [--method telea|ns|lama|alpha] [--mask MASK.png]
                                 [--sensitivity 0.5] [--dilate 3] [--radius 5]
                                 [--save-masks DIR] [--overwrite] [--jobs N]
remove_wm.py detect  INPUT MASK_OUT [--mode ...] [--sensitivity] [--dilate]   # dry run
remove_wm.py download-model
```

- INPUT is a file or a folder. With a folder, OUTPUT is a folder and the subfolder structure is kept.
- `--mask` applies one mask to every input. A mask whose size doesn't match is rescaled, with a warning.
- `--mode shared` needs at least 3 images. It runs `detect_shared` once and applies the result to all
  of them. It is the only mode that makes `--method alpha` meaningful; with any other mode, `alpha`
  falls back to `telea` with a warning.
- `--jobs` runs images in parallel with a process pool for the OpenCV methods. LaMa always runs
  one image at a time, so the model is only loaded once.
- Exit codes: 0 = all images succeeded, 1 = some failed (each failure is reported per file),
  2 = usage error.

## 9. Error handling

| Situation | Behavior |
|---|---|
| Image larger than 2560 px | UI: a warning and a "Downscale to 2560" button. CLI: a warning, and the image is processed as is |
| Empty mask when Remove is clicked | UI: a disabled button with a hint. CLI: the image is skipped with a warning |
| onnxruntime not installed | LaMa is hidden from the method list. CLI: an error suggesting `pip install .[ai]` |
| Download fails or the hash doesn't match | `ModelError` with a retry hint; the partial file is deleted |
| CoreML provider fails | Silent fall back to CPU, mentioned once in the log |
| Corrupt or unsupported image | A per-file error; the rest of the batch keeps going |

## 10. Dependencies

```
python = ">=3.12,<3.14"
opencv-python-headless >= 5.0
numpy, pillow
streamlit >= 1.66
streamlit-drawable-canvas >= 0.13
[ai]  onnxruntime >= 1.31
[dev] pytest
```

## 11. Testing
- `tests/synth.py` overlays known watermarks (a corner text mark, a centered text mark at 30%
  opacity, a tiled logo) on varied photos generated or bundled as small fixtures. It returns
  the ground-truth mask with each image.
- **Detection:** the IoU against ground truth must be at least 0.6 for corner marks, 0.5 for
  translucent marks, and 0.5 for tiled marks, on the synthetic set.
- **Removal:** PSNR inside the mask must be better than the watermarked input. Pixels outside the
  mask must be bit-identical to the input.
- **Mask:** round trips through `combine`, `rescale` and `save_mask`/`load_mask`.
- **CLI:** a folder batch, `--mask`, `--mode shared` on 4 synthetic images, and exit codes.
- **LaMa tests** only run if the model is already cached (`pytest -m lama`), so CI never downloads it.

## 12. Build order (for `/sc:implement`)
1. `config`, `io`, `mask`, plus their tests
2. The OpenCV inpainting backend, and the CLI with `--mask` (usable end to end with a hand-made mask)
3. The Streamlit UI with the canvas and manual mask, plus OpenCV removal
4. The detectors (corner, then translucent, then tiled, then auto), with synthetic tests
5. `models.py` and the LaMa backend
6. Multi-image `detect_shared` and `--method alpha`
