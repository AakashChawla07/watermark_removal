# Watermark Remover

Finds watermarks in an image and removes them, with a Streamlit UI and a CLI. If detection misses
something, or flags too much, you can fix the mask by hand before removing.

Runs entirely on your computer. Intended for images you own or have the right to edit.

## Setup

Needs Python 3.12 or 3.13.

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e '.[ai,dev]'    # leave out "ai" if you only want OpenCV removal
```

## Streamlit app

```bash
streamlit run app.py
```

1. Upload an image and click **Detect watermark**.
2. Fix the mask on the canvas with the brush, rectangle or eraser. Use **Undo** and **Redo** above the canvas.
   You can skip detection and just paint over the watermark.
3. Pick a removal method, click **Remove watermark**, and download the result.

## CLI

```bash
python remove_wm.py remove in.jpg out.jpg                         # detect and remove
python remove_wm.py remove in.jpg out.png --method lama           # AI inpainting
python remove_wm.py remove in.jpg out.jpg --mask mask.png         # use your own mask
python remove_wm.py remove ./photos ./clean --jobs 4              # a whole folder
python remove_wm.py remove ./photos ./clean --mode shared --method alpha   # same watermark on every image
python remove_wm.py detect in.jpg mask.png                        # only write the mask
python remove_wm.py download-model                                # fetch LaMa ahead of time
```

Exit codes: 0 all fine, 1 some images failed, 2 usage error. A mask is white where the watermark is.

## Which option to use

| Situation | Use |
|---|---|
| Small corner logo or text | `telea`: instant and very good |
| Large translucent text | `lama` |
| Tiled over the whole image | `lama` if you can wait, otherwise `telea` |
| At least 3 images with the same watermark in the same place | `--mode shared --method alpha`: recovers the real pixels under the mark |

LaMa downloads a 208 MB model on first use, to `~/.cache/wmremove/`. Set `WMREMOVE_MODEL_DIR` to change
that. On a 2K image it takes about 15 s for most marks and about 65 s for a tiled one, and uses about 1 GB of memory.

## Limits

- Single-image detection is heuristic, and has been tuned and tested on synthetic images only. Expect
  to touch up the mask on real photos, especially ones with signs, text or repeating textures.
- Faint tiled watermarks can be missed: in testing, 4 of 6 were found at 20% opacity. Raise the
  sensitivity or mark them by hand.

## Tests

```bash
pytest               # about 4 minutes; LaMa tests are skipped if the model isn't downloaded
pytest -m "not lama" # skip LaMa
```
