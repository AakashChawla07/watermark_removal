# Watermark Removal Tool: Requirements

## 1. Goal
A Python tool that finds watermarks in images and removes them. It has a Streamlit web UI
and a CLI. When automatic detection misses or over-selects a watermark, the user can fix
the mask by hand before removal.

## 2. Scope: watermark types handled
| Type | Example | How detection works |
|---|---|---|
| Corner logo / text | Social-media handle, stock-site logo | Search the corner regions for high-contrast edges or text |
| Centered translucent text | Large semi-transparent "SAMPLE" | Find low-saturation areas with a uniform alpha shift, plus edge and morphology cues |
| Tiled / repeated pattern | Stock-photo grid of logos | Find periodic structure (frequency analysis or self-similarity / template matching) |
| Same mark across many images | A batch from one source | Compare the batch: the watermark is the part that stays the same while the content changes |

## 3. Functional requirements

### FR-1 Input / output
- FR-1.1 Accept JPG, PNG and WEBP (with PNG transparency preserved where it exists).
- FR-1.2 Export the cleaned image in the same format, or a format the user picks.
- FR-1.3 Export or import the mask as a PNG so it can be reused on other images.

### FR-2 Automatic detection
- FR-2.1 Produce a binary mask of where the watermark probably is.
- FR-2.2 The user picks a detection mode: Auto (try all), Corner, Centered/translucent, Tiled.
- FR-2.3 A sensitivity slider and a mask dilation slider tune the result.
- FR-2.4 Multi-image mode: given 2 or more images that share a watermark, estimate one shared mask
  (and, where possible, the watermark's alpha and color, so it can be reversed rather than inpainted).
- FR-2.5 Show the detected mask as a colored overlay on the original image.

### FR-3 Manual mask editing
- FR-3.1 A freehand brush with adjustable size.
- FR-3.2 A rectangle tool for drawing boxes.
- FR-3.3 An eraser to remove parts of the mask.
- FR-3.4 Edit on top of the auto mask, or start from an empty mask.
- FR-3.5 Undo and clear.

### FR-4 Removal
- FR-4.1 OpenCV inpainting (Telea and Navier-Stokes) as the default, always available.
- FR-4.2 Optional AI inpainting (LaMa), used only when its dependencies are installed.
  The UI hides or greys it out otherwise.
- FR-4.3 For translucent marks with a known alpha (from FR-2.4), offer alpha reversal,
  which keeps the original detail better than inpainting.
- FR-4.4 Show before and after side by side, or with a comparison slider.

### FR-5 CLI
- FR-5.1 `remove_wm.py input output [--mode] [--method] [--mask mask.png]`
- FR-5.2 Accept a folder as input and process it in batch, with an option to use one shared mask.
- FR-5.3 Have a dry-run option that only writes the detected masks.

## 4. Non-functional requirements
- NFR-1 The detection, masking and removal logic lives in one shared core module,
  used by both the CLI and the UI.
- NFR-2 OpenCV-only removal of a 2000×2000 image takes under 3 s on a laptop CPU.
- NFR-3 The base install (OpenCV, Streamlit, NumPy) stays light. LaMa or PyTorch is an optional extra.
- NFR-4 Works on macOS (Apple Silicon). LaMa runs on CPU, which measured about 12x faster than CoreML here.
- NFR-5 Runs locally only. No image ever leaves the machine.

## 5. User stories / acceptance criteria
1. **Quick fix.** I upload an image with a corner logo and click Detect and then Remove.
   The logo's area is filled in without obvious leftover traces.
2. **Detection miss.** Auto-detect misses part of a translucent text mark. I paint over it,
   click Remove, and only the painted and detected areas change.
3. **Over-detection.** Auto-detect flags a real object in the photo. I erase that part of the mask,
   and that object is left untouched.
4. **Batch.** I run `remove_wm.py ./photos ./clean --shared-mask` on 20 images from the same source.
   The CLI estimates one mask and applies it to all of them.
5. **Quality upgrade.** The OpenCV result is blurry on a large mark. I switch to LaMa and re-run
   without re-drawing the mask.

## 6. Known risks and limits
- Tiled watermarks across a whole image are the hardest case. Auto-detect may need manual help,
  and inpainting large areas with OpenCV will look smeared. LaMa or multi-image alpha reversal handles this better.
- Single-image auto-detection is heuristic. It will not be reliable on every image,
  which is why manual editing matters.
- The system Python is 3.14. PyTorch and `streamlit-drawable-canvas` may not support it yet.
  The plan is a 3.12 virtual environment.
- `streamlit-drawable-canvas` is not actively maintained and may conflict with newer Streamlit versions.
  Its compatibility, or an alternative canvas component, needs checking at design time.
- Use: this is meant for images you own or have the right to edit.

## 7. Resolved decisions (2026-11-03)
1. Python 3.12 virtual environment.
2. LaMa downloads lazily on first use (also available as an explicit CLI command); see DESIGN.md §6.
3. Maximum image size is 2K (2560 px on the long side).
4. Multi-image / batch mode is CLI only.

## Next step
`/sc:design` to design the architecture, or `/sc:implement` to build it directly.
