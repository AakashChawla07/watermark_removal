"""Detection quality on synthetic images. Thresholds are over a set of seeds, since single-image
detection is heuristic and an occasional miss is expected."""
import numpy as np
import pytest

import synth
from wmremove import DetectParams, detect, detect_shared
from wmremove.mask import dilate

SEEDS = range(6)


def _hit_rate(make, mode):
    """Share of images where most of the watermark is covered, plus their mean IoU."""
    hits, ious = 0, []
    for s in SEEDS:
        marked, gt = make(synth.photo(s))
        d = detect(marked, mode)
        if synth.recall(d.mask, gt) >= 0.85:
            hits += 1
            ious.append(synth.iou(d.mask, dilate(gt, 3)))
    return hits / len(SEEDS), float(np.mean(ious)) if ious else 0.0


@pytest.mark.parametrize("mode,make,min_iou", [
    ("corner", lambda p: synth.corner_mark(p)[:2], 0.6),
    ("translucent", lambda p: synth.center_mark(p)[:2], 0.5),
    ("tiled", lambda p: synth.tiled_mark(p)[:2], 0.5),
])
def test_detector_finds_its_watermark(mode, make, min_iou):
    rate, iou = _hit_rate(make, mode)
    assert rate >= 0.8, f"{mode} found only {rate:.0%}"
    assert iou >= min_iou, f"{mode} IoU {iou:.2f}"


def test_auto_finds_all_types():
    for make in (lambda p: synth.corner_mark(p)[:2], lambda p: synth.center_mark(p)[:2],
                 lambda p: synth.tiled_mark(p)[:2]):
        rate, _ = _hit_rate(make, "auto")
        assert rate >= 0.8


def test_auto_rarely_flags_clean_images():
    flagged = sum(detect(synth.photo(s), "auto").mask.any() for s in range(100, 112))
    assert flagged <= 3


def test_tiled_ignores_clean_images():
    assert all(detect(synth.photo(s), "tiled").confidence == 0 for s in range(100, 112))


def test_detection_returns_full_size_binary_mask():
    img = synth.photo(1, 1600, 1000)  # larger than the detection scale
    marked, _ = synth.corner_mark(img)
    d = detect(marked, "corner")
    assert d.mask.shape == img.shape[:2]
    assert set(np.unique(d.mask)) <= {0, 255}


def test_higher_dilation_grows_mask():
    marked, _ = synth.corner_mark(synth.photo(1))
    small = detect(marked, "corner", DetectParams(dilate_px=0)).mask
    big = detect(marked, "corner", DetectParams(dilate_px=8)).mask
    assert np.count_nonzero(big) > np.count_nonzero(small)


def test_shared_mode_finds_mask_and_alpha():
    marked, _, gt, alpha = synth.shared_set(5)
    wm = detect_shared(marked)
    assert synth.recall(wm.mask, gt) >= 0.9
    assert wm.alpha is not None
    assert abs(float(np.median(wm.alpha[gt > 0])) - 0.4) < 0.1


def test_shared_mode_input_checks():
    marked, *_ = synth.shared_set(2)
    with pytest.raises(ValueError):
        detect_shared(marked)
    with pytest.raises(ValueError):
        detect_shared([synth.photo(1, 100, 100), synth.photo(2, 100, 100), synth.photo(3, 120, 100)])
