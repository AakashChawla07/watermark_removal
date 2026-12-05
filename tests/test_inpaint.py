import time

import numpy as np
import pytest

import synth
from wmremove import detect_shared, remove
from wmremove.models import is_downloaded


def psnr(a, b, m):
    err = ((a.astype(float) - b.astype(float))[m > 0] ** 2).mean()
    return 10 * np.log10(255 ** 2 / max(err, 1e-9))


@pytest.mark.parametrize("method", ["telea", "ns"])
def test_opencv_improves_masked_area_and_leaves_the_rest(method):
    clean = synth.photo(3)
    marked, gt, _ = synth.center_mark(clean)
    out = remove(marked, gt, method)
    assert psnr(out, clean, gt) > psnr(marked, clean, gt)
    assert (out[gt == 0] == marked[gt == 0]).all()


def test_empty_mask_is_a_copy():
    img = synth.photo(1, 100, 80)
    out = remove(img, np.zeros((80, 100), np.uint8))
    assert (out == img).all() and out is not img


def test_alpha_reversal_beats_inpainting():
    marked, clean, gt, _ = synth.shared_set(6)
    wm = detect_shared(marked)
    alpha = psnr(remove(marked[0], wm.mask, "alpha", wm=wm), clean[0], gt)
    telea = psnr(remove(marked[0], wm.mask, "telea"), clean[0], gt)
    assert alpha > telea


def test_alpha_without_a_model_falls_back_to_telea():
    marked, gt = synth.corner_mark(synth.photo(2))
    assert (remove(marked, gt, "alpha") == remove(marked, gt, "telea")).all()


def test_opencv_speed_on_2k_image():
    """NFR-2: OpenCV removal of a 2000x2000 image takes under 3 s."""
    marked, gt = synth.corner_mark(synth.photo(5, 2000, 2000))
    start = time.perf_counter()
    remove(marked, gt, "telea")
    assert time.perf_counter() - start < 3


@pytest.mark.lama
@pytest.mark.skipif(not is_downloaded(), reason="LaMa model not downloaded")
@pytest.mark.parametrize("make", [
    lambda p: synth.corner_mark(p)[:2],  # crop path
    lambda p: synth.tiled_mark(p, period=(120, 80))[:2],  # large mask: grid path
])
def test_lama_improves_and_leaves_the_rest(make):
    clean = synth.photo(4, 900, 600)
    marked, gt = make(clean)
    out = remove(marked, gt, "lama")
    assert psnr(out, clean, gt) > psnr(marked, clean, gt)
    assert (out[gt == 0] == marked[gt == 0]).all()


class FakeSession:
    """Stands in for the model: returns the input and counts the runs."""
    runs = 0

    class _Input:
        def __init__(self, name):
            self.name = name

    def get_inputs(self):
        return [self._Input("image"), self._Input("mask")]

    def run(self, _, feeds):
        self.runs += 1
        return [feeds["image"] * 255.0]


def test_lama_model_runs_stay_bounded_on_2k_tiled_mark():
    from wmremove.inpaint.lama import inpaint
    marked, gt = synth.tiled_mark(synth.photo(4, 2560, 1440))[:2]
    session = FakeSession()
    inpaint(marked, gt, session)
    assert session.runs <= 24


def test_lama_covers_large_solid_and_wide_regions():
    from wmremove.inpaint import lama
    img = np.full((600, 900, 3), 120, np.uint8)
    mask = np.zeros((600, 900), np.uint8)
    mask[100:500, 50:850] = 255  # wider than the image is tall

    seen = []
    real_run = lama._run

    def spy(session, crop, m):
        seen.append(np.count_nonzero(m))
        return np.full_like(crop, 7)

    lama._run = spy
    try:
        out = lama.inpaint(img, mask, FakeSession())
    finally:
        lama._run = real_run
    assert len(seen) == 1  # one crop, with context, not tiles inside the solid area
    assert (out[mask > 0] == 7).all() and (out[mask == 0] == 120).all()
