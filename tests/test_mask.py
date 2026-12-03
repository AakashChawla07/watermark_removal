import numpy as np

from wmremove.io import encode_image, load_image, load_mask, save_mask
from wmremove.mask import combine, components, dilate, overlay, rescale


def _mask(h=50, w=80):
    m = np.zeros((h, w), np.uint8)
    m[10:20, 10:30] = 255
    return m


def test_combine_adds_then_subtracts():
    add = np.zeros((50, 80), np.uint8)
    add[30:40, 40:50] = 255
    sub = np.zeros((50, 80), np.uint8)
    sub[10:15, 10:30] = 255
    out = combine(_mask(), add, sub)
    assert out[35, 45] == 255  # added
    assert out[12, 20] == 0  # subtracted
    assert out[17, 20] == 255  # kept


def test_rescale_stays_binary_and_keeps_size():
    out = rescale(_mask(), (100, 160))
    assert out.shape == (100, 160)
    assert set(np.unique(out)) <= {0, 255}
    assert out[30, 40] == 255


def test_mask_roundtrip(tmp_path):
    save_mask(tmp_path / "m.png", _mask())
    assert (load_mask(tmp_path / "m.png") == _mask()).all()
    assert load_mask(tmp_path / "m.png", (100, 160)).shape == (100, 160)


def test_components_merges_overlaps_and_pads():
    m = _mask()
    m[10:20, 32:40] = 255  # close enough to merge once padded
    m[40:45, 70:75] = 255
    boxes = components(m, pad=3)
    assert len(boxes) == 2
    assert (7, 7, 43, 23) in boxes


def test_dilate_and_overlay():
    assert np.count_nonzero(dilate(_mask(), 2)) > np.count_nonzero(_mask())
    img = np.full((50, 80, 3), 100, np.uint8)
    out = overlay(img, _mask())
    assert (out[0, 0] == img[0, 0]).all() and not (out[15, 15] == img[15, 15]).all()


def test_alpha_channel_survives_png_roundtrip():
    bgr = np.full((20, 30, 3), 90, np.uint8)
    alpha = np.full((20, 30), 255, np.uint8)
    alpha[0, 0] = 0
    out_bgr, out_alpha = load_image(encode_image(bgr, alpha, "png"))
    assert (out_alpha == alpha).all() and (out_bgr == bgr).all()
