import numpy as np
import pytest

import remove_wm
import synth
from wmremove.io import load_image, save_image, save_mask


@pytest.fixture
def corner_image(tmp_path):
    marked, gt = synth.corner_mark(synth.photo(2, 800, 600))
    path = tmp_path / "in.png"
    save_image(path, marked)
    return path, marked, gt


def test_remove_single_file(corner_image, tmp_path):
    path, marked, _ = corner_image
    out = tmp_path / "out.png"
    assert remove_wm.main(["remove", str(path), str(out)]) == 0
    result = load_image(out)[0]
    assert result.shape == marked.shape and not (result == marked).all()


def test_manual_mask_changes_only_masked_pixels(corner_image, tmp_path):
    path, marked, _ = corner_image
    m = np.zeros(marked.shape[:2], np.uint8)
    m[100:150, 100:200] = 255
    save_mask(tmp_path / "m.png", m)
    out = tmp_path / "out.png"
    assert remove_wm.main(["remove", str(path), str(out), "--mask", str(tmp_path / "m.png")]) == 0
    result = load_image(out)[0]
    assert (result[m == 0] == marked[m == 0]).all()


def test_folder_batch_keeps_structure_and_reports_failures(tmp_path):
    src = tmp_path / "src"
    (src / "sub").mkdir(parents=True)
    save_image(src / "a.png", synth.corner_mark(synth.photo(1, 800, 600))[0])
    save_image(src / "sub" / "b.png", synth.corner_mark(synth.photo(2, 800, 600))[0])
    (src / "broken.png").write_bytes(b"not an image")
    code = remove_wm.main(["remove", str(src), str(tmp_path / "dst")])
    assert code == 1  # the broken file is a failure, the others still finish
    assert (tmp_path / "dst" / "a.png").exists() and (tmp_path / "dst" / "sub" / "b.png").exists()


def test_existing_output_needs_overwrite(corner_image, tmp_path):
    path, *_ = corner_image
    out = tmp_path / "out.png"
    out.write_bytes(b"keep me")
    assert remove_wm.main(["remove", str(path), str(out)]) == 1
    assert out.read_bytes() == b"keep me"
    assert remove_wm.main(["remove", str(path), str(out), "--overwrite"]) == 0


def test_shared_mode_with_alpha(tmp_path):
    marked, clean, gt, _ = synth.shared_set(4)
    src = tmp_path / "src"
    for i, im in enumerate(marked):
        save_image(src / f"{i}.png", im)
    code = remove_wm.main(["remove", str(src), str(tmp_path / "dst"), "--mode", "shared",
                           "--method", "alpha", "--save-masks", str(tmp_path / "masks")])
    assert code == 0
    assert len(list((tmp_path / "dst").glob("*.png"))) == 4
    assert (tmp_path / "masks" / "shared_mask.png").exists()
    result = load_image(tmp_path / "dst" / "0.png")[0]
    err = lambda a: np.abs(a.astype(float) - clean[0].astype(float))[gt > 0].mean()
    assert err(result) < err(marked[0])


def test_shared_mode_needs_three_images(corner_image, tmp_path):
    path, *_ = corner_image
    assert remove_wm.main(["remove", str(path), str(tmp_path / "o.png"), "--mode", "shared"]) == 2


def test_detect_writes_only_a_mask(corner_image, tmp_path):
    path, *_ = corner_image
    out = tmp_path / "mask.png"
    assert remove_wm.main(["detect", str(path), str(out), "--mode", "corner"]) == 0
    assert out.exists()


def test_missing_input_is_a_usage_error(tmp_path):
    assert remove_wm.main(["remove", str(tmp_path / "nope.png"), str(tmp_path / "o.png")]) == 2


def test_parallel_jobs(tmp_path):
    src = tmp_path / "src"
    for i in range(3):
        save_image(src / f"{i}.png", synth.corner_mark(synth.photo(i + 1, 800, 600))[0])
    assert remove_wm.main(["remove", str(src), str(tmp_path / "dst"), "--jobs", "2"]) == 0
    assert len(list((tmp_path / "dst").glob("*.png"))) == 3


def test_save_masks_in_detection_mode(corner_image, tmp_path):
    path, *_ = corner_image
    code = remove_wm.main(["remove", str(path), str(tmp_path / "out.png"), "--mode", "corner",
                           "--save-masks", str(tmp_path / "masks")])
    assert code == 0
    assert (tmp_path / "masks" / "out.png").exists()
