"""Regression tests from the Phase-1 real-photo audit (run_01)."""
import numpy as np
import pytest
from PIL import Image

from vyse_eye.compiler import encode_image_ir
from vyse_eye.image_io import load_srgb_float32


def _save_oriented(path, orientation, size=(6, 3)):
    # left half red, right half blue in stored (physical) pixels
    arr = np.zeros((size[1], size[0], 3), np.uint8)
    arr[:, : size[0] // 2] = [255, 0, 0]
    arr[:, size[0] // 2:] = [0, 0, 255]
    img = Image.fromarray(arr)
    exif = img.getexif()
    exif[274] = orientation
    img.save(path, exif=exif)


def test_exif_orientation_6_transposed(tmp_path):
    p = tmp_path / "phone.jpg"
    _save_oriented(p, 6, size=(6, 3))  # stored W=6,H=3; EXIF 6 -> display W=3,H=6
    out = load_srgb_float32(str(p))
    assert out.shape == (6, 3, 3)  # (H,W,C) after transpose


def test_exif_orientation_1_unchanged(tmp_path):
    p = tmp_path / "normal.jpg"
    _save_oriented(p, 1, size=(6, 3))
    assert load_srgb_float32(str(p)).shape == (3, 6, 3)


def test_rgba_and_grayscale_inputs(tmp_path):
    rgba = tmp_path / "a.png"
    Image.fromarray(np.dstack([np.full((8, 8), 200, np.uint8)] * 3 + [np.full((8, 8), 128, np.uint8)]).astype(np.uint8), "RGBA").save(rgba)
    assert load_srgb_float32(str(rgba)).shape == (8, 8, 3)
    gray = tmp_path / "g.jpg"
    Image.fromarray(np.full((8, 8), 128, np.uint8)).convert("L").save(gray)
    assert load_srgb_float32(str(gray)).shape == (8, 8, 3)


def test_large_image_analysis_downscale():
    img = np.tile(np.linspace(0, 1, 3000, np.float32)[None, :, None], (2000, 1, 3)).astype(np.float32)
    ir = encode_image_ir(img, format="v1")
    assert (ir.width, ir.height) == (3000, 2000)          # original dims reported
    assert "analysis 1024x682" in ir.text                 # telemetry at capped res
    assert ir.grid.cells.shape == (16, 16, 4)
    assert float(ir.telemetry.zone_pct.sum()) == pytest.approx(100.0, abs=0.1)
