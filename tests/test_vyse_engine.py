import numpy as np
import pytest

from vyse_engine.ops import OPS, apply_op
from vyse_mind.schema import EditOp, parse_mind_response


def flat(v=0.25):
    return np.full((32, 32, 3), v, np.float32)


def test_all_ops_exist():
    assert set(OPS) == {"exposure", "tone_curve", "oklab_wb", "hsl_shift",
                        "grade", "local", "clarity_grain", "vignette"}


def test_exposure_doubles():
    out = apply_op(flat(), EditOp(op="exposure", ev=1.0))
    assert float(out.mean()) == pytest.approx(0.5, abs=1e-5)


def test_tone_curve_shadows_lift():
    img = flat(0.1)
    out = apply_op(img, EditOp(op="tone_curve", shadows=0.5))
    assert float(out.mean()) > 0.1
    out2 = apply_op(img, EditOp(op="tone_curve", highlights=-0.5))
    assert float(out2.mean()) <= 0.1 + 1e-6


def test_oklab_wb_warms():
    out = apply_op(flat(0.4), EditOp(op="oklab_wb", delta_b=0.05))
    from vyse_eye.oklab import linear_srgb_to_oklab
    b_after = float(linear_srgb_to_oklab(out)[..., 2].mean())
    b_before = float(linear_srgb_to_oklab(flat(0.4))[..., 2].mean())
    assert b_after > b_before + 0.03


def test_local_cells_with_range():
    # Schema v2: cells shape is an ROI prior — valid when paired with a
    # lightness range (standalone cells are rejected, tested in Phase-4).
    img = flat(0.2)
    out = apply_op(img, EditOp(op="local", ev=1.0,
                               shape={"t": "cells", "cells": "A1"},
                               range={"lo": 0.0, "hi": 1.0}))
    # elliptical Gaussian ROI peaks at the cell centre (~ (1,1) on 32px)
    assert float(out[1, 1].mean()) > float(out[-1, -1].mean()) + 0.05


def test_grade_and_matte():
    img = flat(0.4)
    out = apply_op(img, EditOp(op="grade", sh={"h": 205, "c": 0.03}, hi={"h": 55, "c": 0.025}))
    assert np.isfinite(out).all() and not np.allclose(out, img)
    dark = flat(0.02)
    lifted = apply_op(dark, EditOp(op="tone_curve", matte=0.05))
    assert float(lifted.mean()) > float(dark.mean()) + 0.005  # black lift applied


def test_vignette_darkens_corners():
    out = apply_op(flat(0.5), EditOp(op="vignette", amount=-0.5, midpoint=0.3))
    assert float(out[0, 0].mean()) < float(out[16, 16].mean())


def test_clarity_grain_deterministic_and_changes():
    img = np.tile(np.linspace(0, 1, 32, np.float32)[:, None, None], (1, 32, 1)).repeat(3, 2)
    op = EditOp(op="clarity_grain", micro_contrast=0.5, grain_sigma=0.02, grain_seed=7)
    a, b = apply_op(img, op), apply_op(img, op)
    assert np.array_equal(a, b)
    assert not np.allclose(a, img)


def test_hsl_shift_all_hue_segments():
    # regression: _hsl_to_rgb crashed on segments with scalar-0 channels (audit run_01)
    from vyse_eye.oklab import srgb_to_linear
    colors = np.array([[1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1], [1, 0, 1]], np.float32)
    img = srgb_to_linear(np.tile(colors[None, :, :], (4, 1, 1)).repeat(4, 0)).astype(np.float32)
    out = apply_op(img, EditOp(op="hsl_shift", hue_center=210, delta_h=10, delta_s=0.2, delta_l=0.05))
    assert out.shape == img.shape and np.isfinite(out).all()
    assert not np.allclose(out, img)


def test_schema_parser():
    text = """<vision>warm portrait</vision><critique>face dark</critique>
<edit_ops>[{"op":"exposure","ev":0.5}]</edit_ops>"""
    plan = parse_mind_response(text)
    assert plan.edit_ops[0].ev == 0.5
    with pytest.raises(ValueError):
        parse_mind_response("<vision>only</vision>")
    with pytest.raises(Exception):
        EditOp(op="exposure", ev=99)
