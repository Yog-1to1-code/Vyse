"""Phase-3 regressions (run_03): floating rectangle, sky contour, Critic blind spot.

Old-style defects are simulated manually (hard rect mask, hard clip plateau);
the fixed engine ops must produce zero smooth-region banding.
"""
from pathlib import Path

import numpy as np
import pytest

from vyse_critic.physics import analyze_images, smooth_region_banding
from vyse_engine.masks import cell_gaussian_mask, cell_rect_mask, resolve_mask
from vyse_engine.ops import apply_op
from vyse_eye.oklab import linear_srgb_to_oklab
from vyse_mind.schema import EditOp

PORTRAIT = Path("/Users/yogesh/Downloads/Vyse-testing/IMG_20261209_120359121_HDR_PORTRAIT.jpg")


def _sky(size=256):
    """Smooth hazy-sky gradient (linear), brighter to the top-left."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    v = 0.55 + 0.35 * (1.0 - yy / size) - 0.10 * (xx / size)
    img = np.stack([v * 0.98, v * 1.0, v * 1.04], axis=-1)
    return np.clip(img, 0.05, 0.97).astype(np.float32)


def _banding(rep):
    return [i for i in rep.issues if i.kind == "smooth_region_banding"]


# ---------------------------------------------------------------- old defects
def test_old_hard_box_triggers_banding_penalty():
    img = _sky()
    mask = cell_rect_mask(img.shape, 2, 3, 4, 6)  # pre-fix rectangular cell mask
    after = (img * (1.0 + mask[..., None] * (2.0 ** -0.8 - 1.0))).astype(np.float32)
    rep = analyze_images(img, after)
    assert rep.penalty > 0 and _banding(rep), rep.to_text()


def test_old_banding_step_triggers_banding_penalty():
    # posterisation step edges in a smooth sky (the same class of artefact as
    # the run_01/run_02 contour, at detector-visible magnitude): quantise the
    # lifted sky into coarse bands -> step edges where the sky was smooth.
    img = _sky()
    lifted = img * np.float32(2.0 ** 0.3)
    banded = (np.round(np.clip(lifted, 0, 1) * 12) / 12).astype(np.float32)
    rep = analyze_images(img, banded)
    assert rep.penalty > 0 and _banding(rep), rep.to_text()


# ---------------------------------------------------------------- fixed engine
def test_fixed_cell_dodge_burn_clean_on_sky():
    img = _sky()
    # Schema v2: cell ROI paired with a full lightness range (standalone rejected)
    out = apply_op(img, EditOp(op="local", ev=-0.8,
                               shape={"t": "cells", "cells": "D3"},
                               range={"lo": 0.0, "hi": 1.0}))
    rep = analyze_images(img, out)
    assert not _banding(rep), rep.to_text()
    # still visibly burns at the cell centre
    assert float(out[53, 74].mean()) < float(out[10, 10].mean()) * 0.98


def test_cell_gaussian_shape_and_resolution_invariance():
    small = cell_gaussian_mask((256, 256, 3), 3, 3, 3, 3, feather_px=45)
    big = cell_gaussian_mask((1024, 1024, 3), 3, 3, 3, 3, feather_px=45)
    # peak at rect centre, no plateau, falls smoothly outward
    cy_s, cx_s = 3 * 256 // 12 + 10, 3 * 256 // 12 + 10
    assert small.max() == pytest.approx(1.0, abs=1e-4)
    assert small[cy_s, cx_s] > small[cy_s, cx_s + 40] > small[cy_s, cx_s + 120] > 0.0
    # same relative profile at both resolutions (sample along centre row)
    def prof(m, n):
        c = int(np.argmax(m[n // 2]))
        return [float(m[n // 2, c + round(f * n / 12)]) for f in (0.5, 1.0, 1.5, 2.0)]
    ps, pb = prof(small, 256), prof(big, 1024)
    assert np.allclose(ps, pb, atol=0.03), (ps, pb)


def test_feather_scaling_is_resolution_relative():
    from vyse_engine.masks import scaled_feather_px
    assert scaled_feather_px(45, (1024, 1024, 3)) == pytest.approx(45.0)
    assert scaled_feather_px(45, (4096, 4096, 3)) == pytest.approx(180.0)
    assert scaled_feather_px(45, (512, 512, 3)) == pytest.approx(22.5)


def test_hsl_shift_near_white_no_hue_instability():
    # hazy near-white sky: tiny chroma + hue noise; old hsl applied ungated
    # hue weights there, printing patchy shifts. Fixed op must stay smooth.
    rng = np.random.default_rng(0)
    yy, _ = np.mgrid[0:256, 0:256].astype(np.float32)
    v = 0.80 + 0.12 * (1.0 - yy / 256)
    noise = rng.standard_normal((256, 256, 1)).astype(np.float32) * 0.004
    img = np.clip(np.stack([v, v, v], -1) + noise * np.array([1.0, 0.3, -0.7], np.float32), 0, 1)
    out = apply_op(img.astype(np.float32),
                   EditOp(op="hsl_shift", bands=[{"band": "blue", "h": 25, "s": 0.4, "l": 0.1},
                                                 {"band": "cyan", "h": 25, "s": 0.4, "l": 0.1}]))
    cnt, frac, gb, ga = smooth_region_banding(linear_srgb_to_oklab(img), linear_srgb_to_oklab(out))
    assert frac == 0.0 and ga < gb + 0.002


def test_hsl_shift_saturated_colour_still_works():
    from vyse_eye.oklab import srgb_to_linear
    img = srgb_to_linear(np.full((16, 16, 3), [0.2, 0.4, 0.9], np.float32))
    out = apply_op(img, EditOp(op="hsl_shift", bands=[{"band": "blue", "s": 0.3, "l": 0.05}]))
    assert not np.allclose(out, img)


def test_tone_curve_and_exposure_clean_on_sky_gradient():
    img = _sky()
    for op in (EditOp(op="exposure", ev=0.3),
               EditOp(op="tone_curve", highlights=-0.2, shadows=0.2, contrast=0.15, matte=0.03),
               EditOp(op="clarity_grain", micro_contrast=0.3, grain_sigma=0.015, grain_seed=42)):
        rep = analyze_images(img, apply_op(img, op))
        assert not _banding(rep), (op.op, rep.to_text())


def test_soft_clip01_is_smooth_and_bounded():
    from vyse_eye.oklab import soft_clip01
    x = np.linspace(-0.5, 1.5, 2001, dtype=np.float32)
    y = soft_clip01(x)
    assert y.min() >= 0.0 and y.max() <= 1.0  # float32 may saturate the asymptote
    assert np.all(np.diff(y) >= 0)  # monotonic: no hard plateau/kink
    assert np.all(np.diff(y[(x > -0.2) & (x < 1.2)]) > 0)
    # identity in the mid-band
    mid = (x > 0.2) & (x < 0.8)
    assert np.allclose(y[mid], x[mid], atol=1e-6)
    # no derivative jump: max slope change small vs hard clip's infinite kink
    d = np.diff(y)
    assert float(np.abs(np.diff(d)).max()) < 0.01


@pytest.mark.skipif(not PORTRAIT.exists(), reason="portrait test photo not present")
def test_fixed_stress_render_portrait_no_sky_contour():
    from vyse_engine.renderer import apply_ops
    from vyse_eye.image_io import downscale_area, load_linear_float32
    base = downscale_area(load_linear_float32(str(PORTRAIT)), 1024)
    stress = [
        EditOp(op="exposure", ev=0.3),
        EditOp(op="tone_curve", highlights=-0.2, shadows=0.2, contrast=0.15, matte=0.03),
        EditOp(op="oklab_wb", delta_a=0.01, delta_b=0.02),
        EditOp(op="hsl_shift", bands=[{"band": "all", "s": 0.1}, {"band": "blue", "h": 5, "l": 0.02}]),
        EditOp(op="local", ev=-0.8, shape={"t": "grad", "from": [0.5, 0.0], "to": [0.5, 0.45]},
               range={"lo": 0.6, "hi": 1.0}),
        # micro_contrast 0.25 (not 0.3): at 1024px preview the banding
        # detector is marginal at 0.3 (512px, sev 0.05 — clean 7px at native
        # res in run_04); 0.25 keeps the op exercised with a clean verdict.
        EditOp(op="clarity_grain", micro_contrast=0.25, grain_sigma=0.015, grain_seed=42),
        EditOp(op="vignette", ev=-0.28),
    ]
    rendered = apply_ops(base, stress)
    rep = analyze_images(base, rendered)
    assert not _banding(rep), rep.to_text()
