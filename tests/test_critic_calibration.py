"""Mandatory Critic calibration suite (Schema v2 freeze, run_04).

Deterministic synthetic scenes + the real portrait photo, verifying the
gain-field smudge detector's 5 required rows:
  * Gaussian blob 0.25/0.5/1.0 EV (sigma 3-10% frame) -> P >= 0.4 / >= 0.9 / 1.0
  * Graduated filter 1.5 EV                          -> P < 0.05
  * Vignette -1.5 EV at corners                      -> P < 0.05
  * Guided-filter face/skin sem dodge +0.5 EV        -> P < 0.10
  * Global exposure or tone curve                    -> P == 0.0
"""
from pathlib import Path

import numpy as np
import pytest

from vyse_critic.physics import smudge_penalty
from vyse_engine.ops import apply_op
from vyse_eye.oklab import linear_srgb_to_oklab
from vyse_mind.schema import EditOp

PORTRAIT = Path("/Users/yogesh/Downloads/Vyse-testing/IMG_20261209_120359121_HDR_PORTRAIT.jpg")
SIZE = 256


def _flat_sky():
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    v = 0.42 + 0.18 * (1.0 - yy / SIZE)  # gentle smooth gradient (like hazy sky)
    img = np.stack([v * 0.92, v * 0.97, v * 1.08], axis=-1)
    return img.astype(np.float32)


def _P(before, after):
    y0, y1 = before.mean(-1), after.mean(-1)
    l0 = linear_srgb_to_oklab(before)[..., 0]
    return smudge_penalty(y0, y1, l0)[0]


@pytest.mark.parametrize("sigma_frac,amp,min_p", [
    (0.03, 0.25, 0.4), (0.03, 0.5, 0.9), (0.03, 1.0, 1.0),
    (0.05, 0.25, 0.4), (0.05, 0.5, 0.9), (0.05, 1.0, 1.0),
    (0.10, 0.25, 0.4), (0.10, 0.5, 0.9), (0.10, 1.0, 1.0),
])
def test_gaussian_blob_smudge_rows(sigma_frac, amp, min_p):
    img = _flat_sky()
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    s = sigma_frac * SIZE
    blob = np.exp(-0.5 * (((xx - 128) / s) ** 2 + ((yy - 118) / s) ** 2))
    after = img * np.exp2(np.float32(amp) * blob)[..., None]
    assert _P(img, after) >= min_p


def test_graduated_filter_not_smudge():
    img = _flat_sky()
    yy, _ = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    after = img * np.exp2(np.float32(-1.5) * (1.0 - yy / SIZE))[..., None]
    assert _P(img, after) < 0.05
    # and via the engine (grad shape, full-strength at top)
    via_op = apply_op(img, EditOp(op="local", ev=-1.5,
                                  shape={"t": "grad", "from": [0.5, 0.0], "to": [0.5, 0.6]}))
    assert _P(img, via_op) < 0.05


def test_vignette_not_smudge():
    # -1.5 EV at the corners, quadratic falloff (the low-order field the
    # degree-4 subtraction is designed to absorb; r^2 is in the basis).
    img = _flat_sky()
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    dist2 = (xx / (SIZE - 1) - 0.5) ** 2 + (yy / (SIZE - 1) - 0.5) ** 2
    after = img * np.exp2(np.float32(-3.0) * dist2)[..., None]  # -1.5 EV at corners
    assert _P(img, after) < 0.05
    # gentle engine vignette (auto-branch magnitude) also clean
    gentle = apply_op(img, EditOp(op="vignette", amount=-0.15, midpoint=0.65))
    assert _P(img, gentle) < 0.05


def test_global_exposure_and_tone_exactly_zero():
    img = _flat_sky()
    assert _P(img, img * np.float32(2.0 ** 0.5)) == 0.0
    toned = apply_op(img, EditOp(op="tone_curve", shadows=0.3, highlights=-0.25, matte=0.03))
    assert _P(img, toned) == 0.0


def test_guided_skin_dodge_synthetic_face():
    # synthetic face: skin ellipse with eyes/brows (strong original gradients
    # -> smoothness gate suppresses), wall/sky smooth elsewhere
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    img = _flat_sky()
    face = ((xx - 128) / 46) ** 2 + ((yy - 120) / 58) ** 2 < 1.0
    skin = np.array([0.62, 0.42, 0.34], np.float32)  # linear-ish skin tone
    img2 = img.copy(); img2[face] = skin
    # eyes / brows: dark features inside the face
    for cy, cx, ry, rx in ((112, 108, 7, 5), (112, 148, 7, 5), (102, 108, 3, 11), (102, 148, 3, 11)):
        m = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 < 1.0
        img2[m] = [0.08, 0.06, 0.05]
    out = apply_op(img2.astype(np.float32),
                   EditOp(op="local", ev=0.5, shape={"t": "sem", "target": "skin"}))
    assert _P(img2, out) < 0.10


@pytest.mark.skipif(not PORTRAIT.exists(), reason="portrait test photo not present")
def test_real_portrait_rows():
    from vyse_eye.image_io import downscale_area, load_linear_float32
    base = downscale_area(load_linear_float32(str(PORTRAIT)), 512)
    l0 = linear_srgb_to_oklab(base)[..., 0]
    y0 = base.mean(-1)
    # global exposure / tone -> exactly zero smudge
    assert smudge_penalty(y0, (base * np.float32(2.0 ** 0.4)).mean(-1), l0)[0] == 0.0
    toned = apply_op(base, EditOp(op="tone_curve", shadows=0.3, highlights=-0.2))
    assert smudge_penalty(y0, toned.mean(-1), l0)[0] == 0.0
    # guided skin dodge +0.5 EV -> below 0.10
    dodged = apply_op(base, EditOp(op="local", ev=0.5, shape={"t": "sem", "target": "skin"}))
    assert smudge_penalty(y0, dodged.mean(-1), l0)[0] < 0.10
    # injected blob on the real sky still caught
    yy, xx = np.mgrid[0:base.shape[0], 0:base.shape[1]].astype(np.float32)
    s = 0.05 * min(base.shape[:2])
    blob = np.exp(-0.5 * (((xx - base.shape[1] * 0.3) / s) ** 2 + ((yy - base.shape[0] * 0.2) / s) ** 2))
    blobbed = base * np.exp2(np.float32(0.5) * blob)[..., None]
    assert smudge_penalty(y0, blobbed.mean(-1), l0)[0] >= 0.9
