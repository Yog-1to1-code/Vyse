"""Engine <-> fit_fivek_v2 mirror parity (run_05).

The torch mirror cannot run on the lean Mac, so this test carries an
independent NumPy transcription of fit_fivek_v2.render() (same formulas,
transcribed from training/fit_fivek_v2.py) and asserts the real NumPy
engine agrees to mean Oklab dE x100 < 0.3 over random quantized plans.
On Colab, `fit_fivek_v2.py --parity-check` additionally verifies the
actual torch mirror (test_fit_fivek_v2.py, skipped without torch).
"""
import numpy as np
import pytest

from vyse_engine.renderer import apply_ops
from vyse_eye.oklab import (linear_srgb_to_oklab, oklab_to_linear_srgb,
                            soft_shoulder_high, srgb_to_linear)
from vyse_mind.schema import quantize_ops

CENTERS = np.array([30, 75, 120, 165, 210, 255, 300, 345], np.float32)
BANDS = ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "magenta"]


def _ss(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return (t * t * (3 - 2 * t)).astype(np.float32, copy=False)


def _mirror_render(lin, ops):
    """Transcription of fit_fivek_v2.render() for one Schema-v2 plan (numpy)."""
    x = lin.copy()
    # canonical order subset used by the fitter: exposure, wb, tone, hsl, grade, vignette
    for o in ops:
        if o["op"] == "exposure":
            x = x * np.float32(2.0 ** o.get("ev", 0.0))
    lab = linear_srgb_to_oklab(x)
    L, a, b = lab[..., 0].copy(), lab[..., 1].copy(), lab[..., 2].copy()
    for o in ops:
        if o["op"] == "oklab_wb":
            a = a + np.float32(o.get("delta_a", 0.0)); b = b + np.float32(o.get("delta_b", 0.0))
    for o in ops:
        if o["op"] == "tone_curve":
            Lc = np.clip(L, np.float32(1e-4), np.float32(1 - 1e-4))
            y = 1.0 / (1.0 + np.exp(-np.float32(np.exp(o.get("contrast", 0.0))) * np.log(Lc / (1 - Lc))))
            y = (y * np.exp(np.float32(o.get("shadows", 0.0)) * (1 - _ss(0.0, 0.5, y))
                            + np.float32(o.get("highlights", 0.0)) * _ss(0.5, 0.8, y) * (1 - _ss(0.8, 1.0, y)))).astype(np.float32)
            m = np.float32(o.get("matte", 0.0))
            L = (m + (1 - m) * y).astype(np.float32, copy=False)
    for o in ops:
        if o["op"] == "hsl_shift":
            C = np.sqrt(a * a + b * b + np.float32(1e-10))
            hue = (np.degrees(np.arctan2(b, a)) % 360).astype(np.float32)
            d = (hue[..., None] - CENTERS + 180) % 360 - 180
            w = np.clip(1 - np.abs(d) / 45, 0, None) * (C / (C + np.float32(0.03)))[..., None]
            dh = np.zeros_like(L); ds = np.zeros_like(L); dl = np.zeros_like(L)
            sat_all = h_all = l_all = 0.0
            for bd in o.get("bands", []):
                if bd["band"] == "all":
                    sat_all += bd.get("s", 0.0); h_all += bd.get("h", 0.0); l_all += bd.get("l", 0.0)
                else:
                    k = BANDS.index(bd["band"])
                    dh += w[..., k] * bd.get("h", 0.0); ds += w[..., k] * bd.get("s", 0.0); dl += w[..., k] * bd.get("l", 0.0)
            sc = np.exp(np.float32(sat_all) + ds); th = np.radians(np.float32(h_all) + dh)
            a, b = (a * np.cos(th) - b * np.sin(th)) * sc, (a * np.sin(th) + b * np.cos(th)) * sc
            L = L + dl + np.float32(l_all)
    for o in ops:
        if o["op"] == "grade":
            pv = np.float32(0.5 + 0.2 * o.get("bal", 0.0))
            wsh = 1 - _ss(float(pv - 0.3), float(pv), L); whi = _ss(float(pv), float(pv + 0.3), L)
            wmid = 1 - wsh - whi
            for wgt, pt in ((wsh, o.get("sh")), (wmid, o.get("mid")), (whi, o.get("hi"))):
                if pt and pt.get("c"):
                    r = np.radians(np.float32(pt["h"]))
                    a = a + wgt * np.float32(pt["c"] * np.cos(r)); b = b + wgt * np.float32(pt["c"] * np.sin(r))
    out = oklab_to_linear_srgb(np.stack([L, a, b], -1))
    h, w = lin.shape[:2]
    for o in ops:
        if o["op"] == "vignette":
            ys = np.linspace(-1, 1, h, dtype=np.float32); xs = np.linspace(-1, 1, w, dtype=np.float32)
            r = np.hypot(ys[:, None], xs[None, :]) / np.float32(np.sqrt(2.0))
            out = out * np.exp2(np.float32(o.get("ev", 0.0)) * _ss(0.4, 1.0, r))[..., None]
    # mirror soft_clip(k=0.85) == soft_shoulder_high(knee=0.15)
    return soft_shoulder_high(out, knee=0.15)


def _test_image(rng):
    H = W = 96
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    gamma = np.stack([xx / W, yy / H, (xx + yy) / (H + W)], -1)
    gamma[10:40, 10:40] = [0.9, 0.1, 0.1]; gamma[10:40, 55:85] = [0.1, 0.85, 0.2]
    gamma[55:85, 10:40] = [0.15, 0.2, 0.95]; gamma[55:85, 55:85] = [0.95, 0.9, 0.15]
    gamma = np.clip(gamma * (0.6 + 0.3 * rng.random((H, W, 1))) + rng.random((H, W, 3)) * 0.05, 0, 1)
    return srgb_to_linear(gamma.astype(np.float32))


def _plans(rng):
    import random as _r
    r = _r.Random(99)
    plans = [
        [{"op": "exposure", "ev": 0.7}],
        [{"op": "tone_curve", "contrast": 0.4, "shadows": 0.2, "highlights": -0.15, "matte": 0.04}],
        [{"op": "hsl_shift", "bands": [{"band": "all", "s": 0.25}, {"band": "blue", "h": 10, "s": 0.2, "l": 0.03}]}],
        [{"op": "grade", "sh": {"h": 205, "c": 0.03}, "mid": {"h": 90, "c": 0.01}, "hi": {"h": 55, "c": 0.025}, "bal": 0.4}],
        [{"op": "vignette", "ev": -0.8}],
        [{"op": "exposure", "ev": -0.5}, {"op": "tone_curve", "contrast": -0.3, "matte": 0.06},
         {"op": "grade", "sh": {"h": 220, "c": 0.04}, "bal": -0.5}, {"op": "vignette", "ev": 0.3}],
    ]
    while len(plans) < 24:
        ops = []
        if r.random() < .7: ops.append({"op": "exposure", "ev": round(r.uniform(-1, 1) * 10) / 10})
        if r.random() < .5: ops.append({"op": "oklab_wb", "delta_a": round(r.uniform(-.04, .04), 3), "delta_b": round(r.uniform(-.05, .05), 3)})
        if r.random() < .7: ops.append({"op": "tone_curve", "contrast": round(r.uniform(-.5, .5) * 20) / 20,
                                        "shadows": round(r.uniform(-.25, .25), 2), "highlights": round(r.uniform(-.25, .25), 2),
                                        "matte": round(r.uniform(0, .06), 2)})
        if r.random() < .6:
            bands = ([{"band": "all", "s": round(r.uniform(-.3, .3), 2)}] if r.random() < .5 else []) + \
                    [{"band": n, "h": round(r.uniform(-20, 20) / 5) * 5, "s": round(r.uniform(-.3, .3), 2),
                      "l": round(r.uniform(-.06, .06), 2)} for n in r.sample(BANDS, r.randint(0, 3))]
            if bands: ops.append({"op": "hsl_shift", "bands": bands})
        if r.random() < .5:
            ops.append({"op": "grade", "sh": {"h": round(r.uniform(0, 360) / 5) * 5 % 360, "c": round(r.uniform(0, .05), 2)},
                        "hi": {"h": round(r.uniform(0, 360) / 5) * 5 % 360, "c": round(r.uniform(0, .05), 2)},
                        "bal": round(r.uniform(-.6, .6), 2)})
        if r.random() < .5: ops.append({"op": "vignette", "ev": round(r.uniform(-1.2, .4) * 10) / 10})
        plans.append(ops or [{"op": "exposure", "ev": 0.2}])
    return [quantize_ops(p) for p in plans]


def test_engine_mirror_parity():
    rng = np.random.default_rng(3)
    des = []
    for plan in _plans(rng):
        img = _test_image(rng)
        eng = soft_shoulder_high(apply_ops(img, plan), knee=0.15)
        mir = _mirror_render(img, plan)
        d = linear_srgb_to_oklab(mir) - linear_srgb_to_oklab(eng)
        des.append(float((100 * np.sqrt((d * d).sum(-1))).mean()))
    assert float(np.mean(des)) < 0.3, des
