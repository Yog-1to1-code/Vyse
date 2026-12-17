"""All 8 parametric operations (Schema v2.0) in linear-sRGB float32 / Oklab.

Images flow through ops as linear sRGB float32 HxWx3, values may exceed
[0,1] mid-chain (no banding, no premature clipping); only export clips.
Every op takes the image + a validated EditOp and returns a new array.
Canonical execution order lives in renderer.py:
exposure -> oklab_wb -> tone_curve -> hsl_shift -> grade -> local ->
clarity_grain -> vignette.
"""
from __future__ import annotations

import numpy as np

from vyse_engine.masks import gaussian_blur, local_mask, resolve_mask
from vyse_eye.oklab import (linear_srgb_to_oklab, oklab_to_linear_srgb,
                            soft_clip01, smoothstep01)
from vyse_mind.schema import EditOp


def _blend_masked(full: np.ndarray, edited: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = mask[..., None].astype(np.float32, copy=False)
    return ((1.0 - m) * full + m * edited).astype(np.float32, copy=False)


# 1 ---------------------------------------------------------------- exposure
def op_exposure(img: np.ndarray, op: EditOp, inplace: bool = False) -> np.ndarray:
    gain = float(2.0 ** op.ev)
    if op.scope == "global":
        if inplace:
            img *= np.float32(gain)
            return img
        return (img * gain).astype(np.float32, copy=False)
    mask = resolve_mask(op.scope, img, feather_px=op.feather_px)
    return _blend_masked(img, img * gain, mask)


# 2 -------------------------------------------------------------- tone_curve
def _ss(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    """Cubic smoothstep t^2(3-2t) on [e0, e1] — the exact curve used by the
    fit_fivek_v2 mirror (its `ss`). Grade/tone bumps use this for parity."""
    return smoothstep01((x - np.float32(e0)) / np.float32(e1 - e0))


def _tone_curve_L(L: np.ndarray, op: EditOp) -> np.ndarray:
    """Identifiable monotone curve (fit_fivek_v2 parity, exact mirror math):
    y = sigmoid(exp(contrast) * logit(clamp(L)))
        * exp(shadows*(1-ss(0,.5,y)) + highlights*ss(.5,.8,y)*(1-ss(.8,1,y)))
        then matte lift m + (1-m)*y. Pinned f(0.5)=0.5 at contrast=0 bumps=0.
    (a,b) are NOT scaled — chroma preserved absolutely, hue untouched."""
    Lc = np.clip(L, np.float32(1e-4), np.float32(1.0 - 1e-4))
    logit = np.log(Lc / (np.float32(1.0) - Lc))
    y = np.float32(1.0) / (np.float32(1.0) + np.exp(-np.float32(np.exp(op.contrast)) * logit))
    bump = (np.float32(op.shadows) * (np.float32(1.0) - _ss(0.0, 0.5, y))
            + np.float32(op.highlights) * _ss(0.5, 0.8, y) * (np.float32(1.0) - _ss(0.8, 1.0, y)))
    y = y * np.exp(bump)
    if op.matte:
        m = np.float32(op.matte)
        y = m + (np.float32(1.0) - m) * y
    return y.astype(np.float32, copy=False)


def op_tone_curve(img: np.ndarray, op: EditOp) -> np.ndarray:
    lab = linear_srgb_to_oklab(img)
    out = lab.copy()
    out[..., 0] = _tone_curve_L(lab[..., 0], op)
    edited = oklab_to_linear_srgb(out)
    if op.scope == "global":
        return edited
    return _blend_masked(img, edited, resolve_mask(op.scope, img, op.feather_px))


# 3 ---------------------------------------------------------------- oklab_wb
def op_oklab_wb(img: np.ndarray, op: EditOp) -> np.ndarray:
    lab = linear_srgb_to_oklab(img)
    shifted = lab.copy()
    shifted[..., 1] += np.float32(op.delta_a)
    shifted[..., 2] += np.float32(op.delta_b)
    edited = oklab_to_linear_srgb(shifted)
    if op.scope == "global":
        return edited
    return _blend_masked(img, edited, resolve_mask(op.scope, img, op.feather_px))


# 4 --------------------------------------------------------------- hsl_shift
_BAND_ORDER = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "magenta")
_BAND_CENTERS = np.array([30.0, 75.0, 120.0, 165.0, 210.0, 255.0, 300.0, 345.0], np.float32)


def _band_hat(hue_deg: np.ndarray) -> np.ndarray:
    """Triangular weights over the 8 Oklab hue bands (partition of unity),
    shape (..., 8). Exact mirror of fit_fivek_v2.hat."""
    d = (hue_deg[..., None] - _BAND_CENTERS + np.float32(180.0)) % np.float32(360.0) - np.float32(180.0)
    return np.clip(np.float32(1.0) - np.abs(d) / np.float32(45.0), 0.0, None).astype(np.float32, copy=False)


def op_hsl_shift(img: np.ndarray, op: EditOp) -> np.ndarray:
    """Oklab-polar band shift (fit_fivek_v2 parity, exact mirror math).

    Per pixel: hue=atan2(b,a), chroma gate C/(C+0.03) (near-achromatic
    pixels untouched — the Phase-3 hue-instability fix, now in the gated
    form the fitter uses). Bands rotate (a,b) by dh deg, scale chroma by
    exp(ds), shift L by dl; the "all" band adds ungated global s/h/l.
    No internal clipping (Phase-3 preserved; gamut at export shoulder)."""
    lab = linear_srgb_to_oklab(img)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.sqrt(a * a + b * b + np.float32(1e-10))
    hue = (np.degrees(np.arctan2(b, a)) % 360.0).astype(np.float32, copy=False)
    w = _band_hat(hue) * (C / (C + np.float32(0.03)))[..., None]
    dh = np.zeros_like(L); ds = np.zeros_like(L); dl = np.zeros_like(L)
    sat_all = np.float32(0.0); h_all = np.float32(0.0); l_all = np.float32(0.0)
    for bd in (op.bands or []):
        if bd.band == "all":
            sat_all += np.float32(bd.s); h_all += np.float32(bd.h); l_all += np.float32(bd.l)
            continue
        k = _BAND_ORDER.index(bd.band)
        wk = w[..., k]
        dh = dh + wk * np.float32(bd.h)
        ds = ds + wk * np.float32(bd.s)
        dl = dl + wk * np.float32(bd.l)
    sc = np.exp(sat_all + ds)
    th = np.radians(h_all + dh)
    cos_t, sin_t = np.cos(th), np.sin(th)
    out = lab.copy()
    out[..., 0] = L + dl + l_all
    out[..., 1] = (a * cos_t - b * sin_t) * sc
    out[..., 2] = (a * sin_t + b * cos_t) * sc
    edited = oklab_to_linear_srgb(out)
    if op.scope == "global":
        return edited
    return _blend_masked(img, edited, resolve_mask(op.scope, img, op.feather_px))


# 5 ------------------------------------------------------------------- grade
def op_grade(img: np.ndarray, op: EditOp) -> np.ndarray:
    """3-way Oklab split-toning. Partition-of-unity weights over L
    (pv = 0.5 + 0.2*bal) using the cubic `ss` curve — exactly the
    fit_fivek_v2 mirror (bal=0 => ss(.2,.5)/ss(.5,.8)). Each zone shifts
    (a,b) along its hue unit vector by w*c. No internal clipping."""
    lab = linear_srgb_to_oklab(img)
    L = lab[..., 0]
    pv = np.float32(0.5 + 0.2 * op.bal)
    w_sh = np.float32(1.0) - _ss(float(pv - np.float32(0.30)), float(pv), L)
    w_hi = _ss(float(pv), float(pv + np.float32(0.30)), L)
    w_mid = (np.float32(1.0) - w_sh - w_hi).astype(np.float32, copy=False)
    out = lab.copy()
    for wgt, pt in ((w_sh, op.sh), (w_mid, op.mid), (w_hi, op.hi)):
        if pt is None or pt.c == 0.0:
            continue
        rad = np.radians(np.float32(pt.h))
        out[..., 1] += wgt * np.float32(pt.c * np.cos(rad))
        out[..., 2] += wgt * np.float32(pt.c * np.sin(rad))
    edited = oklab_to_linear_srgb(out)
    if op.scope == "global":
        return edited
    return _blend_masked(img, edited, resolve_mask(op.scope, img, op.feather_px))


# 6 ------------------------------------------------------------------- local
def op_local(img: np.ndarray, op: EditOp) -> np.ndarray:
    """Unified local adjustment (replaces local_dodge_burn): linear-light
    gain exp2(ev * M). EV clamps are enforced in schema AND here (engine-side
    defence for model_construct bypasses): rad |ev|<=1.0, non-sem |ev|<=1.5."""
    mask = local_mask(op, img)
    ev = float(op.ev)
    t = op.shape.t if op.shape is not None else "grad"
    cap = 1.0 if t == "rad" else (1.5 if t != "sem" else 3.0)
    ev = max(-cap, min(cap, ev))
    factor = np.exp2(np.float32(ev) * mask)[..., None].astype(np.float32, copy=False)
    return (img * factor).astype(np.float32, copy=False)


# 6 ------------------------------------------------------------ clarity_grain
def op_clarity_grain(img: np.ndarray, op: EditOp) -> np.ndarray:
    lab = linear_srgb_to_oklab(img)
    L = lab[..., 0]
    h_min = min(img.shape[:2])
    sigma = max(1.0, h_min / 200.0)
    blur = gaussian_blur(L, sigma)
    new_L = L + np.float32(op.micro_contrast) * (L - blur)
    if op.grain_sigma > 0:
        rng = np.random.default_rng(int(op.grain_seed))
        # Grain stronger in shadows (film-like), deterministic per seed.
        strength = np.float32(op.grain_sigma) * (1.0 - 0.5 * np.clip(new_L, 0, 1))
        new_L = new_L + rng.standard_normal(L.shape).astype(np.float32, copy=False) * strength
    out = lab.copy(); out[..., 0] = soft_clip01(new_L, knee=0.05)  # no hard L clip kink
    edited = oklab_to_linear_srgb(out)
    if op.scope == "global":
        return edited
    return _blend_masked(img, edited, resolve_mask(op.scope, img, op.feather_px))


# 7 ---------------------------------------------------------------- vignette
def _vignette_profile(h: int, w: int) -> np.ndarray:
    """Mirror profile (fit_fivek_v2.vig_profile): r = hypot(x,y)/sqrt(2) with
    x,y in [-1,1] endpoint-inclusive; ss(0.4, 1.0, r) cubic. Corner r=1."""
    def axis(n):
        if n <= 1:
            return np.zeros(max(n, 1), np.float32)
        return ((np.arange(n, dtype=np.float32) - np.float32((n - 1) / 2.0))
                / np.float32((n - 1) / 2.0)).astype(np.float32, copy=False)
    xs = axis(w); ys = axis(h)
    r = np.hypot(ys[:, None], xs[None, :]) / np.float32(np.sqrt(2.0))
    return _ss(0.4, 1.0, r)


def op_vignette(img: np.ndarray, op: EditOp, inplace: bool = False) -> np.ndarray:
    """EV vignette: factor = exp2(ev * profile). ev<0 darkens corners
    (ev=-1.5 => -1.5 EV at the corners, 0 at centre)."""
    h, w = img.shape[:2]
    prof = _vignette_profile(h, w)
    factor = np.exp2(np.float32(op.ev) * prof)[..., None].astype(np.float32, copy=False)
    if inplace:
        img *= factor
        return img
    return (img * factor).astype(np.float32, copy=False)


OPS = {
    "exposure": op_exposure,
    "tone_curve": op_tone_curve,
    "oklab_wb": op_oklab_wb,
    "hsl_shift": op_hsl_shift,
    "grade": op_grade,
    "local": op_local,
    "clarity_grain": op_clarity_grain,
    "vignette": op_vignette,
}

# Canonical photographic execution order (Schema v2 freeze). Renderer sorts
# plans into this order (stable) so model-emitted order cannot change the
# result — important for training determinism.
CANONICAL_ORDER = ("exposure", "oklab_wb", "tone_curve", "hsl_shift",
                   "grade", "local", "clarity_grain", "vignette")


def apply_op(img: np.ndarray, op: EditOp, inplace: bool = False) -> np.ndarray:
    if op.op not in OPS:
        raise ValueError(f"unknown op {op.op!r}")
    arr = np.asarray(img, dtype=np.float32)
    fn = OPS[op.op]
    if inplace and op.op in ("exposure", "vignette"):
        return fn(arr, op, inplace=True)
    return fn(arr, op).astype(np.float32, copy=False)


__all__ = ["OPS", "apply_op"] + [f"op_{n}" for n in OPS]
