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
                            soft_clip01, smoothstep01, ss5)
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
def _tone_lut_delta(L: np.ndarray, op: EditOp) -> np.ndarray:
    """Additive Oklab-L delta from zone weights (Gaussian bumps + endpoints)."""
    def bump(centre, width):
        return np.exp(-((L - centre) ** 2) / (2 * width ** 2))
    # Semantics: every parameter is signed lift(+)/darken(-) for its zone.
    delta = (
        0.22 * op.shadows * bump(0.22, 0.16)
        + 0.22 * op.highlights * bump(0.78, 0.16)
        + 0.12 * op.whites * (L ** 4)
        + 0.12 * op.blacks * ((1.0 - L) ** 4)
    )
    return delta.astype(np.float32, copy=False)


def op_tone_curve(img: np.ndarray, op: EditOp) -> np.ndarray:
    lab = linear_srgb_to_oklab(img)
    L = lab[..., 0]
    # Phase-3: soft shoulder instead of hard clip — a hard L clip (and the old
    # hard ratio cap) puts a C1 kink in smooth skies. Ratio is regularised
    # ((newL+e)/(L+e)) so near-blacks don't get chroma amplified by a 1/L term;
    # hue angle is preserved exactly (a,b scaled by the same factor).
    new_L = soft_clip01(L + _tone_lut_delta(L, op), knee=0.05)
    if op.matte:  # Schema-v2 black lift: out = m + (1-m)*curve(L); strictly monotone for m<1
        m = np.float32(op.matte)
        new_L = m + (np.float32(1.0) - m) * new_L
    ratio = (new_L + np.float32(0.02)) / (L + np.float32(0.02))
    ratio = (0.4 + 2.1 * soft_clip01((ratio - 0.4) / 2.1, knee=0.08)).astype(np.float32, copy=False)
    out = lab.copy()
    out[..., 0] = new_L
    out[..., 1] *= ratio; out[..., 2] *= ratio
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
def _rgb_to_hsl(rgb: np.ndarray):
    """Vectorised RGB->HSL on gamma-encoded float values. Returns H(deg),S,L."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(axis=-1), rgb.min(axis=-1)
    L = (mx + mn) / 2.0
    d = mx - mn
    S = np.where(d == 0, 0.0, d / np.maximum(1.0 - np.abs(2 * L - 1), 1e-9))
    S = np.clip(S, 0.0, 1.0)
    H = np.zeros_like(L)
    nz = d > 0
    idx = (mx == r) & nz; H[idx] = (60.0 * (((g - b) / np.maximum(d, 1e-9)) % 6.0))[idx]
    idx = (mx == g) & nz; H[idx] = (60.0 * (((b - r) / np.maximum(d, 1e-9)) + 2.0))[idx]
    idx = (mx == b) & nz; H[idx] = (60.0 * (((r - g) / np.maximum(d, 1e-9)) + 4.0))[idx]
    return H, S, L


def _hsl_to_rgb(H, S, L):
    C = (1.0 - np.abs(2 * L - 1)) * S
    X = C * (1.0 - np.abs((H / 60.0) % 2.0 - 1.0))
    m = L - C / 2.0
    rgb = np.zeros(H.shape + (3,), np.float32)
    seg = (H // 60.0).astype(int) % 6
    table = [(C, X, 0), (X, C, 0), (0, C, X), (0, X, C), (X, 0, C), (C, 0, X)]
    for i, comps in enumerate(table):
        sel = seg == i
        if not sel.any():
            continue
        for ch, val in enumerate(comps):
            # table mixes arrays (C/X) with scalar 0; broadcast scalars first
            # (audit bug: `0[sel]` raised TypeError on any image hitting those segments)
            v = np.full(H.shape, float(val), np.float32) if np.isscalar(val) else val
            rgb[..., ch][sel] = v[sel]
    return (rgb + m[..., None]).astype(np.float32, copy=False)


def op_hsl_shift(img: np.ndarray, op: EditOp) -> np.ndarray:
    from vyse_eye.oklab import linear_to_srgb, srgb_to_linear

    # Phase-3 (run_03 sky-contour fix): the old code hard-clipped its input
    # (`clip(img,0,None)`) and output (`clip(edited_gamma,0,1)`) to [0,1].
    # After an exposure/wb lift, 4.6% of portrait pixels exceed 1.0; hsl_shift
    # flattened them into a plateau *inside* the chain, and the plateau's
    # wavy iso-boundary is the jagged sky contour seen in run_01/run_02.
    # Now: soft shoulders in/out (C-infinity), so >1 excursions compress
    # smoothly instead of clipping. Additionally the hue weight is gated by
    # saturation (smoothstep): near-white/achromatic pixels have meaningless
    # hue angles (H jumps between channels as max/min swap), and the old
    # ungated weight turned that noise into patchy lightness/saturation
    # shifts in hazy skies.
    gamma = soft_clip01(linear_to_srgb(img), knee=0.06)  # HSL on display values, no hard clip
    H, S, L = _rgb_to_hsl(gamma)
    diff = np.abs(((H - op.hue_center + 180.0) % 360.0) - 180.0)
    w_hue = np.exp(-(diff ** 2) / (2 * 60.0 ** 2)).astype(np.float32, copy=False)  # 60deg falloff
    chroma_gate = smoothstep01((S - np.float32(0.02)) / np.float32(0.10))  # 0 at S<=.02, 1 at S>=.12
    w = w_hue * chroma_gate
    H2 = (H + w * op.delta_h) % 360.0
    S2 = soft_clip01(S * (1.0 + w * op.delta_s), knee=0.06)
    L2 = soft_clip01(L + w * op.delta_l * 0.5, knee=0.06)
    edited_gamma = _hsl_to_rgb(H2.astype(np.float32, copy=False), S2.astype(np.float32, copy=False), L2.astype(np.float32, copy=False))
    edited = srgb_to_linear(soft_clip01(edited_gamma, knee=0.06))
    if op.scope == "global":
        return edited
    return _blend_masked(img, edited, resolve_mask(op.scope, img, op.feather_px))


# 5 ------------------------------------------------------------------- grade
def op_grade(img: np.ndarray, op: EditOp) -> np.ndarray:
    """3-way Oklab split-toning. Partition-of-unity C2 smootherstep weights
    over L (pv = 0.5 + 0.2*bal); each zone shifts (a,b) along its hue unit
    vector by w*c. No internal clipping — gamut handled by the export
    soft shoulder, per Phase-3."""
    lab = linear_srgb_to_oklab(img)
    L = lab[..., 0]
    pv = np.float32(0.5 + 0.2 * op.bal)
    w_sh = np.float32(1.0) - ss5(pv - np.float32(0.30), pv, L)
    w_hi = ss5(pv, pv + np.float32(0.30), L)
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
def op_vignette(img: np.ndarray, op: EditOp, inplace: bool = False) -> np.ndarray:
    # Broadcast-axis distance: one HxW float32 buffer, reused in-place (Phase-2 RSS cut).
    h, w = img.shape[:2]
    xs = ((np.arange(w, dtype=np.float32) - (w - 1) / 2.0) / max(w / 2.0, 1.0)) ** 2
    ys = ((np.arange(h, dtype=np.float32) - (h - 1) / 2.0) / max(h / 2.0, 1.0)) ** 2
    dist = ys[:, None] + xs[None, :]
    dist *= np.float32(0.5 + 0.5 * op.roundness)
    np.sqrt(dist, out=dist)
    dist -= np.float32(op.midpoint)
    dist /= np.float32(max(1.0 - op.midpoint, 1e-6))
    np.clip(dist, 0.0, 1.0, out=dist)
    dist *= dist * (3.0 - 2.0 * dist)  # smoothstep falloff in-place
    dist *= np.float32(op.amount)
    dist += 1.0
    if inplace:
        img *= dist[..., None]
        return img
    return (img * dist[..., None]).astype(np.float32, copy=False)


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
