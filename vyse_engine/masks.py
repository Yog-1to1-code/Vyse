"""Soft-mask construction + Gaussian feathering (float32, halo-aware).

Scopes: ``global`` (all-ones), ``cell_B2`` / ``cell_D4-E5`` (12x12 grid cells, A-L/1-12),
or a named semantic mask from vyse_eye.layers.

Phase-3 fix (run_03): cell scopes are **elliptical radial Gaussian masks**
(Lightroom Radial-Filter style), never hard rectangles. Sigma is proportional
to the cell/rect size, and ``feather_px`` is scaled by image resolution
(reference: 1024px long edge), so a local edit has the identical *relative*
falloff on a 512px preview and a 12MP native render. Semantic masks keep the
Gaussian-blur feather, also resolution-scaled; ``feather_px=0`` there still
means a hard edge (the Critic's mask-edge detector exists to catch it).
"""
from __future__ import annotations

import numpy as np

from vyse_eye.oklab import ss5


def gaussian_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur (float32), sigma in pixels. Uses cv2 if present."""
    if sigma <= 0.05:
        return arr.astype(np.float32, copy=False)
    try:
        import cv2

        return cv2.GaussianBlur(arr.astype(np.float32, copy=False), (0, 0), sigmaX=float(sigma)).astype(np.float32, copy=False)
    except Exception:
        # numpy fallback: simple separable kernel
        radius = max(1, int(3 * sigma))
        x = np.arange(-radius, radius + 1, dtype=np.float32)
        k = np.exp(-(x ** 2) / (2 * sigma ** 2)); k /= k.sum()
        out = arr.astype(np.float32, copy=False)
        for axis in (0, 1):
            out = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), axis, out)
        return out.astype(np.float32, copy=False)


def cell_rect_bounds(shape, row0, col0, row1, col1):
    """(y0, y1, x0, x1) pixel bounds of a 12x12 cell rect (exclusive ends)."""
    h, w = shape[:2]
    y0, y1 = int(row0 * h / 12), max(int((row1 + 1) * h / 12), int(row0 * h / 12) + 1)
    x0, x1 = int(col0 * w / 12), max(int((col1 + 1) * w / 12), int(col0 * w / 12) + 1)
    return y0, y1, x0, x1


def cell_rect_mask(shape, row0, col0, row1, col1) -> np.ndarray:
    """Hard rectangle (legacy). Kept for detectors/tests that must *simulate*
    the pre-fix behaviour; engine cell scopes no longer use this."""
    h, w = shape[:2]
    mask = np.zeros((h, w), np.float32)
    y0, y1, x0, x1 = cell_rect_bounds(shape, row0, col0, row1, col1)
    mask[y0:y1, x0:x1] = 1.0
    return mask


def scaled_feather_px(feather_px: float, shape) -> float:
    """Resolution-invariant feather: feather_px is authored at a 1024px
    reference long edge and scaled to the actual image size."""
    h, w = shape[:2]
    return float(feather_px) * (min(h, w) / 1024.0)


def cell_gaussian_mask(shape, row0, col0, row1, col1, feather_px: float = 32.0) -> np.ndarray:
    """Elliptical radial Gaussian over a cell rect (separable, float32).

    Peak 1.0 at the rect centre; sigma_axis = 0.62 * rect_half_axis +
    0.5 * scaled feather, so the falloff width is always proportional to the
    cell size (identical relative shape at 512px and 12MP). C-infinity
    everywhere — no rectangle edge exists to emboss into smooth regions."""
    h, w = shape[:2]
    y0, y1, x0, x1 = cell_rect_bounds(shape, row0, col0, row1, col1)
    cy, cx = (y0 + y1 - 1) / 2.0, (x0 + x1 - 1) / 2.0
    half_y, half_x = max((y1 - y0) / 2.0, 0.5), max((x1 - x0) / 2.0, 0.5)
    f_sigma = scaled_feather_px(feather_px, shape) / 2.0
    sig_y = np.float32(0.62 * half_y + f_sigma)
    sig_x = np.float32(0.62 * half_x + f_sigma)
    ys = (np.arange(h, dtype=np.float32) - np.float32(cy)) / sig_y
    xs = (np.arange(w, dtype=np.float32) - np.float32(cx)) / sig_x
    gy = np.exp(np.float32(-0.5) * ys * ys)
    gx = np.exp(np.float32(-0.5) * xs * xs)
    return (gy[:, None] * gx[None, :]).astype(np.float32, copy=False)


def resolve_mask(scope: str, linear_rgb: np.ndarray, feather_px: float = 32.0) -> np.ndarray:
    """scope -> float32 HxW mask in [0,1], feathered. Named masks computed on the
    *current* image state so sequential edits see updated pixels."""
    h, w = linear_rgb.shape[:2]
    if scope == "global":
        return np.ones((h, w), np.float32)
    if scope.startswith("cell_"):
        from vyse_eye.grid_encoder import parse_cell_ref

        ref = scope[5:].upper()
        if "-" in ref:
            a, b = ref.split("-", 1)
            r0, c0 = parse_cell_ref(a); r1, c1 = parse_cell_ref(b)
        else:
            r0, c0 = parse_cell_ref(ref); r1, c1 = r0, c0
        return cell_gaussian_mask((h, w), min(r0, r1), min(c0, c1), max(r0, r1), max(c0, c1),
                                  feather_px=feather_px)
    else:
        from vyse_eye.layers import get_masks_for_scope

        masks = get_masks_for_scope(linear_rgb)
        if scope not in masks:
            raise KeyError(f"unknown mask scope {scope!r}; available: {sorted(masks)}")
        mask = masks[scope].astype(np.float32, copy=False)
    blurred = gaussian_blur(mask, sigma=max(scaled_feather_px(feather_px, (h, w)) / 2.0, 0.0))
    return np.clip(blurred, 0.0, 1.0).astype(np.float32, copy=False)


def _box_filter(arr: np.ndarray, r: int) -> np.ndarray:
    """Mean filter with (2r+1)^2 window (cv2 box, numpy integral fallback)."""
    if r <= 0:
        return arr.astype(np.float32, copy=False)
    try:
        import cv2
        return cv2.boxFilter(arr.astype(np.float32, copy=False), -1, (2 * r + 1, 2 * r + 1),
                             normalize=True, borderType=cv2.BORDER_REFLECT).astype(np.float32, copy=False)
    except Exception:
        p = np.pad(arr.astype(np.float32, copy=False), r, mode="reflect")
        ii = p.cumsum(0).cumsum(1)
        ii = np.pad(ii, ((1, 0), (1, 0)))
        k = 2 * r + 1
        out = ii[k:, k:] - ii[:-k, k:] - ii[k:, :-k] + ii[:-k, :-k]
        return (out / float(k * k)).astype(np.float32, copy=False)[: arr.shape[0], : arr.shape[1]]


def _resize2d(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    try:
        import cv2
        return cv2.resize(arr.astype(np.float32, copy=False), (out_w, out_h),
                          interpolation=cv2.INTER_LINEAR).astype(np.float32, copy=False)
    except Exception:
        ys = np.clip((np.arange(out_h) * arr.shape[0] / max(out_h, 1)).astype(int), 0, arr.shape[0] - 1)
        xs = np.clip((np.arange(out_w) * arr.shape[1] / max(out_w, 1)).astype(int), 0, arr.shape[1] - 1)
        return arr[np.ix_(ys, xs)].astype(np.float32, copy=False)


def guided_filter(guide: np.ndarray, p: np.ndarray, r: int | None = None, eps: float = 1e-3) -> np.ndarray:
    """He et al. guided filter (guide, input p) -> edge-aligned smoothed p.

    r defaults to 0.4% of the long side. For long side > 1024px the linear
    coefficients (a, b) are computed at quarter resolution and upsampled —
    the standard fast approximation; output stays edge-aligned because the
    final recombination `a*guide + b` uses the full-res guide."""
    g = guide.astype(np.float32, copy=False); p = p.astype(np.float32, copy=False)
    h, w = g.shape[:2]
    if r is None:
        r = max(1, int(round(0.004 * max(h, w))))
    quarter = max(h, w) > 1024
    if quarter:
        qh, qw = max(1, h // 4), max(1, w // 4)
        gl, pl = _resize2d(g, qh, qw), _resize2d(p, qh, qw)
        rl = max(1, r // 4)
    else:
        gl, pl, rl = g, p, r
    mean_g = _box_filter(gl, rl); mean_p = _box_filter(pl, rl)
    corr_gp = _box_filter(gl * pl, rl); corr_gg = _box_filter(gl * gl, rl)
    var_g = corr_gg - mean_g * mean_g
    cov_gp = corr_gp - mean_g * mean_p
    a = cov_gp / (var_g + np.float32(eps))
    b = mean_p - a * mean_g
    if quarter:
        a = _resize2d(a, h, w); b = _resize2d(b, h, w)
    else:
        a = _box_filter(a, r); b = _box_filter(b, r)
    return np.clip(a * g + b, 0.0, 1.0).astype(np.float32, copy=False)


SEM_KEYS = {"sky": "sky", "person": "subject_body", "skin": "subject_skin", "bg": "background"}


def sem_mask(target: str, linear_rgb: np.ndarray) -> np.ndarray:
    """Guided-filter-refined semantic mask for a `local` sem shape.

    Sky subtracts the guided person mask before refinement so the edit
    cannot bleed across hair/head boundaries (halo prevention)."""
    from vyse_eye.layers import get_masks_for_scope
    from vyse_eye.oklab import linear_srgb_to_oklab

    masks = get_masks_for_scope(linear_rgb)
    key = SEM_KEYS[target]
    if key not in masks:
        raise KeyError(f"unknown sem target {target!r}; available {sorted(SEM_KEYS)}")
    guide = linear_srgb_to_oklab(np.asarray(linear_rgb, np.float32))[..., 0]
    p = masks[key].astype(np.float32)
    if target == "sky":
        person_g = guided_filter(guide, masks["subject_body"].astype(np.float32))
        p = np.clip(p - person_g, 0.0, 1.0)
    p = guided_filter(guide, p)
    return np.clip(p, 0.0, 1.0).astype(np.float32, copy=False)


def lightness_range_mask(linear_rgb: np.ndarray, lo: float, hi: float, soft: float = 0.12) -> np.ndarray:
    """C2 smootherstep trapezoid on pre-blurred Oklab L (sigma ~0.3% of side)."""
    from vyse_eye.oklab import linear_srgb_to_oklab
    L = linear_srgb_to_oklab(np.asarray(linear_rgb, np.float32))[..., 0]
    sigma = max(0.8, 0.003 * min(L.shape[:2]))
    Lb = gaussian_blur(L, sigma)
    m = ss5(lo - soft, lo + soft, Lb) * (np.float32(1.0) - ss5(hi - soft, hi + soft, Lb))
    return m.astype(np.float32, copy=False)


def grad_mask(shape, frm, to) -> np.ndarray:
    """Linear graduated filter: full strength at `from`, fading to 0 over the
    ramp to `to`; ramp width clamped to >= 0.15 (normalized units)."""
    h, w = shape[:2]
    f = np.array(frm, np.float32); t = np.array(to, np.float32)
    d = t - f
    n = float(np.hypot(d[0], d[1]))
    if n < 0.15:  # extend along direction (default: downward) to the 0.15 floor
        u = d / n if n > 1e-6 else np.array([0.0, 1.0], np.float32)
        t = f + u * np.float32(0.15); d = t - f; n = 0.15
    u = (d / n).astype(np.float32)
    ys = (np.arange(h, dtype=np.float32) + np.float32(0.5)) / np.float32(h)
    xs = (np.arange(w, dtype=np.float32) + np.float32(0.5)) / np.float32(w)
    rel_x = (xs - f[0]) * u[0]; rel_y = (ys - f[1]) * u[1]
    proj = rel_y[:, None] + rel_x[None, :]  # normalized distance along axis
    m = np.float32(1.0) - ss5(np.float32(0.0), np.float32(n), proj)
    return m.astype(np.float32, copy=False)


def rad_mask(shape, c, r) -> np.ndarray:
    """Radial filter: C-infinity Gaussian, sigma = 0.6*r (normalized coords,
    aspect-corrected via pixel-space distance / min-side scaling)."""
    h, w = shape[:2]
    ys = (np.arange(h, dtype=np.float32) + np.float32(0.5)) / np.float32(h)
    xs = (np.arange(w, dtype=np.float32) + np.float32(0.5)) / np.float32(w)
    dx = (xs - np.float32(c[0]))[None, :]
    dy = (ys - np.float32(c[1]))[:, None]
    rho = np.hypot(dx, dy) / np.float32(max(float(r), 0.12))
    m = np.exp(np.float32(-0.5) * (rho / np.float32(0.6)) ** 2)
    return m.astype(np.float32, copy=False)


def local_mask(op, linear_rgb: np.ndarray) -> np.ndarray:
    """Full float32 [0,1] mask for a Schema-v2 `local` op (shape × range)."""
    from vyse_eye.grid_encoder import parse_cell_ref
    shape = op.shape
    h, w = linear_rgb.shape[:2]
    if shape.t == "grad":
        m = grad_mask((h, w), shape.from_pt, shape.to_pt)
    elif shape.t == "rad":
        m = rad_mask((h, w), shape.c, shape.r)
    elif shape.t == "sem":
        m = sem_mask(shape.target, linear_rgb)
    elif shape.t == "cells":
        ref = shape.cells.upper()
        if "-" in ref:
            a, b = ref.split("-", 1)
            r0, c0 = parse_cell_ref(a); r1, c1 = parse_cell_ref(b)
        else:
            r0, c0 = parse_cell_ref(ref); r1, c1 = r0, c0
        cell_px = min(h, w) / 12.0
        feather = cell_px * 1024.0 / max(min(h, w), 1)  # >=1-cell feather, res-scaled
        m = cell_gaussian_mask((h, w), min(r0, r1), min(c0, c1), max(r0, r1), max(c0, c1),
                               feather_px=float(feather))
        if shape.intersect is not None:
            m = m * sem_mask(shape.intersect, linear_rgb)
    else:  # pragma: no cover - schema enum guards this
        raise ValueError(f"unknown local shape {shape.t!r}")
    if op.range_ is not None:
        m = m * lightness_range_mask(linear_rgb, op.range_.lo, op.range_.hi, op.range_.soft)
    return np.clip(m, 0.0, 1.0).astype(np.float32, copy=False)


__all__ = ["gaussian_blur", "cell_rect_mask", "cell_rect_bounds", "cell_gaussian_mask",
           "scaled_feather_px", "resolve_mask", "guided_filter", "sem_mask",
           "lightness_range_mask", "grad_mask", "rad_mask", "local_mask", "SEM_KEYS"]
