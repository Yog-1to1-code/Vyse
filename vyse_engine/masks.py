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


__all__ = ["gaussian_blur", "cell_rect_mask", "cell_rect_bounds", "cell_gaussian_mask",
           "scaled_feather_px", "resolve_mask"]
