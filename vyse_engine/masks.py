"""Soft-mask construction + Gaussian feathering (float32, halo-aware).

Scopes: ``global`` (all-ones), ``cell_B2`` / ``cell_D4-E5`` (12x12 grid cells, A-L/1-12,
inclusive rectangle), or a named semantic mask from vyse_eye.layers.
Feathering blurs the mask edge with sigma ~= feather_px/2 so local edits
blend like a retoucher's feathered brush instead of a hard cutout.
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


def cell_rect_mask(shape, row0, col0, row1, col1) -> np.ndarray:
    h, w = shape[:2]
    mask = np.zeros((h, w), np.float32)
    y0, y1 = int(row0 * h / 12), max(int((row1 + 1) * h / 12), int(row0 * h / 12) + 1)
    x0, x1 = int(col0 * w / 12), max(int((col1 + 1) * w / 12), int(col0 * w / 12) + 1)
    mask[y0:y1, x0:x1] = 1.0
    return mask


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
        mask = cell_rect_mask((h, w), min(r0, r1), min(c0, c1), max(r0, r1), max(c0, c1))
    else:
        from vyse_eye.layers import get_masks_for_scope

        masks = get_masks_for_scope(linear_rgb)
        if scope not in masks:
            raise KeyError(f"unknown mask scope {scope!r}; available: {sorted(masks)}")
        mask = masks[scope].astype(np.float32, copy=False)
    blurred = gaussian_blur(mask, sigma=max(feather_px / 2.0, 0.0))
    return np.clip(blurred, 0.0, 1.0).astype(np.float32, copy=False)


__all__ = ["gaussian_blur", "cell_rect_mask", "resolve_mask"]
