"""Exact sRGB <-> linear <-> Oklab conversions in float32.

Implements Björn Ottosson’s Oklab matrices. All functions are vectorised,
accept ``float32``/``float64`` arrays (or scalars), and return ``float32``
numpy arrays. Input is assumed to be in-range values; outputs of the
inverse transforms are *not* clipped here (callers decide) except where the
math itself requires it (cube roots handle negatives via signed cbrt).
"""
from __future__ import annotations

import numpy as np

# Linear sRGB -> LMS (Ottosson)
_M1 = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=np.float64,
)
# LMS' (cbrt) -> Oklab
_M2 = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float64,
)
# Oklab -> LMS'
_M2_INV = np.array(
    [
        [1.0, 0.3963377774, 0.2158037573],
        [1.0, -0.1055613458, -0.0638541728],
        [1.0, -0.0894841775, -1.2914855480],
    ],
    dtype=np.float64,
)
# LMS (cubed) -> linear sRGB
_M1_INV = np.array(
    [
        [4.0767416621, -3.3077115913, 0.2309699292],
        [-1.2684380046, 2.6097574011, -0.3413193965],
        [-0.0041960863, -0.7034186147, 1.7076147010],
    ],
    dtype=np.float64,
)

for _m in (_M1, _M2, _M2_INV, _M1_INV):
    _m.setflags(write=False)


def _f32(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """Gamma-encoded sRGB [0,1] -> linear sRGB. Works on any leading shape."""
    x = _f32(rgb)
    # np.where evaluates both branches; powers of negatives avoided by clip in mask branch
    linear = np.where(x <= 0.04045, x / 12.92, ((np.maximum(x, 0.0) + 0.055) / 1.055) ** 2.4)
    return linear.astype(np.float32)


def linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    """Linear sRGB -> gamma-encoded sRGB. Negative/>1 values use linear extension
    of the transfer curve (keeps round-trip exact outside [0,1])."""
    x = _f32(rgb)
    out = np.where(
        x <= 0.0031308,
        x * 12.92,
        1.055 * np.power(np.maximum(x, 0.0), 1.0 / 2.4) - 0.055,
    )
    return out.astype(np.float32)


def linear_srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Linear sRGB (...,3) -> Oklab (...,3). L in [0,1] for in-gamut, a/b signed."""
    x = _f32(rgb).astype(np.float64)
    lms = x @ _M1.T
    lms_cbrt = np.cbrt(lms)  # real cube root, handles negatives
    lab = lms_cbrt @ _M2.T
    return lab.astype(np.float32)


def oklab_to_linear_srgb(lab: np.ndarray) -> np.ndarray:
    """Oklab (...,3) -> linear sRGB (...,3) (may exceed [0,1] out of gamut)."""
    x = _f32(lab).astype(np.float64)
    lms_cbrt = x @ _M2_INV.T
    lms = lms_cbrt ** 3
    rgb = lms @ _M1_INV.T
    return rgb.astype(np.float32)


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    return linear_srgb_to_oklab(srgb_to_linear(rgb))


def oklab_to_srgb(lab: np.ndarray) -> np.ndarray:
    return linear_to_srgb(oklab_to_linear_srgb(lab))


__all__ = [
    "srgb_to_linear",
    "linear_to_srgb",
    "linear_srgb_to_oklab",
    "oklab_to_linear_srgb",
    "srgb_to_oklab",
    "oklab_to_srgb",
]
