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
    dtype=np.float32,
)
# LMS' (cbrt) -> Oklab
_M2 = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float32,
)
# Oklab -> LMS'
_M2_INV = np.array(
    [
        [1.0, 0.3963377774, 0.2158037573],
        [1.0, -0.1055613458, -0.0638541728],
        [1.0, -0.0894841775, -1.2914855480],
    ],
    dtype=np.float32,
)
# LMS (cubed) -> linear sRGB
_M1_INV = np.array(
    [
        [4.0767416621, -3.3077115913, 0.2309699292],
        [-1.2684380046, 2.6097574011, -0.3413193965],
        [-0.0041960863, -0.7034186147, 1.7076147010],
    ],
    dtype=np.float32,
)

for _m in (_M1, _M2, _M2_INV, _M1_INV):
    _m.setflags(write=False)


def _f32(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)


def _row_blocks(x: np.ndarray, rows: int = 512):
    if x.ndim < 2 or x.shape[0] <= rows:
        yield x
        return
    for i in range(0, x.shape[0], rows):
        yield x[i:i + rows]


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """Gamma-encoded sRGB [0,1] -> linear sRGB, row-chunked to bound temporaries."""
    x = _f32(rgb)
    out = np.empty_like(x)
    for xb, ob in zip(_row_blocks(x), _row_blocks(out)):
        m = xb > 0.04045
        lin = xb / np.float32(12.92)
        if m.any():
            xm = xb[m]
            lin[m] = ((xm + np.float32(0.055)) / np.float32(1.055)) ** np.float32(2.4)
        ob[:] = lin
    return out


def linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    """Linear sRGB -> gamma-encoded sRGB, row-chunked. Negative/>1 values use linear
    extension of the transfer curve (keeps round-trip exact outside [0,1])."""
    x = _f32(rgb)
    out = np.empty_like(x)
    for xb, ob in zip(_row_blocks(x), _row_blocks(out)):
        gam = xb * np.float32(12.92)
        m = xb > 0.0031308
        if m.any():
            gam[m] = np.float32(1.055) * np.power(xb[m], np.float32(1.0 / 2.4)) - np.float32(0.055)
        ob[:] = gam
    return out


def linear_srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Linear sRGB (...,3) -> Oklab (...,3) in strict float32 (Phase-2: no float64 temporaries)."""
    x = _f32(rgb)
    lms = x @ _M1.T
    lms_cbrt = np.cbrt(lms)  # real cube root, handles negatives
    lab = lms_cbrt @ _M2.T
    return lab.astype(np.float32, copy=False)


def oklab_to_linear_srgb(lab: np.ndarray) -> np.ndarray:
    """Oklab (...,3) -> linear sRGB (...,3) strict float32 (may exceed [0,1] out of gamut)."""
    x = _f32(lab)
    lms_cbrt = x @ _M2_INV.T
    lms = lms_cbrt ** 3
    rgb = lms @ _M1_INV.T
    return rgb.astype(np.float32, copy=False)


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    return linear_srgb_to_oklab(srgb_to_linear(rgb))


def oklab_to_srgb(lab: np.ndarray) -> np.ndarray:
    return linear_to_srgb(oklab_to_linear_srgb(lab))


def soft_clip01(x: np.ndarray, knee: float = 0.06) -> np.ndarray:
    """C-infinity soft shoulder into [0,1] (identity away from the bounds).

    Replaces hard ``np.clip`` in the engine: a hard clip turns a smooth sky
    gradient into a flat plateau whose wavy boundary is a visible contour /
    Mach band (Phase-3 audit, run_03). Asymptotes are exactly 0 and 1, so
    export quantisation still reaches 0/255, but the derivative rolls off
    smoothly instead of jumping to zero at the clip boundary."""
    x = _f32(x)
    k = np.float32(knee)
    out = x.copy()
    # lower shoulder (x<k): k + k*tanh((x-k)/k) — joins identity at x=k with
    # matching slope 1 (C1), asymptote 0 as x->-inf. Upper shoulder mirrored.
    m_lo = x < k
    if m_lo.any():
        out[m_lo] = k + k * np.tanh((x[m_lo] - k) / k)
    m_hi = x > (1.0 - k)
    if m_hi.any():
        out[m_hi] = (1.0 - k) + k * np.tanh((x[m_hi] - (1.0 - k)) / k)
    return out.astype(np.float32, copy=False)


def soft_shoulder_high(x: np.ndarray, knee: float = 0.06) -> np.ndarray:
    """Identity below 1-knee, tanh shoulder to asymptote 1 above it.

    Export-only gamut rolloff (run_04): the symmetric soft_clip01 lifts
    near-blacks (gamma 0 -> ~0.014), which manufactures a gain field on
    smooth dark regions when a saved render is compared against the
    untouched original. Identity through the shadows avoids that; values
    below 0 are left for the caller's clip (crushed blacks), values above
    1-knee compress smoothly instead of plateau-clipping in skies."""
    x = _f32(x)
    k = np.float32(knee)
    out = x.copy()
    m = x > (1.0 - k)
    if m.any():
        out[m] = (1.0 - k) + k * np.tanh((x[m] - (1.0 - k)) / k)
    return out.astype(np.float32, copy=False)


def smoothstep01(t: np.ndarray) -> np.ndarray:
    """3t^2-2t^3 on clipped [0,1] — C1-smooth 0->1 ramp (chroma gates etc.)."""
    t = np.clip(_f32(t), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32, copy=False)


def smootherstep01(t: np.ndarray) -> np.ndarray:
    """t^3(6t^2-15t+10) on clipped [0,1] — C2 smootherstep (quintic).

    Schema v2 (run_04): range masks, grade partition weights and the Critic
    smoothness gate use ss5 because its vanishing first AND second
    derivatives at the joins cannot emboss a visible contour into a smooth
    region the way a C1 ramp's curvature jump can."""
    t = np.clip(_f32(t), 0.0, 1.0)
    return (t * t * t * (t * (t * np.float32(6.0) - np.float32(15.0)) + np.float32(10.0))).astype(np.float32, copy=False)


def ss5(a: float, b: float, x: np.ndarray) -> np.ndarray:
    """smootherstep01 remapped onto [a,b]: 0 below a, 1 above b (needs b>a)."""
    return smootherstep01((_f32(x) - np.float32(a)) / np.float32(max(b - a, 1e-9)))


__all__ = [
    "srgb_to_linear",
    "linear_to_srgb",
    "linear_srgb_to_oklab",
    "oklab_to_linear_srgb",
    "srgb_to_oklab",
    "oklab_to_srgb",
    "soft_clip01",
    "soft_shoulder_high",
    "smoothstep01",
    "smootherstep01",
    "ss5",
]
