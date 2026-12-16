"""Global photographic telemetry: Zone System, clipping, colour/light physics.

Zone mapping: Oklab L in [0,1] split into 11 equal bands; zone index =
``min(10, int(L*11))`` so L=0.50 lands in Zone V (middle grey, 18% reflectance
perceptually). Zone 0 = pure black, Zone X = clipped white.

Kelvin estimate heuristic: the mean blue-yellow axis ``b`` is mapped linearly
around neutral (b=0 -> 6500K, slope -30000 K per unit b, clamped 1800..10000K).
This is a *bias indicator*, not a spectrometer reading - the Read Guide tells
the model to treat it as "warm/cool cast direction".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ZONE_NAMES = ["0", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
SHADOW_CLIP_L = 0.005
HIGHLIGHT_CLIP_L = 0.995


def skin_mask_oklab(oklab: np.ndarray) -> np.ndarray:
    """Pixels plausibly skin in Oklab: hue angle 15..60deg (warm, red>green),
    moderate lightness, non-trivial chroma. Deterministic colour-model test -
    used for presence/drift checks, not as a segmentation claim."""
    L, a, b = oklab[..., 0], oklab[..., 1], oklab[..., 2]
    hue = np.degrees(np.arctan2(b, a))  # 0=+a (red/magenta), 90=+b (yellow)
    chroma = np.sqrt(a * a + b * b)
    return (L > 0.20) & (L < 0.92) & (hue > 10.0) & (hue < 65.0) & (chroma > 0.04) & (a > 0.0)


@dataclass
class Telemetry:
    zone_pct: np.ndarray  # len 11, percent per zone 0..X
    shadow_clip_pct: float  # L <= 0.005
    highlight_clip_pct: float  # L >= 0.995
    mean_lab: tuple[float, float, float]
    est_kelvin: float
    tint: float  # mean a (magenta + / green -)
    warmth: float  # mean b (warm + / cool -)
    skin_pct: float  # % pixels passing skin colour model
    skin_mean_lab: tuple[float, float, float] | None = None
    key_light: dict = field(default_factory=dict)

    def to_text(self) -> str:
        z = " ".join(f"{n}:{p:.1f}%" for n, p in zip(ZONE_NAMES, self.zone_pct))
        lines = [
            f"Zones %: {z}",
            f"Clipping %: shadow(L<=0.005)={self.shadow_clip_pct:.2f} "
            f"highlight(L>=0.995)={self.highlight_clip_pct:.2f}",
            f"Global Oklab mean: L={self.mean_lab[0]:.3f} a={self.mean_lab[1]:+.3f} b={self.mean_lab[2]:+.3f}",
            f"Light cast est: ~{self.est_kelvin:.0f}K tint(a)={self.tint:+.3f} warmth(b)={self.warmth:+.3f} "
            f"({'warm' if self.warmth > 0.01 else 'cool' if self.warmth < -0.01 else 'neutral'})",
            f"Skin-tone pixels: {self.skin_pct:.1f}%",
        ]
        if self.skin_mean_lab is not None:
            s = self.skin_mean_lab
            lines.append(f"Skin Oklab mean: L={s[0]:.3f} a={s[1]:+.3f} b={s[2]:+.3f}")
        if self.key_light:
            k = self.key_light
            lines.append(
                f"Key light (from L gradient): azimuth={k['azimuth_deg']:.0f}deg "
                f"elevation={k['elevation_deg']:.0f}deg strength={k['strength']:.3f}"
            )
        return "\n".join(lines)


def _key_light(oklab: np.ndarray) -> dict:
    """Dominant luminance-gradient direction as a crude key-light estimate."""
    L = oklab[..., 0].astype(np.float64)
    gy, gx = np.gradient(L)
    mx, my = float(np.abs(gx).mean()), float(np.abs(gy).mean())
    # Brighter side opposite the falling gradient: light comes *from* bright side.
    sx, sy = float(gx.mean()), float(gy.mean())
    azimuth = float(np.degrees(np.arctan2(-sy, -sx)) % 360.0)  # 0=E,90=S-ish (image coords)
    horiz = float(np.hypot(sx, sy))
    elevation = float(np.degrees(np.arctan2(max(mx, my), horiz + 1e-9)) * 0.5)
    return {"azimuth_deg": azimuth, "elevation_deg": min(elevation, 90.0), "strength": horiz}


def compute_telemetry(oklab: np.ndarray) -> Telemetry:
    L = oklab[..., 0].astype(np.float64)
    zone_idx = np.clip((L * 11.0).astype(int), 0, 10)
    counts = np.bincount(zone_idx.ravel(), minlength=11).astype(np.float64)
    zone_pct = counts / max(counts.sum(), 1.0) * 100.0
    mean_lab = tuple(float(v) for v in oklab.reshape(-1, 3).mean(axis=0))
    skin = skin_mask_oklab(oklab)
    skin_pct = float(skin.mean() * 100.0)
    skin_mean = None
    if skin.any():
        skin_mean = tuple(float(v) for v in oklab[skin].mean(axis=0))
    kelvin = float(np.clip(6500.0 - mean_lab[2] * 30000.0, 1800.0, 10000.0))
    return Telemetry(
        zone_pct=zone_pct,
        shadow_clip_pct=float((L <= SHADOW_CLIP_L).mean() * 100.0),
        highlight_clip_pct=float((L >= HIGHLIGHT_CLIP_L).mean() * 100.0),
        mean_lab=mean_lab,  # type: ignore[arg-type]
        est_kelvin=kelvin,
        tint=float(mean_lab[1]),
        warmth=float(mean_lab[2]),
        skin_pct=skin_pct,
        skin_mean_lab=skin_mean,  # type: ignore[arg-type]
        key_light=_key_light(oklab),
    )


__all__ = ["ZONE_NAMES", "Telemetry", "compute_telemetry", "skin_mask_oklab"]
