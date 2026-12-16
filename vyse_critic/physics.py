"""Deterministic physics guardrails: before-vs-after verification.

Inputs are Photo-IR structures (telemetry + grid) or raw images. Checks:
  * clipping spikes: Zone X (L>=0.995) or Zone 0 (L<=0.005) up >2 pts
  * halos: FF>75 cell adjacent (4-neighbour) to FF<15 cell in *after* grid
  * skin drift: skin-colour pixels (before) whose mean Oklab hue leaves the
    natural band (10..65deg) or L exceeds Zone VIII (0.8+) after the edit
Severity is a plain weighted penalty so loop.py can rank branches with it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Issue:
    kind: str
    severity: float  # penalty weight
    detail: str


@dataclass
class CriticReport:
    issues: list[Issue] = field(default_factory=list)
    highlight_clip_delta_pct: float = 0.0
    shadow_clip_delta_pct: float = 0.0
    halo_count: int = 0
    skin_drift: float = 0.0  # hue-angle drift of tracked skin pixels (deg)
    separation_before: float = 0.0
    separation_after: float = 0.0

    @property
    def penalty(self) -> float:
        return float(sum(i.severity for i in self.issues))

    @property
    def clean(self) -> bool:
        return self.penalty == 0.0

    def to_text(self) -> str:
        lines = [
            f"clipΔ% hi={self.highlight_clip_delta_pct:+.2f} sh={self.shadow_clip_delta_pct:+.2f}",
            f"halos={self.halo_count} skinHueDrift={self.skin_drift:.1f}deg "
            f"separation {self.separation_before:.3f}->{self.separation_after:.3f}",
            f"penalty={self.penalty:.3f} clean={self.clean}",
        ]
        lines += [f"  [{i.kind} sev={i.severity:.2f}] {i.detail}" for i in self.issues]
        return "\n".join(lines)


def _oklab_of(linear_rgb: np.ndarray) -> np.ndarray:
    from vyse_eye.oklab import linear_srgb_to_oklab
    return linear_srgb_to_oklab(np.asarray(linear_rgb, np.float32))


def _separation(oklab: np.ndarray) -> float:
    """Subject(background separation proxy: centre subject region vs corners.
    |mean L diff| + Oklab colour distance between the two means."""
    h, w = oklab.shape[:2]
    centre = oklab[int(h*0.35):int(h*0.65), int(w*0.35):int(w*0.65)].reshape(-1, 3).mean(axis=0)
    corners = np.concatenate([
        oklab[:int(h*0.2), :int(w*0.2)].reshape(-1, 3),
        oklab[:int(h*0.2), int(w*0.8):].reshape(-1, 3),
        oklab[int(h*0.8):, :int(w*0.2)].reshape(-1, 3),
        oklab[int(h*0.8):, int(w*0.8):].reshape(-1, 3),
    ]).mean(axis=0)
    return float(np.linalg.norm(centre - corners))


def count_halos(grid_cells: np.ndarray) -> int:
    ff = grid_cells[..., 3]
    halos = 0
    hard = ff > 75
    smooth = ff < 15
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        shifted_hard = np.roll(np.roll(hard, dy, axis=0), dx, axis=1)
        # zero the wrapped border rows/cols introduced by roll
        if dy == 1: shifted_hard[0, :] = False
        if dy == -1: shifted_hard[-1, :] = False
        if dx == 1: shifted_hard[:, 0] = False
        if dx == -1: shifted_hard[:, -1] = False
        halos += int((shifted_hard & smooth).sum())
    return halos


def analyze_oklab(before_oklab: np.ndarray, after_oklab: np.ndarray) -> CriticReport:
    from vyse_eye.grid_encoder import encode_from_oklab
    from vyse_eye.telemetry import compute_telemetry, skin_mask_oklab

    tb, ta = compute_telemetry(before_oklab), compute_telemetry(after_oklab)
    rep = CriticReport(
        highlight_clip_delta_pct=ta.highlight_clip_pct - tb.highlight_clip_pct,
        shadow_clip_delta_pct=ta.shadow_clip_pct - tb.shadow_clip_pct,
        separation_before=_separation(before_oklab),
        separation_after=_separation(after_oklab),
    )
    if rep.highlight_clip_delta_pct > 2.0:
        rep.issues.append(Issue("highlight_clipping", rep.highlight_clip_delta_pct / 10.0,
                                f"Zone X grew {rep.highlight_clip_delta_pct:.2f}pts (>2.0)"))
    if rep.shadow_clip_delta_pct > 2.0:
        rep.issues.append(Issue("shadow_clipping", rep.shadow_clip_delta_pct / 10.0,
                                f"Zone 0 grew {rep.shadow_clip_delta_pct:.2f}pts (>2.0)"))
    rep.halo_count = count_halos(encode_from_oklab(after_oklab).cells)
    if rep.halo_count > 0:
        rep.issues.append(Issue("mask_halo", min(rep.halo_count * 0.05, 1.0),
                                f"{rep.halo_count} hard-edge(FF>75) cells touch smooth(FF<15) cells"))
    # skin drift: track pixels that were skin before, inspect them after
    skin_before = skin_mask_oklab(before_oklab)
    if skin_before.sum() >= 20:
        hb = np.degrees(np.arctan2(before_oklab[..., 2][skin_before], before_oklab[..., 1][skin_before])).mean()
        ha = np.degrees(np.arctan2(after_oklab[..., 2][skin_before], after_oklab[..., 1][skin_before])).mean()
        rep.skin_drift = float(abs(ha - hb))
        frac_out = float(((after_oklab[..., 2][skin_before] < -0.05) | (after_oklab[..., 0][skin_before] > 0.80)).mean())
        if rep.skin_drift > 12.0 or frac_out > 0.25:
            rep.issues.append(Issue("skin_tone_drift", 0.8 if frac_out > 0.25 else 0.4,
                                    f"skin hue drift {rep.skin_drift:.1f}deg, out-of-band {frac_out:.0%}"))
    return rep


def analyze_images(before_linear: np.ndarray, after_linear: np.ndarray) -> CriticReport:
    """before/after are linear-sRGB float32 arrays (or gamma arrays if caller converted)."""
    return analyze_oklab(_oklab_of(before_linear), _oklab_of(after_linear))


def suggested_fix(rep: CriticReport) -> list[dict]:
    """One-step corrective ops hinted by the report (consumed by loop/MCP, not auto-applied silently)."""
    fixes = []
    if rep.highlight_clip_delta_pct > 2.0:
        fixes.append({"op": "tone_curve", "scope": "global", "highlights": -0.35, "whites": -0.2})
    if rep.shadow_clip_delta_pct > 2.0:
        fixes.append({"op": "tone_curve", "scope": "global", "shadows": 0.3, "blacks": 0.1})
    if any(i.kind == "skin_tone_drift" for i in rep.issues):
        fixes.append({"op": "oklab_wb", "scope": "subject_skin", "delta_a": -0.01, "delta_b": -0.02})
    if rep.halo_count > 0:
        fixes.append({"op": "clarity_grain", "scope": "global", "micro_contrast": -0.15})
    return fixes


__all__ = ["Issue", "CriticReport", "analyze_images", "analyze_oklab", "count_halos", "suggested_fix"]
