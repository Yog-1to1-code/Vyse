"""Deterministic physics guardrails: before-vs-after verification.

Inputs are Photo-IR structures (telemetry + grid) or raw images. Checks:
  * clipping spikes: Zone X (L>=0.995) or Zone 0 (L<=0.005) up >2 pts
  * halos: FF>75 cell adjacent (4-neighbour) to FF<15 cell in *after* grid
  * skin drift: skin-colour pixels (before) whose mean Oklab hue leaves the
    natural band (10..65deg) or L exceeds Zone VIII (0.8+) after the edit
  * smooth-region banding (Phase-3): new coherent gradient/Laplacian edges
    appearing inside regions that were smooth *before* (skies, walls) —
    catches hard mask boxes, clip plateaus and posterisation contours that
    the grid/mask-edge checks miss. Runs on Gaussian-blurred fields so
    intentional per-pixel grain/micro-texture does not trip it.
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
    halo_frac: float = 0.0  # fraction of mask-edge pixels flagged (preview-res detector)
    banding_count: int = 0  # smooth-before pixels gaining a coherent new edge
    banding_frac: float = 0.0  # flagged / smooth-before pixels
    banding_grad_before: float = 0.0  # mean blurred grad-mag in smooth regions, before
    banding_grad_after: float = 0.0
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
            f"halos={self.halo_count} banding={self.banding_count}({self.banding_frac:.2%}) "
            f"skinHueDrift={self.skin_drift:.1f}deg "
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


def _laplacian_abs(L: np.ndarray) -> np.ndarray:
    p = np.pad(L.astype(np.float32, copy=False), 1, mode="reflect")
    lap = 4.0 * p[1:-1, 1:-1] - p[:-2, 1:-1] - p[2:, 1:-1] - p[1:-1, :-2] - p[1:-1, 2:]
    return np.abs(lap).astype(np.float32, copy=False)


def _erode4(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(bool)
    up = np.zeros_like(m); up[1:] = m[:-1]
    dn = np.zeros_like(m); dn[:-1] = m[1:]
    lf = np.zeros_like(m); lf[:, 1:] = m[:, :-1]
    rt = np.zeros_like(m); rt[:, :-1] = m[:, 1:]
    return m & up & dn & lf & rt


def halo_at_mask_edge(before_L: np.ndarray, after_L: np.ndarray, mask: np.ndarray,
                      edge_thresh: float = 0.10, before_thresh: float = 0.04):
    """Preview/native-res halo check along a feathered mask boundary.

    Flags edge pixels where the edit *created* a strong Laplacian spike
    (|lap_after| > thresh while |lap_before| <= before_thresh) — i.e. a hard
    cutout edge the photo didn't have. Returns (count, frac_of_edge, mean_after, mean_before).
    """
    m = np.asarray(mask) > 0.5
    if m.sum() < 20 or m.all():
        return 0, 0.0, 0.0, 0.0
    edge = m & ~_erode4(m)
    if edge.sum() < 10:
        return 0, 0.0, 0.0, 0.0
    la = _laplacian_abs(after_L); lb = _laplacian_abs(before_L)
    flagged = edge & (la > edge_thresh) & (lb <= before_thresh)
    return int(flagged.sum()), float(flagged.sum() / edge.sum()), float(la[edge].mean()), float(lb[edge].mean())


def _grad_mag(field: np.ndarray) -> np.ndarray:
    """Central-difference gradient magnitude of a single-channel field."""
    gx = np.zeros_like(field); gy = np.zeros_like(field)
    gx[:, 1:-1] = (field[:, 2:] - field[:, :-2]) * np.float32(0.5)
    gy[1:-1, :] = (field[2:, :] - field[:-2, :]) * np.float32(0.5)
    return np.hypot(gx, gy).astype(np.float32, copy=False)


def smooth_region_banding(before_oklab: np.ndarray, after_oklab: np.ndarray,
                          smooth_thresh: float = 0.004, grad_abs: float = 0.010,
                          lap_abs: float = 0.005):
    """Detect coherent new edges inside regions smooth *before* the edit.

    Fields are Gaussian-blurred first (sigma scales with image size,
    ~min_dim/512, min 1.5px) so per-pixel grain averages out while real
    contours/steps survive. A pixel flags when it was smooth before
    (blurred grad <= smooth_thresh) and now has either a strong gradient
    (> max(grad_abs, 2.5x before-grad)) or a Laplacian spike (> lap_abs and
    > 3x before) — the Laplacian term catches clip-plateau kinks, where the
    gradient does not grow but its derivative jumps. Exposure/tone moves
    that merely rescale an existing smooth gradient stay far below the
    absolute floors. Returns (count, frac_of_smooth, mean_grad_before,
    mean_grad_after) measured over smooth-before pixels.
    """
    from vyse_engine.masks import gaussian_blur

    h, w = before_oklab.shape[:2]
    sigma = max(1.5, min(h, w) / 512.0)
    gb = np.zeros((h, w), np.float32); ga = np.zeros((h, w), np.float32)
    lb = np.zeros((h, w), np.float32); la = np.zeros((h, w), np.float32)
    for c in range(3):
        fb = gaussian_blur(before_oklab[..., c], sigma)
        fa = gaussian_blur(after_oklab[..., c], sigma)
        gb += _grad_mag(fb); ga += _grad_mag(fa)
        lb = np.maximum(lb, _laplacian_abs(fb)); la = np.maximum(la, _laplacian_abs(fa))
    smooth = gb <= np.float32(smooth_thresh)
    smooth[:2, :] = smooth[-2:, :] = False
    smooth[:, :2] = smooth[:, -2:] = False
    n_smooth = int(smooth.sum())
    if n_smooth < 100:
        return 0, 0.0, 0.0, 0.0
    flagged = smooth & (((ga > grad_abs) & (ga > 2.5 * gb)) |
                        ((la > lap_abs) & (la > 3.0 * lb)))
    return (int(flagged.sum()), float(flagged.sum() / n_smooth),
            float(gb[smooth].mean()), float(ga[smooth].mean()))


def analyze_oklab(before_oklab: np.ndarray, after_oklab: np.ndarray, mask: np.ndarray | None = None) -> CriticReport:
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
    if mask is not None and np.asarray(mask).any():
        cnt, frac, ea, eb = halo_at_mask_edge(before_oklab[..., 0], after_oklab[..., 0], mask)
        rep.halo_count = cnt; rep.halo_frac = frac
        if frac > 0.05 and cnt >= 10:
            rep.issues.append(Issue("mask_halo", min(frac * 10.0, 1.0),
                                    f"{cnt} mask-edge pixels ({frac:.0%} of edge) gained |lap|>{0.10:.2f} "
                                    f"from edit (edge mean|lap| {eb:.3f}->{ea:.3f}) — hard/unfeathered mask suspected"))
    else:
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
    # smooth-region banding / smudge boundaries (Phase-3): independent of mask
    cnt, frac, gb_m, ga_m = smooth_region_banding(before_oklab, after_oklab)
    rep.banding_count = cnt; rep.banding_frac = frac
    rep.banding_grad_before = gb_m; rep.banding_grad_after = ga_m
    if cnt >= 20 and frac >= 0.001:
        rep.issues.append(Issue("smooth_region_banding", min(float(frac * 40.0), 1.0),
                                f"{cnt} previously-smooth pixels ({frac:.2%} of smooth regions) gained a "
                                f"coherent new edge (mean smooth grad {gb_m:.4f}->{ga_m:.4f}) — "
                                f"hard mask/box, clip plateau or posterisation contour suspected"))
    return rep


def analyze_images(before_linear: np.ndarray, after_linear: np.ndarray, mask: np.ndarray | None = None) -> CriticReport:
    """before/after are linear-sRGB float32 arrays. ``mask`` (float/bool HxW) enables
    the preview-resolution mask-edge halo detector; without it the 16x16 grid
    FF-adjacency check is used (legacy fallback)."""
    return analyze_oklab(_oklab_of(before_linear), _oklab_of(after_linear), mask=mask)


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
    if any(i.kind == "smooth_region_banding" for i in rep.issues):
        # soften the offending local move: gentler EV + wider (resolution-scaled) feather
        fixes.append({"op": "local_dodge_burn", "scope": "cell_E5", "ev": -0.2, "feather_px": 96})
    return fixes


__all__ = ["Issue", "CriticReport", "analyze_images", "analyze_oklab", "count_halos",
           "halo_at_mask_edge", "smooth_region_banding", "suggested_fix"]
