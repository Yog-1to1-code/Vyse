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
    smudge: float = 0.0  # Schema-v2 gain-field smudge penalty P_smudge in [0,1]
    smudge_r: float = 0.0  # raw calibrated blob response behind `smudge`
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
            f"halos={self.halo_count} banding={self.banding_count}({self.banding_frac:.2%}) smudge={self.smudge:.3f} "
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


def _resize_field(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    try:
        import cv2
        interp = cv2.INTER_AREA if (out_h < arr.shape[0] or out_w < arr.shape[1]) else cv2.INTER_LINEAR
        return cv2.resize(arr.astype(np.float32, copy=False), (out_w, out_h),
                          interpolation=interp).astype(np.float32, copy=False)
    except Exception:
        ys = np.clip((np.arange(out_h) * arr.shape[0] / max(out_h, 1)).astype(int), 0, arr.shape[0] - 1)
        xs = np.clip((np.arange(out_w) * arr.shape[1] / max(out_w, 1)).astype(int), 0, arr.shape[1] - 1)
        return arr[np.ix_(ys, xs)].astype(np.float32, copy=False)


def _dilate(arr: np.ndarray, radius: int) -> np.ndarray:
    """Max-filter dilation (cv2 fast path; separable shift fallback with
    radius capped via stride doubling is overkill at our gate size)."""
    if radius <= 0:
        return arr
    try:
        import cv2
        k = 2 * int(radius) + 1
        return cv2.dilate(arr.astype(np.float32, copy=False), np.ones((k, k), np.uint8)).astype(np.float32, copy=False)
    except Exception:
        out = arr.copy()
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                out = np.maximum(out, np.roll(np.roll(arr, dy, 0), dx, 1))
        return out


def _hessian_eigs(field: np.ndarray):
    """Hessian eigenvalues of a smoothed field (central differences)."""
    p = np.pad(field.astype(np.float32, copy=False), 1, mode="reflect")
    dxx = p[1:-1, 2:] - 2 * p[1:-1, 1:-1] + p[1:-1, :-2]
    dyy = p[2:, 1:-1] - 2 * p[1:-1, 1:-1] + p[:-2, 1:-1]
    dxy = (p[2:, 2:] - p[2:, :-2] - p[:-2, 2:] + p[:-2, :-2]) * np.float32(0.25)
    tr = (dxx + dyy) * np.float32(0.5)
    disc = np.sqrt(((dxx - dyy) * np.float32(0.5)) ** 2 + dxy * dxy)
    return (tr + disc).astype(np.float32, copy=False), (tr - disc).astype(np.float32, copy=False)


def _smudge_at_res(y0: np.ndarray, y1: np.ndarray, l0: np.ndarray) -> tuple[float, float]:
    """(P_smudge, r) at one evaluation resolution. See smudge_penalty."""
    from vyse_engine.masks import gaussian_blur
    from vyse_eye.oklab import ss5

    h, w = y0.shape[:2]
    side = float(min(h, w))
    D = np.log2((np.clip(y1, 0.0, None) + np.float32(1e-4)) /
                (np.clip(y0, 0.0, None) + np.float32(1e-4))).astype(np.float32, copy=False)
    # 1) subtract tone-curve component: 32-bin median of D conditioned on L0,
    #    bin medians smoothed [0.25, 0.5, 0.25]
    bins = np.clip((l0 * 32).astype(int), 0, 31)
    med = np.zeros(32, np.float32)
    flat_b, flat_d = bins.ravel(), D.ravel()
    for b in range(32):
        vals = flat_d[flat_b == b]
        med[b] = float(np.median(vals)) if vals.size else 0.0
    padded = np.pad(med, 1, mode="edge")
    med = (np.float32(0.25) * padded[:-2] + np.float32(0.5) * padded[1:-1] +
           np.float32(0.25) * padded[2:]).astype(np.float32, copy=False)
    # Calibration guard (run_04 suite): bin-median subtraction is only valid
    # when D really is a function of L (global tone curve). On a gradient
    # sky, L correlates with position, so subtracting medians corrupts
    # spatial fields (vignette/grad residuals become blob-like). Gate on
    # variance explained: tone curves ~100%, spatial edits far below.
    # Interpolate between bin centres (not a step field): a step field leaves
    # within-bin trend residual (bin width x curve slope) that follows
    # L-texture and reads as blob Hessian on bimodal scenes (run_04 audit).
    centers = (np.arange(32, dtype=np.float32) + np.float32(0.5)) / np.float32(32.0)
    tone_field = np.interp(l0.ravel(), centers, med).reshape(l0.shape).astype(np.float32, copy=False)
    var_d = float(np.var(D))
    if var_d > 1e-12:
        explained = 1.0 - float(np.var(D - tone_field)) / var_d
    else:
        explained = 1.0
    if explained >= 0.85:
        D = D - tone_field
    # 2) subtract global low-order field (vignette/wide gradients): degree-4
    #    2D polynomial least-squares fit at 64px, predicted at full res
    fh, fw = 64, max(8, int(round(64 * w / max(h, 1))))
    if max(h, w) > 64:
        d_small = _resize_field(D, fh, fw)
    else:
        d_small, fh, fw = D, h, w
    yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)
    xn, yn = xx / max(fw - 1, 1) * 2 - 1, yy / max(fh - 1, 1) * 2 - 1
    terms = [(i, j) for i in range(5) for j in range(5 - i)]
    A = np.stack([(xn ** i * yn ** j).ravel() for i, j in terms], axis=1).astype(np.float64)
    coef, *_ = np.linalg.lstsq(A, d_small.ravel().astype(np.float64), rcond=None)
    yyF, xxF = np.mgrid[0:h, 0:w].astype(np.float32)
    xnF, ynF = xxF / max(w - 1, 1) * 2 - 1, yyF / max(h - 1, 1) * 2 - 1
    field = np.zeros((h, w), np.float64)
    for c, (i, j) in zip(coef, terms):
        field += c * (xnF ** i * ynF ** j)
    D = (D - field.astype(np.float32)).astype(np.float32, copy=False)
    # 3) smoothness gate from the ORIGINAL lightness gradient. Dilation is
    #    computed at <=256px (gate is coarse by design) and upsampled.
    g0 = _grad_mag(l0)
    gh, gw = (256, max(8, int(round(256 * w / max(h, 1))))) if max(h, w) > 256 else (h, w)
    g_small = _resize_field(gaussian_blur(g0, 1.5), gh, gw) if (gh, gw) != (h, w) else gaussian_blur(g0, 1.5)
    # 4) multi-scale Hessian blobness, definite-sign only
    r_best = 0.0
    for frac in (0.02, 0.04, 0.07):
        sigma = max(1.0, frac * side)
        ds = gaussian_blur(D, sigma)
        l1, l2 = _hessian_eigs(ds)
        resp = np.where(l1 * l2 > 0, (np.float32(sigma) ** 2) * np.minimum(np.abs(l1), np.abs(l2)), 0.0)
        rad = int(round(4 * sigma * gh / max(h, 1)))  # 4*sigma_k in gate pixels
        dilated = _dilate(g_small, max(rad, 1))
        if (gh, gw) != (h, w):
            dilated = _resize_field(dilated, h, w)
        S = np.float32(1.0) - ss5(np.float32(0.003), np.float32(0.010), dilated)
        sel = S > 0.5
        # Exclude a sigma-wide border: polynomial extrapolation + reflect-
        # padded Hessian manufacture definite curvature at edges (run_05:
        # portrait/dusk stress responses peaked at x=0/y=0). Interior blobs
        # (all calibration rows) are unaffected.
        m = int(np.ceil(sigma))
        if m > 0 and min(h, w) > 2 * m + 4:
            sel[:m, :] = sel[-m:, :] = False
            sel[:, :m] = sel[:, -m:] = False
        if sel.sum() < 50:
            continue
        vals = (S * resp)[sel]
        # P99.9 (calibrated, run_04): P99.5 misses the peak of sigma=3% blobs
        # whose above-half-max area is <0.5% of frame; gate S>0.5 already
        # restricts to smooth-before pixels so the tail is blob-dominated.
        r_k = float(np.percentile(vals, 99.9))
        r_best = max(r_best, r_k)
    from vyse_eye.oklab import smootherstep01
    # ss5(0.03, 0.06) calibrated (run_04): weakest required blob row
    # (0.25 EV, sigma=10%) lands at r~0.045 -> P~0.50; legitimate targeted
    # edits (hsl on a blue window, clarity on stone) land at r<=0.032 -> ~0.
    P = float(smootherstep01(np.array([(r_best - 0.03) / 0.03], np.float32))[0])
    return P, r_best


def smudge_penalty(y0: np.ndarray, y1: np.ndarray, l0: np.ndarray) -> tuple[float, float]:
    """Gain-field mid-frequency smudge penalty (Schema v2, run_04).

    Y0/Y1 are luminance fields (linear luminance, or L**3 in analyze_oklab),
    L0 the original Oklab lightness. Returns (P_smudge, r): computed at
    256px and additionally at 1024px when the input is at least 1024px on
    the long side, taking the max P. Calibrated in
    tests/test_critic_calibration.py: localized Gaussian gain blobs
    (0.25/0.5/1.0 EV) score >=0.4/>=0.9/1.0; graduated filters, vignettes,
    guided semantic dodges and global exposure/tone score ~0.

    Known limitations (run_04 audit):
      * a large semantic region that is also L-segregated (e.g. `sem sky`)
        has its gain partially absorbed by the L-bin medians, manufacturing
        a complementary residual field along L-isocontours that can score
        high. Skin dodges (L bins shared with non-skin) are unaffected.
      * strong *saturated* vignettes (engine amount <= -0.3, plateau+smooth
        ring) are not representable by the degree-4 fit; their residual can
        score high. Quadratic/gentle vignettes score ~0 (calibration row).
    Small / wide-ramp locals (grad, rad, cells+range) are unaffected."""
    y0 = np.asarray(y0, np.float32); y1 = np.asarray(y1, np.float32); l0 = np.asarray(l0, np.float32)
    h, w = y0.shape[:2]

    def scaled(th, tw):
        return (_resize_field(y0, th, tw), _resize_field(y1, th, tw), _resize_field(l0, th, tw))

    if max(h, w) > 256:
        th, tw = 256, max(8, int(round(256 * w / h)))
        P, r = _smudge_at_res(*scaled(th, tw))
    else:
        P, r = _smudge_at_res(y0, y1, l0)
    if max(h, w) >= 1024:
        th, tw = 1024, max(8, int(round(1024 * w / h)))
        P2, r2 = _smudge_at_res(*scaled(th, tw))
        if P2 > P:
            P, r = P2, r2
    return float(P), float(r)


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
    # gain-field smudge (Schema v2): Y ~ L^3 is luminance-proportional, so
    # log2 gain is exact for exposure-like edits and ~0 for pure WB/grade.
    y_b = np.clip(before_oklab[..., 0], 0.0, None) ** 3
    y_a = np.clip(after_oklab[..., 0], 0.0, None) ** 3
    p_smudge, r_smudge = smudge_penalty(y_b, y_a, before_oklab[..., 0])
    rep.smudge, rep.smudge_r = p_smudge, r_smudge
    if p_smudge > 0.05:
        rep.issues.append(Issue("smudge", float(p_smudge),
                                f"mid-frequency gain blob in smooth regions (r={r_smudge:.3f}, "
                                f"P_smudge={p_smudge:.2f}) — localised dodge/burn smudge suspected"))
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
        fixes.append({"op": "tone_curve", "scope": "global", "highlights": -0.25})
    if rep.shadow_clip_delta_pct > 2.0:
        fixes.append({"op": "tone_curve", "scope": "global", "shadows": 0.3})
    if any(i.kind == "skin_tone_drift" for i in rep.issues):
        fixes.append({"op": "oklab_wb", "scope": "subject_skin", "delta_a": -0.01, "delta_b": -0.02})
    if rep.halo_count > 0:
        fixes.append({"op": "clarity_grain", "scope": "global", "micro_contrast": -0.15})
    if any(i.kind == "smooth_region_banding" for i in rep.issues):
        # soften the offending local move: gentler EV on a wide radial filter
        fixes.append({"op": "local", "ev": -0.2,
                      "shape": {"t": "rad", "c": [0.5, 0.5], "r": 0.45}})
    if any(i.kind == "smudge" for i in rep.issues):
        fixes.append({"op": "local", "ev": -0.2,
                      "shape": {"t": "grad", "from": [0.5, 0.0], "to": [0.5, 0.45]}})
    return fixes


__all__ = ["Issue", "CriticReport", "analyze_images", "analyze_oklab", "count_halos",
           "halo_at_mask_edge", "smooth_region_banding", "smudge_penalty", "suggested_fix"]
