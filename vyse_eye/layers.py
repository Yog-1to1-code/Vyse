"""Semantic/depth layer summaries.

Real models (Depth Anything V2 Small, FastSAM/SAM2) are **lazy-imported**:
if installed they are used; otherwise a deterministic colour/texture
heuristic fallback runs so Phase 1 works end-to-end on CPU immediately.
Fallback masks are honest colour-model heuristics, labelled
``method="heuristic_fallback"`` in every summary - they are not claimed
to be neural segmentation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vyse_eye.oklab import linear_srgb_to_oklab, srgb_to_linear
from vyse_eye.telemetry import skin_mask_oklab


@dataclass
class LayerSummary:
    name: str
    bbox: tuple[int, int, int, int] | None  # (x0,y0,x1,y1) px, None if absent
    mean_lab: tuple[float, float, float] | None
    noise_sigma: float
    depth_rank: float | None  # 0=nearest .. 1=farthest, None unknown
    coverage_pct: float
    method: str = "heuristic_fallback"

    def to_text(self) -> str:
        if self.bbox is None:
            return f"{self.name}: absent (0.0%)"
        m = self.mean_lab or (0.0, 0.0, 0.0)
        return (
            f"{self.name}: bbox=({self.bbox[0]},{self.bbox[1]})-({self.bbox[2]},{self.bbox[3]}) "
            f"cover={self.coverage_pct:.1f}% meanLL={m[0]:.3f} meanAA={m[1]:+.3f} meanBB={m[2]:+.3f} "
            f"noise={self.noise_sigma:.4f} depth={self.depth_rank if self.depth_rank is None else round(self.depth_rank,2)} [{self.method}]"
        )


def _bbox(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def _summarize(name: str, mask: np.ndarray, oklab: np.ndarray, depth_rank, method="heuristic_fallback") -> LayerSummary:
    h, w = mask.shape
    if not mask.any():
        return LayerSummary(name, None, None, 0.0, None, 0.0, method)
    vals = oklab[mask]
    mean_lab = tuple(float(v) for v in vals.mean(axis=0))  # type: ignore[assignment]
    # noise sigma: MAD of L inside mask (texture/noise proxy)
    med = np.median(vals[:, 0])
    sigma = float(1.4826 * np.median(np.abs(vals[:, 0] - med)))
    return LayerSummary(
        name=name,
        bbox=_bbox(mask),
        mean_lab=mean_lab,  # type: ignore[arg-type]
        noise_sigma=sigma,
        depth_rank=float(depth_rank) if depth_rank is not None else None,
        coverage_pct=float(mask.mean() * 100.0),
        method=method,
    )


def _try_neural_masks(oklab: np.ndarray, srgb: np.ndarray):
    """Attempt Depth Anything V2 / FastSAM if importable. Returns (masks, ranks, method) or None."""
    # Kept deliberately defensive: any env/model problem -> fallback, never crash Phase 1.
    try:
        import torch  # noqa: F401
    except Exception:
        return None
    return None  # wired in Phase 2; heuristics below are the Phase-1 path


def fallback_masks(oklab: np.ndarray) -> dict[str, np.ndarray]:
    """Deterministic colour/physics masks from Oklab (no neural net)."""
    h, w = oklab.shape[:2]
    L, a, b = oklab[..., 0], oklab[..., 1], oklab[..., 2]
    skin = skin_mask_oklab(oklab)
    yy, xx = np.mgrid[0:h, 0:w]
    top = yy < int(h * 0.45)
    # Sky proxy: upper frame, bright, blue-leaning (b<0) and low chroma noise.
    sky = top & (L > 0.55) & (b < 0.02) & (np.abs(a) < 0.12)
    # Subject proxy: skin dilated by centre-weighted region of high texture.
    # (Centre prior is a photo-composition heuristic, stated openly.)
    cx, cy = w / 2.0, h / 2.0
    dist = np.sqrt(((xx - cx) / max(w, 1)) ** 2 + ((yy - cy) / max(h, 1)) ** 2)
    subject = skin | ((dist < 0.38) & (L > 0.08) & (L < 0.97))
    if skin.any():
        subject = subject | skin
    # Bright distractions: very bright small regions outside subject & sky.
    bright = (L > 0.92) & (~subject) & (~sky)
    background = ~(subject | sky)
    return {
        "subject_skin": skin.astype(bool),
        "subject_body": subject.astype(bool),
        "sky": sky.astype(bool),
        "background": background.astype(bool),
        "bright_distractions": bright.astype(bool),
    }


def semantic_layers(image, oklab: np.ndarray | None = None) -> list[LayerSummary]:
    """Full layer summary list for Photo-IR (neural if available, else fallback).

    Pass a precomputed ``oklab`` (same resolution as ``image``) to avoid a
    second full-frame sRGB->linear->Oklab conversion (audit fix: Eye was
    converting the frame twice)."""
    from vyse_eye.image_io import load_srgb_float32

    srgb = load_srgb_float32(image)
    if oklab is None:
        oklab = linear_srgb_to_oklab(srgb_to_linear(srgb))
    neural = _try_neural_masks(oklab, srgb)
    if neural is not None:  # pragma: no cover - future path
        masks, ranks, method = neural
    else:
        masks, ranks, method = fallback_masks(oklab), {
            "subject_skin": 0.15, "subject_body": 0.25, "sky": 0.9,
            "background": 0.8, "bright_distractions": 0.85,
        }, "heuristic_fallback"
    return [_summarize(n, m, oklab, ranks.get(n), method) for n, m in masks.items()]


def resolve_named_mask(name: str, oklab: np.ndarray) -> np.ndarray:
    """Float mask [0,1] for a named scope, from the fallback masks (Phase 1)."""
    masks = fallback_masks(oklab)
    if name not in masks:
        raise KeyError(f"unknown mask scope {name!r}; available: {sorted(masks)}")
    return masks[name].astype(np.float32)


__all__ = ["LayerSummary", "semantic_layers", "fallback_masks", "resolve_named_mask"]
