"""Semantic/depth layer analysis (Phase 2 neural, Phase-1 heuristic fallback).

Neural path (lazy-loaded, cached, local):
  * SegFormer-B0 (ADE20k) via transformers — person (subject_body) and sky masks.
    Class indices resolved by label name from the model config (not hardcoded).
  * Depth Anything V2 Small via transformers — disparity-like output
    (higher = nearer, verified on audit photos) inverted to depth_rank
    (0 = nearest, 1 = farthest) after percentile normalisation.
Device: CUDA if available, else CPU (MPS measured slower for Depth Anything
on Apple Silicon). Override with VYSE_DEVICE=mps|cpu|cuda.
If torch/transformers/models are unavailable the deterministic colour
heuristics run instead (labelled heuristic_fallback) so Phase 1 behaviour
never hard-crashes offline.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from vyse_eye.oklab import linear_srgb_to_oklab, srgb_to_linear
from vyse_eye.telemetry import skin_mask_oklab

SEG_MODEL = "nvidia/segformer-b0-finetuned-ade-512-512"
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
SKIN_CHROMA_FLOOR = 0.055

_MODEL_CACHE: dict = {}
_MASK_CACHE: dict = {}


@dataclass
class LayerSummary:
    name: str
    bbox: tuple[int, int, int, int] | None
    mean_lab: tuple[float, float, float] | None
    noise_sigma: float
    depth_rank: float | None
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


@dataclass
class LayerAnalysis:
    masks: dict
    depth_rank_map: np.ndarray | None  # 0 near .. 1 far, HxW float32
    summaries: list
    method: str
    depth_separation: float | None  # |rank(subject)-rank(background)|
    person_present: bool


def _bbox(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def _summarize(name, mask, oklab, depth_rank, method) -> LayerSummary:
    if not np.asarray(mask).any():
        return LayerSummary(name, None, None, 0.0, None, 0.0, method)
    vals = oklab[mask]
    mean_lab = tuple(float(v) for v in vals.mean(axis=0))
    med = np.median(vals[:, 0])
    sigma = float(1.4826 * np.median(np.abs(vals[:, 0] - med)))
    return LayerSummary(name=name, bbox=_bbox(mask), mean_lab=mean_lab,  # type: ignore[arg-type]
                        noise_sigma=sigma,
                        depth_rank=float(depth_rank) if depth_rank is not None else None,
                        coverage_pct=float(np.asarray(mask).mean() * 100.0), method=method)


def _device():
    env = os.environ.get("VYSE_DEVICE", "").lower()
    import torch
    if env in ("mps", "cuda", "cpu"):
        return torch.device(env)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _load_segformer():
    if "seg" in _MODEL_CACHE:
        return _MODEL_CACHE["seg"]
    try:
        import torch  # noqa: F401
        from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
        proc = AutoImageProcessor.from_pretrained(SEG_MODEL, local_files_only=_local_only())
        model = SegformerForSemanticSegmentation.from_pretrained(SEG_MODEL, local_files_only=_local_only()).to(_device()).eval()
        inv = {int(k): v for k, v in model.config.id2label.items()}
        idx = {v: k for k, v in inv.items()}
        _MODEL_CACHE["seg"] = (proc, model, idx)
    except Exception as exc:
        _MODEL_CACHE["seg"] = None
        _MODEL_CACHE["seg_error"] = f"{type(exc).__name__}: {exc}"
    return _MODEL_CACHE["seg"]


def _load_depth():
    if "depth" in _MODEL_CACHE:
        return _MODEL_CACHE["depth"]
    try:
        import torch  # noqa: F401
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        proc = AutoImageProcessor.from_pretrained(DEPTH_MODEL, local_files_only=_local_only())
        model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL, local_files_only=_local_only()).to(_device()).eval()
        _MODEL_CACHE["depth"] = (proc, model)
    except Exception as exc:
        _MODEL_CACHE["depth"] = None
        _MODEL_CACHE["depth_error"] = f"{type(exc).__name__}: {exc}"
    return _MODEL_CACHE["depth"]


def neural_available() -> bool:
    return _load_segformer() is not None


def _local_only() -> bool:
    return os.environ.get("VYSE_NO_DOWNLOAD", "") == "1" or os.environ.get("VYSE_LOCAL_FILES_ONLY", "") == "1"


def _neural_masks_and_depth(srgb: np.ndarray):
    """(person, sky, depth_rank_map|None) at srgb resolution, or None if unavailable."""
    try:
        import torch
        import torch.nn.functional as F
    except Exception:
        return None  # torch absent (lean Mac install): heuristic fallback upstream
    from PIL import Image

    seg = _load_segformer()
    if seg is None:
        return None
    proc, model, idx = seg
    pil = Image.fromarray((np.clip(srgb, 0, 1) * 255 + 0.5).astype(np.uint8))
    h, w = srgb.shape[:2]
    dev = _device()
    with torch.no_grad():
        inputs = proc(images=pil, return_tensors="pt")
        inputs = {k: v.to(dev) for k, v in inputs.items()}
        logits = model(**inputs).logits
        up = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)[0]
        cls = up.argmax(0).cpu().numpy()
    person = cls == idx.get("person", -1)
    sky = cls == idx.get("sky", -2)
    depth_rank = None
    dep = _load_depth()
    if dep is not None:
        dproc, dmodel = dep
        with torch.no_grad():
            dinputs = dproc(images=pil, return_tensors="pt")
            dinputs = {k: v.to(dev) for k, v in dinputs.items()}
            disparity = dmodel(**dinputs).predicted_depth
            dmap = F.interpolate(disparity.unsqueeze(1), size=(h, w), mode="bilinear",
                                 align_corners=False)[0, 0].cpu().numpy().astype(np.float32)
        lo, hi = np.percentile(dmap, 2), np.percentile(dmap, 98)
        norm = np.clip((dmap - lo) / max(hi - lo, 1e-9), 0, 1).astype(np.float32)
        depth_rank = (1.0 - norm).astype(np.float32)  # disparity -> far=1
    return person, sky, depth_rank


def fallback_masks(oklab: np.ndarray) -> dict:
    """Deterministic colour/physics masks (offline fallback only)."""
    h, w = oklab.shape[:2]
    L, a, b = oklab[..., 0], oklab[..., 1], oklab[..., 2]
    skin = skin_mask_oklab(oklab)
    yy, xx = np.mgrid[0:h, 0:w]
    # Improved sky fallback: bright, smooth, top-connected component (no b<0.02 rule).
    smooth = L > 0.5
    try:
        import cv2
        n, lab, stats, _ = cv2.connectedComponentsWithStats(smooth.astype(np.uint8), connectivity=8)
        top_labels = set(np.unique(lab[0])) - {0}
        sky = np.isin(lab, list(top_labels)) & smooth if top_labels else smooth & (yy < h * 0.45)
    except Exception:
        sky = smooth & (yy < int(h * 0.45))
    cx, cy = w / 2.0, h / 2.0
    dist = np.sqrt(((xx - cx) / max(w, 1)) ** 2 + ((yy - cy) / max(h, 1)) ** 2)
    subject = skin | ((dist < 0.38) & (L > 0.08) & (L < 0.97))
    bright = (L > 0.92) & (~subject) & (~sky)
    return {
        "subject_skin": skin.astype(bool),
        "subject_body": subject.astype(bool),
        "sky": sky.astype(bool),
        "background": (~(subject | sky)).astype(bool),
        "bright_distractions": bright.astype(bool),
    }


def _mean_depth(depth_rank, mask):
    if depth_rank is None or mask is None or not np.asarray(mask).any():
        return None
    return float(depth_rank[np.asarray(mask, dtype=bool)].mean())


def analyze_layers(srgb: np.ndarray, oklab: np.ndarray) -> LayerAnalysis:
    """Full layer analysis at the given (analysis) resolution."""
    colour_skin = skin_mask_oklab(oklab)
    chroma = np.sqrt(oklab[..., 1] ** 2 + oklab[..., 2] ** 2)
    strong_skin = colour_skin & (chroma >= SKIN_CHROMA_FLOOR)
    neural = _neural_masks_and_depth(srgb)
    if neural is not None:
        person, sky, depth_rank = neural
        method = "segformer-b0+depth-anything-v2-small" if depth_rank is not None else "segformer-b0"
        skin = strong_skin & person
        masks = {
            "subject_skin": skin,
            "subject_body": person,
            "sky": sky,
            "background": (~person) & (~sky),
            "bright_distractions": (oklab[..., 0] > 0.92) & (~person) & (~sky),
        }
    else:
        depth_rank = None
        method = "heuristic_fallback"
        masks = fallback_masks(oklab)
        masks["subject_skin"] = strong_skin
        person = masks["subject_body"]
    summaries = [_summarize(n, m, oklab, _mean_depth(depth_rank, m), method) for n, m in masks.items()]
    sep = None
    rs, rb = _mean_depth(depth_rank, masks["subject_body"]), _mean_depth(depth_rank, masks["background"])
    if rs is not None and rb is not None:
        sep = float(abs(rs - rb))
    return LayerAnalysis(masks=masks, depth_rank_map=depth_rank, summaries=summaries,
                         method=method, depth_separation=sep,
                         person_present=bool(np.asarray(person).any()))


def semantic_layers(image, oklab: np.ndarray | None = None) -> list:
    """Back-compat wrapper: summaries only."""
    from vyse_eye.image_io import load_srgb_float32
    srgb = load_srgb_float32(image)
    if oklab is None:
        oklab = linear_srgb_to_oklab(srgb_to_linear(srgb))
    return analyze_layers(srgb, oklab).summaries


def _fingerprint(srgb: np.ndarray) -> bytes:
    import hashlib
    thumb = np.asarray(srgb[:: max(1, srgb.shape[0] // 32), :: max(1, srgb.shape[1] // 32)])
    return hashlib.sha1(thumb.tobytes()).digest()[:12] + str(srgb.shape).encode()


def get_masks_for_scope(linear_rgb: np.ndarray) -> dict:
    """Masks (bool dict) for engine scope resolution, cached by image fingerprint."""
    from vyse_eye.oklab import linear_to_srgb
    srgb = linear_to_srgb(np.clip(linear_rgb, 0.0, None))
    key = _fingerprint(srgb)
    hit = _MASK_CACHE.get(key)
    if hit is not None and tuple(hit[0]) == tuple(srgb.shape[:2]):
        return hit[1]
    oklab = linear_srgb_to_oklab(np.asarray(linear_rgb, np.float32))
    analysis = analyze_layers(srgb, oklab)
    _MASK_CACHE.clear()
    _MASK_CACHE[key] = (srgb.shape[:2], analysis.masks)
    return analysis.masks


def resolve_named_mask(name: str, oklab: np.ndarray) -> np.ndarray:
    """Float mask [0,1] for a named scope. Neural if loaded, else fallback."""
    from vyse_eye.oklab import oklab_to_srgb
    masks = analyze_layers(oklab_to_srgb(oklab), oklab).masks if neural_available() else fallback_masks(oklab)
    if name not in masks:
        raise KeyError(f"unknown mask scope {name!r}; available: {sorted(masks)}")
    return masks[name].astype(np.float32)


__all__ = ["LayerSummary", "LayerAnalysis", "semantic_layers", "analyze_layers",
           "fallback_masks", "resolve_named_mask", "get_masks_for_scope",
           "neural_available", "SEG_MODEL", "DEPTH_MODEL"]
