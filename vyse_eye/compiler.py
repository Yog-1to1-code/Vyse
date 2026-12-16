"""Main entry: image -> Photo-IR text block (<650 tokens, pure text+numbers).

Layout: size line, telemetry, semantic layers, brightest/darkest cells,
then the 16x16 LL-AA-BB-FF grid (columns A-P, rows 1-16).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vyse_eye.grid_encoder import GridEncoding, cell_ref, encode_from_oklab
from vyse_eye.image_io import load_srgb_float32
from vyse_eye.layers import LayerSummary, analyze_layers
from vyse_eye.oklab import linear_srgb_to_oklab, srgb_to_linear
from vyse_eye.telemetry import Telemetry, compute_region_wb, compute_telemetry, estimate_key_light


@dataclass
class PhotoIR:
    width: int
    height: int
    telemetry: Telemetry
    grid: GridEncoding
    layers: list[LayerSummary]
    text: str
    depth_separation: float | None = None
    layer_method: str = "heuristic_fallback"

    def __str__(self) -> str:
        return self.text

    def approx_tokens(self) -> int:
        return max(1, len(self.text) // 4)


ANALYSIS_MAX_DIM = 1024


def _downscale_for_analysis(srgb: np.ndarray, max_dim: int) -> np.ndarray:
    """Area-average downscale for Eye only (Engine stays native-res).

    A 16x16 grid + global telemetry need ~64px/cell, not 12MP; full-res
    float64 Oklab cost ~6s/frame on audit photos vs the <300ms target.
    Foveal zoom (grid_encoder.zoom_cell) intentionally stays native-res."""
    h, w = srgb.shape[:2]
    if max(h, w) <= max_dim:
        return srgb
    scale = max_dim / max(h, w)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    try:
        import cv2
        return cv2.resize(srgb, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32)
    except Exception:
        from PIL import Image
        return (np.asarray(Image.fromarray((np.clip(srgb, 0, 1) * 255).astype(np.uint8)).resize((nw, nh), Image.BOX)).astype(np.float32) / 255.0)


def compile_photo_ir(srgb: np.ndarray, analysis_max_dim: int = ANALYSIS_MAX_DIM) -> PhotoIR:
    h0, w0 = srgb.shape[:2]
    work = _downscale_for_analysis(srgb, analysis_max_dim)
    oklab = linear_srgb_to_oklab(srgb_to_linear(work))
    telemetry = compute_telemetry(oklab)
    grid = encode_from_oklab(oklab)
    analysis = analyze_layers(work, oklab)
    layers = analysis.summaries
    # Phase-2 telemetry enrichments: region WB, depth-aware key light, neural skin stats.
    telemetry.region_wb = {
        "subject_skin": compute_region_wb(oklab, {"subject_skin": analysis.masks["subject_skin"]})["subject_skin"],
        "subject_body": compute_region_wb(oklab, {"subject_body": analysis.masks["subject_body"]})["subject_body"],
        "sky": compute_region_wb(oklab, {"sky": analysis.masks["sky"]})["sky"],
        "background": compute_region_wb(oklab, {"background": analysis.masks["background"]})["background"],
    }
    telemetry.key_light = estimate_key_light(
        oklab, depth=analysis.depth_rank_map, mask=analysis.masks.get("subject_body"))
    if analysis.method != "heuristic_fallback":
        skin_mask = analysis.masks["subject_skin"]
        telemetry.skin_pct = float(skin_mask.mean() * 100.0)
        telemetry.skin_mean_lab = (tuple(float(v) for v in oklab[skin_mask].mean(axis=0))  # type: ignore[assignment]
                                   if skin_mask.any() else None)
    h, w = work.shape[:2]
    if (w, h) != (w0, h0):
        # Layer bboxes were measured at analysis res; report them in original-image coords.
        from dataclasses import replace as _replace
        scaled = []
        for lay in layers:
            if lay.bbox is not None:
                x0, y0, x1, y1 = lay.bbox
                lay = _replace(lay, bbox=(round(x0 * w0 / w), round(y0 * h0 / h),
                                         round(x1 * w0 / w), round(y1 * h0 / h)))
            scaled.append(lay)
        layers = scaled
    br, bc = grid.find_brightest_cell()
    dark_idx = int(np.argmin(grid.cells[..., 0]))
    dr, dc = divmod(dark_idx, grid.cols)
    lines = [
        "PHOTO-IR v1 (Oklab perceptual telemetry; grid cols A-P rows 1-16; "
        "cell=LLAABBFF: LL 00-99 lightness, AA 50=neutral red-green, "
        "BB 50=neutral yellow-blue, FF texture energy)",
        f"Image: {w0}x{h0}" + (f" (analysis {w}x{h})" if (w, h) != (w0, h0) else ""),
        "== Global telemetry ==",
        telemetry.to_text(),
        "== Semantic layers ==",
        *[l.to_text() for l in layers],
        (f"Depth: subject-vs-background separation={analysis.depth_separation:.3f} (rank 0=near..1=far) [{analysis.method}]"
         if analysis.depth_separation is not None else f"Depth unavailable [{analysis.method}]"),
        "== Extremes ==",
        f"Brightest cell {cell_ref(br, bc)} token={grid.token(br, bc)}",
        f"Darkest cell {cell_ref(dr, dc)} token={grid.token(dr, dc)}",
        "== 16x16 grid (rows 1-16 top-bottom, cols A-P left-right) ==",
        "     " + " ".join(f"{chr(ord('A')+c):>8}" for c in range(16)),
    ]
    for r in range(16):
        lines.append(f"r{r+1:<2} " + " ".join(
            f"{int(v[0]):02d}{int(v[1]):02d}{int(v[2]):02d}{int(v[3]):02d}" for v in grid.cells[r]))
    text = "\n".join(lines)
    return PhotoIR(w0, h0, telemetry, grid, layers, text,
                   depth_separation=analysis.depth_separation, layer_method=analysis.method)


def encode_image(path_or_array) -> str:
    """Encode an image path or gamma-sRGB array -> Photo-IR string."""
    return compile_photo_ir(load_srgb_float32(path_or_array)).text


def encode_image_ir(path_or_array) -> PhotoIR:
    return compile_photo_ir(load_srgb_float32(path_or_array))


__all__ = ["PhotoIR", "compile_photo_ir", "encode_image", "encode_image_ir"]
