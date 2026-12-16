"""Main entry: image -> Photo-IR text block (<650 tokens, pure text+numbers).

Layout: size line, telemetry, semantic layers, brightest/darkest cells,
then the 16x16 LL-AA-BB-FF grid (columns A-P, rows 1-16).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vyse_eye.grid_encoder import GridEncoding, cell_ref, encode_from_oklab, pack_grid_cells, pack_values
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


def _v2_header(ir_w, ir_h, telemetry, layers, grid, depth_separation, layer_method) -> str:
    """Compact Photo-IR v2 header: every integer packed as ONE codebook char
    (1 real Qwen3 token each). Layout (see read_guide.md):
      IR2 {W}x{H} m{N|H}
      Z {11 zone tenths-%}
      C {clipS_tenths, clipH_tenths, kelvin, tint_x1000+8000, warmth_x1000+8000}
      W {skinK, bodyK, skyK, bgK} (0=absent)
      K {mode 0=diffuse/1=directional, conf_x1000, az+1 (0=none), el}
      skin|body|sky|bg|bright {cov_tenths, bbox16 x4, lab(Lx1000,ax1000+8000,bx1000+8000), noise_x1000, depth_x100}
      X {bright_idx, dark_idx, depthsep_x1000}
    """
    t = telemetry
    lines = [f"IR2 {ir_w}x{ir_h} m{'N' if layer_method != 'heuristic_fallback' else 'H'}"]
    lines.append("Z " + pack_values(*[round(float(z) * 10) for z in t.zone_pct]))
    lines.append("C " + pack_values(round(t.shadow_clip_pct * 10), round(t.highlight_clip_pct * 10),
                                     round(t.est_kelvin), round(t.tint * 1000) + 8000, round(t.warmth * 1000) + 8000))
    def _rk(k):
        r = (t.region_wb or {}).get(k, {})
        return r.get("est_kelvin", 0) if r.get("present") else 0
    lines.append("W " + pack_values(_rk("subject_skin"), _rk("subject_body"), _rk("sky"), _rk("background")))
    k = t.key_light or {}
    mode = 1 if k.get("azimuth_deg") is not None else 0
    lines.append("K " + pack_values(mode, round((k.get("confidence") or 0) * 1000),
                                     (round(k["azimuth_deg"]) + 1 if mode else 0),
                                     (round(k["elevation_deg"]) if mode else 0)))
    short = {"subject_skin": "skin", "subject_body": "body", "sky": "sky",
             "background": "bg", "bright_distractions": "bright"}
    for lay in layers:
        if lay.bbox is None:
            lines.append(short[lay.name] + " " + pack_values(*([0] * 10)))
            continue
        x0, y0, x1, y1 = lay.bbox
        m = lay.mean_lab or (0.0, 0.0, 0.0)
        lines.append(short[lay.name] + " " + pack_values(
            round(lay.coverage_pct * 10), round(x0 * 16 / ir_w), round(y0 * 16 / ir_h),
            round(x1 * 16 / ir_w), round(y1 * 16 / ir_h), round(m[0] * 1000),
            round(m[1] * 1000) + 8000, round(m[2] * 1000) + 8000,
            round(lay.noise_sigma * 1000), round(lay.depth_rank * 100) if lay.depth_rank is not None else 0))
    br, bc = grid.find_brightest_cell()
    di = int(np.argmin(grid.cells[..., 0])); dr, dc = divmod(di, grid.cols)
    lines.append("X " + pack_values(br * 16 + bc, dr * 16 + dc, round((depth_separation or 0) * 1000)))
    return "\n".join(lines)


def compile_photo_ir(srgb: np.ndarray, analysis_max_dim: int = ANALYSIS_MAX_DIM, format: str = "v2") -> PhotoIR:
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
    if format == "v2":
        text = _v2_header(w0, h0, telemetry, layers, grid, analysis.depth_separation, analysis.method) \
            + "\n" + pack_grid_cells(grid.cells)
    elif format == "v1":
        text = "\n".join(lines)
    else:
        raise ValueError(f"unknown Photo-IR format {format!r} (expected 'v2' or 'v1')")
    return PhotoIR(w0, h0, telemetry, grid, layers, text,
                   depth_separation=analysis.depth_separation, layer_method=analysis.method)


def encode_image(path_or_array, format: str = "v2") -> str:
    """Encode an image path or gamma-sRGB array -> Photo-IR string (v2 packed default)."""
    return compile_photo_ir(load_srgb_float32(path_or_array), format=format).text


def encode_image_ir(path_or_array, format: str = "v2") -> PhotoIR:
    return compile_photo_ir(load_srgb_float32(path_or_array), format=format)


__all__ = ["PhotoIR", "compile_photo_ir", "encode_image", "encode_image_ir"]
