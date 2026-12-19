"""Main entry: image -> Photo-IR text block (~950-1100 real Qwen3 tokens).

Layout (v2, default): readable ASCII header (zones, clipping, region WB,
key light, layers) + 12x12 LLABF grid (columns A-L, rows 1-12).
Format v1 (verbose decimal) retained for debugging.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vyse_eye.grid_encoder import GRID, GridEncoding, cell_ref, encode_from_oklab
from vyse_eye.image_io import load_srgb_float32
from vyse_eye.layers import LayerSummary, analyze_layers, analyze_layers_batch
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

    A 12x12 grid + global telemetry need ~85px/cell, not 12MP; full-res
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
    """Compact ASCII Photo-IR v2 header (natural digits, no packing).

    Run_05c BPE compression (measured V7 on CPU: total prompt+completion
    p95 5187 -> 2631 tokens): terse labels defined in the read guide;
    Zone-X band (L>=0.91) is NOT clipping (clip = L>=0.995 / L<=0.005);
    extremes/legend lines dropped (guide carries the legend)."""
    from vyse_eye.telemetry import ZONE_NAMES
    t = telemetry
    method = "neural" if layer_method != "heuristic_fallback" else "heuristic"
    zones = " ".join(f"{n}:{round(float(z))}" for n, z in zip(ZONE_NAMES, t.zone_pct))
    lines = [
        f"Photo-IR v2 {ir_w}x{ir_h} layers={method}",
        f"Zones {zones}",
        f"Clip sh {t.shadow_clip_pct:.1f}% hi {t.highlight_clip_pct:.1f}%",
        f"Mean L{t.mean_lab[0]:.3f} a{t.mean_lab[1]:+.3f} b{t.mean_lab[2]:+.3f} "
        f"~{t.est_kelvin:.0f}K",
    ]
    def _wb(name):
        r = (t.region_wb or {}).get(name, {})
        if not r.get("present"):
            short = {"subject_skin": "skin", "subject_body": "body", "sky": "sky", "background": "bg"}
            return f"{short.get(name, name)} -"
        short = {"subject_skin": "skin", "subject_body": "body", "sky": "sky", "background": "bg"}
        return f"{short.get(name, name)} {r['est_kelvin']}K"
    _short = {"subject_skin": "skin", "subject_body": "body", "sky": "sky", "background": "bg", "bright_distractions": "bright"}
    lines.append("RegionWB " + " | ".join(_wb(n) for n in ("subject_skin", "subject_body", "sky", "background")))
    lines.append(f"Skin {t.skin_pct:.1f}%")
    k = t.key_light or {}
    if k.get("azimuth_deg") is None:
        lines.append(f"Key diffuse cf {k.get('confidence', 0):.2f}")
    else:
        lines.append(f"Key az {k['azimuth_deg']:.0f} el {k['elevation_deg']:.0f} cf {k.get('confidence', 0):.2f}")
    for lay in layers:
        if lay.bbox is None:
            lines.append(f"{_short[lay.name]}: absent")
            continue
        m = lay.mean_lab or (0.0, 0.0, 0.0)
        d = f"{lay.depth_rank:.2f}" if lay.depth_rank is not None else "-"
        x0, y0, x1, y1 = lay.bbox
        gx0, gy0 = round(x0 * 12 / ir_w), round(y0 * 12 / ir_h)
        gx1, gy1 = round(x1 * 12 / ir_w), round(y1 * 12 / ir_h)
        lines.append(f"{_short[lay.name]} cov {lay.coverage_pct:.1f}% bb ({gx0},{gy0})-({gx1},{gy1}) "
                     f"Lab {m[0]:.2f},{m[1]:+.2f},{m[2]:+.2f} n {round(lay.noise_sigma * 1000)} d {d}")
    return "\n".join(lines)


def compact_photo_ir_text(text: str) -> str:
    """Apply the run_05c V7 compaction to a LEGACY (pre-V7) Photo-IR v2 text
    (header label trims, extremes/legend lines dropped, layer labels
    shortened, grid rows unprefixed+unspaced). Idempotent on V7 text.
    Used at SFT export so pre-V7 shard records regenerate identically."""
    import re as _re
    out = []
    for line in str(text or "").splitlines():
        if "cell LLABF: LL 00-99 lightness" in line or line.startswith(("Brightest ", "Bright ")):
            # drop legend line; drop extremes line (old "Brightest ..." only —
            # V7 text has no extremes line, so this is a no-op there)
            if "cell LLABF" in line or line.startswith("Brightest "):
                continue
        line = line.replace("Zones % (rounded) ", "Zones ")
        line = line.replace("Clip shadow ", "Clip sh ").replace("% highlight ", "% hi ")
        line = line.replace(" (Zone X band starts L=0.91, not clipped)", "")
        line = line.replace("Oklab mean L", "Mean L").replace(" (a=tint, b=warmth)", "")
        line = line.replace(" (Lab on skin layer line)", "")
        line = line.replace("Key directional azimuth ", "Key az ").replace(" elevation ", " el ").replace(" confidence ", " cf ")
        line = line.replace("Key diffuse/ambiguous confidence ", "Key diffuse cf ")
        line = line.replace(" cover ", " cov ").replace(" bbox12 ", " bb ").replace(" noise_x1000 ", " n ").replace(" depth ", " d ")
        m = _re.match(r"r\d+\s+(.*)", line)
        if m:
            line = m.group(1).replace(" ", "")
        out.append(line)
    return "\n".join(out)


def downsample_photo_ir_grid(text: str, out_rows: int = 4, out_cols: int = 4) -> str:
    """Aggregate a 12x12 LLABF grid block (60-char rows) to out_rows x out_cols
    by block-mean (LL/A/B/F per token, rounded). Non-grid lines unchanged;
    already-small grids returned as-is. Used by v8 export and inference so
    both see byte-identical Photo-IR."""
    lines = str(text or "").splitlines()
    grid_idx = [i for i, l in enumerate(lines) if len(l.strip()) == 60 and l.strip().isalnum()]
    if len(grid_idx) != 12:
        return text
    toks = [[lines[i].strip()[c * 5:(c + 1) * 5] for c in range(12)] for i in grid_idx]
    if 12 % out_rows or 12 % out_cols:
        raise ValueError(f"grid {out_rows}x{out_cols} must divide 12x12")
    br, bc = 12 // out_rows, 12 // out_cols
    new_rows = []
    for r in range(out_rows):
        row = ""
        for c in range(out_cols):
            cell = [toks[r * br + dr][c * bc + dc] for dr in range(br) for dc in range(bc)]
            ll = round(sum(int(t[:2]) for t in cell) / len(cell))
            a = round(sum(int(t[2]) for t in cell) / len(cell))
            b = round(sum(int(t[3]) for t in cell) / len(cell))
            f = round(sum(int(t[4]) for t in cell) / len(cell))
            row += f"{max(0, min(99, ll)):02d}{max(0, min(9, a))}{max(0, min(9, b))}{max(0, min(9, f))}"
        new_rows.append(row)
    first = grid_idx[0]
    kept = [l for j, l in enumerate(lines) if j not in set(grid_idx)]
    return "\n".join(kept[:first] + new_rows + kept[first:])


def compile_photo_ir(srgb: np.ndarray, analysis_max_dim: int = ANALYSIS_MAX_DIM, format: str = "v2",
                     _analysis=None) -> PhotoIR:
    h0, w0 = srgb.shape[:2]
    work = _downscale_for_analysis(srgb, analysis_max_dim)
    oklab = linear_srgb_to_oklab(srgb_to_linear(work))
    telemetry = compute_telemetry(oklab)
    grid = encode_from_oklab(oklab)
    analysis = _analysis if _analysis is not None else analyze_layers(work, oklab)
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
        "PHOTO-IR v1 (Oklab perceptual telemetry; grid cols A-L rows 1-12; "
        "cell=LLABF: LL 00-99 lightness, A/B 0-9 (5 neutral), F texture 0-9)",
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
        "== 12x12 grid (rows 1-12 top-bottom, cols A-L left-right) ==",
        "     " + " ".join(f"{chr(ord('A')+c):>5}" for c in range(grid.cols)),
    ]
    for r in range(grid.rows):
        lines.append(f"r{r+1:<2} " + " ".join(grid.token(r, c) for c in range(grid.cols)))
    if format == "v2":
        # V7 compact rows: no r-prefix, no spaces (60 chars/row; row order
        # top-to-bottom and cols A-L are defined in the read guide).
        grid_lines = ["".join(grid.token(r, c) for c in range(grid.cols))
                      for r in range(grid.rows)]
        text = _v2_header(w0, h0, telemetry, layers, grid, analysis.depth_separation, analysis.method) \
            + "\n" + "\n".join(grid_lines)
    elif format == "v1":
        text = "\n".join(lines)
    else:
        raise ValueError(f"unknown Photo-IR format {format!r} (expected 'v2' or 'v1')")
    return PhotoIR(w0, h0, telemetry, grid, layers, text,
                   depth_separation=analysis.depth_separation, layer_method=analysis.method)


def compile_photo_ir_batch(srgb_list, analysis_max_dim: int = ANALYSIS_MAX_DIM,
                           format: str = "v2", batch_size: int = 16) -> list:
    """Batched Photo-IR: SegFormer+Depth run in fp16 sub-batches on CUDA
    (layers.analyze_layers_batch); telemetry/grid/text identical to calling
    compile_photo_ir per image. This is the fitter's hot path at B=64."""
    srgb_list = list(srgb_list)
    works = [_downscale_for_analysis(s, analysis_max_dim) for s in srgb_list]
    oklabs = [linear_srgb_to_oklab(srgb_to_linear(w)) for w in works]
    analyses = analyze_layers_batch(works, oklabs, batch_size=batch_size)
    return [compile_photo_ir(s, analysis_max_dim=analysis_max_dim, format=format, _analysis=a)
            for s, a in zip(srgb_list, analyses)]


def encode_images_batch(srgb_list, batch_size: int = 16, format: str = "v2") -> list:
    """images_640 batch -> [PhotoIR] (batched neural Eye, see compile_photo_ir_batch)."""
    return compile_photo_ir_batch(srgb_list, batch_size=batch_size, format=format)


def encode_image(path_or_array, format: str = "v2") -> str:
    """Encode an image path or gamma-sRGB array -> Photo-IR string (v2 default)."""
    return compile_photo_ir(load_srgb_float32(path_or_array), format=format).text


def encode_image_ir(path_or_array, format: str = "v2") -> PhotoIR:
    return compile_photo_ir(load_srgb_float32(path_or_array), format=format)


__all__ = ["PhotoIR", "compile_photo_ir", "compile_photo_ir_batch", "encode_images_batch",
           "encode_image", "encode_image_ir", "compact_photo_ir_text"]
