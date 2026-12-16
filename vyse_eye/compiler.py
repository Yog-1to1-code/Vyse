"""Main entry: image -> Photo-IR text block (<650 tokens, pure text+numbers).

Layout: size line, telemetry, semantic layers, brightest/darkest cells,
then the 16x16 LL-AA-BB-FF grid (columns A-P, rows 1-16).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vyse_eye.grid_encoder import GridEncoding, cell_ref, encode_from_oklab
from vyse_eye.image_io import load_srgb_float32
from vyse_eye.layers import LayerSummary, semantic_layers
from vyse_eye.oklab import linear_srgb_to_oklab, srgb_to_linear
from vyse_eye.telemetry import Telemetry, compute_telemetry


@dataclass
class PhotoIR:
    width: int
    height: int
    telemetry: Telemetry
    grid: GridEncoding
    layers: list[LayerSummary]
    text: str

    def __str__(self) -> str:
        return self.text

    def approx_tokens(self) -> int:
        return max(1, len(self.text) // 4)


def compile_photo_ir(srgb: np.ndarray) -> PhotoIR:
    oklab = linear_srgb_to_oklab(srgb_to_linear(srgb))
    telemetry = compute_telemetry(oklab)
    grid = encode_from_oklab(oklab)
    # semantic_layers reloads from array (cheap, deterministic)
    layers = semantic_layers(srgb)
    h, w = srgb.shape[:2]
    br, bc = grid.find_brightest_cell()
    dark_idx = int(np.argmin(grid.cells[..., 0]))
    dr, dc = divmod(dark_idx, grid.cols)
    header = "\n".join(layers_text(layers)) if False else ""
    lines = [
        "PHOTO-IR v1 (Oklab perceptual telemetry; grid cols A-P rows 1-16; "
        "cell=LLAABBFF: LL 00-99 lightness, AA 50=neutral red-green, "
        "BB 50=neutral yellow-blue, FF texture energy)",
        f"Image: {w}x{h}",
        "== Global telemetry ==",
        telemetry.to_text(),
        "== Semantic layers ==",
        *[l.to_text() for l in layers],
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
    return PhotoIR(w, h, telemetry, grid, layers, text)


def layers_text(layers):  # pragma: no cover - retained helper
    return [l.to_text() for l in layers]


def encode_image(path_or_array) -> str:
    """Encode an image path or gamma-sRGB array -> Photo-IR string."""
    return compile_photo_ir(load_srgb_float32(path_or_array)).text


def encode_image_ir(path_or_array) -> PhotoIR:
    return compile_photo_ir(load_srgb_float32(path_or_array))


__all__ = ["PhotoIR", "compile_photo_ir", "encode_image", "encode_image_ir"]
