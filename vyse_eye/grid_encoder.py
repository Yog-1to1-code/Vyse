"""12x12 (and foveal 8x8 zoom) LLABF perceptual grid encoder.

Each cell -> natural ASCII 5-digit token ``LLABF``:
  LL  Oklab lightness  L  [0,1]        -> 00..99   (round(L*99))
  A   red-green axis    a in [-.4,.4]  -> 0..9, 5=neutral (round(5 + a*12.5) clipped)
  B   yellow-blue axis  b in [-.4,.4]  -> 0..9, 5=neutral (round(5 + b*12.5) clipped)
  F   spatial-frequency energy         -> 0..9 from mean |Laplacian(L)| per cell,
      F = round(9 * (1 - exp(-8 * energy)))  -- smooth sky ~0, hard edge ~9.

Internally cells are kept on the 00..99 scale (LL,AA,BB,FF) for the Critic's
FF thresholds; the *text* token quantises AA/BB/FF to single digits. Plain
digits preserve the base model's numeric priors (no codebook packing).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vyse_eye.oklab import linear_srgb_to_oklab, srgb_to_linear

GRID = 12


def _laplacian_energy(lightness: np.ndarray) -> np.ndarray:
    """Mean absolute Laplacian of L per pixel (3x3 kernel, reflect padding)."""
    L = lightness.astype(np.float32, copy=False)
    p = np.pad(L, 1, mode="reflect")
    lap = (
        4.0 * p[1:-1, 1:-1]
        - p[:-2, 1:-1]
        - p[2:, 1:-1]
        - p[1:-1, :-2]
        - p[1:-1, 2:]
    )
    return np.abs(lap).astype(np.float32, copy=False)


def _cell_reduce(arr: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Mean-reduce HxW (or HxWxC) array into rows x cols cells (edge cells smaller)."""
    h, w = arr.shape[:2]
    out_shape = (rows, cols) + arr.shape[2:]
    out = np.zeros(out_shape, dtype=np.float32)
    for r in range(rows):
        y0, y1 = int(r * h / rows), max(int((r + 1) * h / rows), int(r * h / rows) + 1)
        for c in range(cols):
            x0, x1 = int(c * w / cols), max(int((c + 1) * w / cols), int(c * w / cols) + 1)
            out[r, c] = arr[y0:y1, x0:x1].mean(axis=(0, 1))
    return out.astype(np.float32, copy=False)


def _quantize(lab_cells: np.ndarray, ff_cells: np.ndarray) -> np.ndarray:
    """Mean Oklab cells + FF cells -> int array rows x cols x 4 in 00..99 (internal scale)."""
    ll = np.clip(np.rint(lab_cells[..., 0] * 99.0), 0, 99)
    aa = np.clip(np.rint(50.0 + lab_cells[..., 1] * 125.0), 0, 99)
    bb = np.clip(np.rint(50.0 + lab_cells[..., 2] * 125.0), 0, 99)
    ff = np.clip(np.rint(99.0 * (1.0 - np.exp(-8.0 * np.maximum(ff_cells, 0.0)))), 0, 99)
    return np.stack([ll, aa, bb, ff], axis=-1).astype(np.int32)


def cell_token(v) -> str:
    """Internal (LL,AA,BB,FF) 00..99 -> text LLABF (digits, 5=neutral)."""
    ll, aa, bb, ff = (int(x) for x in v)
    a = int(np.clip(np.rint(aa / 10.0), 0, 9))
    b = int(np.clip(np.rint(bb / 10.0), 0, 9))
    f = int(np.clip(np.rint(ff / 10.0), 0, 9))
    return f"{ll:02d}{a}{b}{f}"


def parse_token(tok: str) -> tuple[int, int, int, int]:
    """Text LLABF -> (LL, A, B, F) with A/B/F single digits 0..9."""
    tok = tok.strip()
    if len(tok) != 5 or not tok.isdigit():
        raise ValueError(f"bad LLABF token {tok!r} (expected 5 digits)")
    return int(tok[0:2]), int(tok[2]), int(tok[3]), int(tok[4])


def parse_token_grid(text: str) -> np.ndarray:
    """Space-separated LLABF grid text -> (rows, cols, 4) int array of digits
    (LL on 00..99, A/B/F on 0..9)."""
    rows = []
    for line in text.splitlines():
        toks = line.split()
        if toks and toks[0][0] == "r" and toks[0][1:2].isdigit():  # optional rN row label
            toks = toks[1:]
        if len(toks) == 1 and len(toks[0]) % 5 == 0 and toks[0].isdigit():
            toks = [toks[0][i:i + 5] for i in range(0, len(toks[0]), 5)]  # compact V7 row
        if toks:
            rows.append([parse_token(t) for t in toks])
    return np.array(rows, dtype=np.int32)


def _format_rows(cells: np.ndarray) -> str:
    lines = []
    for r in range(cells.shape[0]):
        lines.append(" ".join(cell_token(v) for v in cells[r]))
    return "\n".join(lines)


@dataclass
class GridEncoding:
    cells: np.ndarray  # rows x cols x 4 int (LL,AA,BB,FF each 00..99 internal scale)
    rows: int
    cols: int

    def token(self, row: int, col: int) -> str:
        return cell_token(self.cells[row, col])

    def value(self, row: int, col: int) -> tuple[int, int, int, int]:
        v = self.cells[row, col]
        return int(v[0]), int(v[1]), int(v[2]), int(v[3])

    def find_brightest_cell(self) -> tuple[int, int]:
        idx = int(np.argmax(self.cells[..., 0]))
        return divmod(idx, self.cols)

    def to_text(self) -> str:
        return _format_rows(self.cells)


def encode_from_oklab(oklab: np.ndarray, rows: int = GRID, cols: int = GRID) -> GridEncoding:
    lab_cells = _cell_reduce(oklab, rows, cols)
    ff_cells = _cell_reduce(_laplacian_energy(oklab[..., 0]), rows, cols)
    return GridEncoding(cells=_quantize(lab_cells, ff_cells), rows=rows, cols=cols)


def encode_grid(image) -> GridEncoding:
    """Encode a path / gamma-sRGB float array / uint8 array into a 12x12 grid."""
    from vyse_eye.image_io import load_srgb_float32

    srgb = load_srgb_float32(image)
    oklab = linear_srgb_to_oklab(srgb_to_linear(srgb))
    return encode_from_oklab(oklab, GRID, GRID)


def parse_cell_ref(ref: str) -> tuple[int, int]:
    """'B2' -> (row=1, col=1); 'D4' -> (3,3). Columns A..L, rows 1..12."""
    ref = ref.strip().upper()
    if ref.startswith("CELL_"):
        ref = ref[5:]
    letter, digits = ref[0], ref[1:]
    col = ord(letter) - ord("A")
    row = int(digits) - 1
    if not (0 <= col < GRID and 0 <= row < GRID):
        raise ValueError(f"cell ref {ref!r} outside 12x12 grid (cols A-L, rows 1-12)")
    return row, col


def cell_ref(row: int, col: int) -> str:
    return f"{chr(ord('A') + col)}{row + 1}"


def zoom_cell(image, row: int, col: int, subgrid: int = 8) -> GridEncoding:
    """Native-resolution subgrid x subgrid LLABF for one 12x12 cell."""
    from vyse_eye.image_io import load_srgb_float32

    srgb = load_srgb_float32(image)
    h, w = srgb.shape[:2]
    y0, y1 = int(row * h / GRID), max(int((row + 1) * h / GRID), int(row * h / GRID) + 1)
    x0, x1 = int(col * w / GRID), max(int((col + 1) * w / GRID), int(col * w / GRID) + 1)
    crop = srgb[y0:y1, x0:x1]
    oklab = linear_srgb_to_oklab(srgb_to_linear(crop))
    return encode_from_oklab(oklab, subgrid, subgrid)


__all__ = [
    "GRID",
    "GridEncoding",
    "encode_grid",
    "encode_from_oklab",
    "zoom_cell",
    "parse_cell_ref",
    "cell_ref",
    "cell_token",
    "parse_token",
    "parse_token_grid",
]
