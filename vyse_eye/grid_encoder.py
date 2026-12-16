"""16x16 (and foveal 8x8) LL-AA-BB-FF perceptual grid encoder.

Each cell -> 8-digit token ``LLAABBFF``:
  LL  Oklab lightness  L  [0,1]        -> 00..99   (round(L*99))
  AA  red-green axis    a in [-.4,.4]  -> 50 + round(a*125), clipped 00..99 (50=neutral)
  BB  yellow-blue axis  b in [-.4,.4]  -> 50 + round(b*125), clipped 00..99 (50=neutral)
  FF  spatial-frequency energy         -> 00..99 from mean |Laplacian(L)| per cell,
      FF = round(99 * (1 - exp(-8 * energy)))  -- smooth sky ~00, hard edge ~99.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vyse_eye.oklab import linear_srgb_to_oklab, srgb_to_linear

GRID = 16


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
    """Mean Oklab cells + FF cells -> int array rows x cols x 4 in 00..99."""
    ll = np.clip(np.rint(lab_cells[..., 0] * 99.0), 0, 99)
    aa = np.clip(np.rint(50.0 + lab_cells[..., 1] * 125.0), 0, 99)
    bb = np.clip(np.rint(50.0 + lab_cells[..., 2] * 125.0), 0, 99)
    ff = np.clip(np.rint(99.0 * (1.0 - np.exp(-8.0 * np.maximum(ff_cells, 0.0)))), 0, 99)
    return np.stack([ll, aa, bb, ff], axis=-1).astype(np.int32)


def _format_rows(cells: np.ndarray) -> str:
    lines = []
    for r in range(cells.shape[0]):
        toks = [
            f"{int(v[0]):02d}{int(v[1]):02d}{int(v[2]):02d}{int(v[3]):02d}"
            for v in cells[r]
        ]
        lines.append(" ".join(toks))
    return "\n".join(lines)


@dataclass
class GridEncoding:
    cells: np.ndarray  # rows x cols x 4 int (LL,AA,BB,FF each 00..99)
    rows: int
    cols: int

    def token(self, row: int, col: int) -> str:
        v = self.cells[row, col]
        return f"{int(v[0]):02d}{int(v[1]):02d}{int(v[2]):02d}{int(v[3]):02d}"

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
    """Encode a path / gamma-sRGB float array / uint8 array into a 16x16 grid."""
    from vyse_eye.image_io import load_srgb_float32

    srgb = load_srgb_float32(image)
    oklab = linear_srgb_to_oklab(srgb_to_linear(srgb))
    return encode_from_oklab(oklab, GRID, GRID)


def parse_cell_ref(ref: str) -> tuple[int, int]:
    """'B2' -> (row=1, col=1); 'D4' -> (3,3). Columns A..P, rows 1..16."""
    ref = ref.strip().upper().lstrip("CELL_").strip()
    letter, digits = ref[0], ref[1:]
    col = ord(letter) - ord("A")
    row = int(digits) - 1
    if not (0 <= col < GRID and 0 <= row < GRID):
        raise ValueError(f"cell ref {ref!r} outside 16x16 grid (cols A-P, rows 1-16)")
    return row, col


def cell_ref(row: int, col: int) -> str:
    return f"{chr(ord('A') + col)}{row + 1}"


def zoom_cell(image, row: int, col: int, subgrid: int = 8) -> GridEncoding:
    """Native-resolution subgrid x subgrid LL-AA-BB-FF for one 16x16 cell."""
    from vyse_eye.image_io import load_srgb_float32

    srgb = load_srgb_float32(image)
    h, w = srgb.shape[:2]
    y0, y1 = int(row * h / GRID), max(int((row + 1) * h / GRID), int(row * h / GRID) + 1)
    x0, x1 = int(col * w / GRID), max(int((col + 1) * w / GRID), int(col * w / GRID) + 1)
    crop = srgb[y0:y1, x0:x1]
    oklab = linear_srgb_to_oklab(srgb_to_linear(crop))
    return encode_from_oklab(oklab, subgrid, subgrid)


# --- Packed encoding (Photo-IR v2): 2 codebook chars per cell ----------------
# Each cell (LL,AA,BB,FF each 00-99) packs to x = ((LL*100+AA)*100+BB)*100+FF
# (<100^4 < 2^28), emitted as two chars: codebook[x>>14], codebook[x&0x3FFF].
# The codebook (vyse_eye/codebook.json) holds 16384 distinct single-Qwen-token
# characters, so a 16x16 grid costs exactly 512 tokens + 15 newlines.
# Decode is exact (see unpack_grid_cells / tests).
_CODEBOOK = None
_CODEBOOK_INDEX = None


def load_codebook() -> list:
    global _CODEBOOK, _CODEBOOK_INDEX
    if _CODEBOOK is None:
        import json
        from pathlib import Path
        _CODEBOOK = json.loads((Path(__file__).with_name("codebook.json")).read_text(encoding="utf-8"))
        _CODEBOOK_INDEX = {c: i for i, c in enumerate(_CODEBOOK)}
    return _CODEBOOK


def pack_values(*values: int) -> str:
    """Pack integers (clamped 0..16383) as codebook chars: 1 Qwen token each."""
    cb = load_codebook()
    return "".join(cb[max(0, min(16383, int(v)))] for v in values)


def unpack_values(text: str) -> list:
    load_codebook()
    return [_CODEBOOK_INDEX[c] for c in text]


def pack_grid_cells(cells: np.ndarray) -> str:
    """16x16x4 int cells -> 16 packed lines of 32 chars."""
    cb = load_codebook()
    rows = []
    for r in range(cells.shape[0]):
        row = ""
        for c in range(cells.shape[1]):
            LL, AA, BB, FF = (int(x) for x in cells[r, c])
            x = ((LL * 100 + AA) * 100 + BB) * 100 + FF
            row += cb[x >> 14] + cb[x & 0x3FFF]
        rows.append(row)
    return "\n".join(rows)


def unpack_grid_cells(text: str) -> np.ndarray:
    """Inverse of pack_grid_cells: packed text -> (16,16,4) int array. Lossless."""
    load_codebook()
    lines = [ln for ln in text.splitlines() if ln.strip()]
    cells = np.zeros((len(lines), len(lines[0]) // 2, 4), dtype=np.int32)
    for r, ln in enumerate(lines):
        for c in range(cells.shape[1]):
            x = (_CODEBOOK_INDEX[ln[2 * c]] << 14) | _CODEBOOK_INDEX[ln[2 * c + 1]]
            FF = x % 100; x //= 100; BB = x % 100; x //= 100; AA = x % 100; LL = x // 100
            cells[r, c] = (LL, AA, BB, FF)
    return cells


__all__ = [
    "GRID",
    "GridEncoding",
    "encode_grid",
    "encode_from_oklab",
    "zoom_cell",
    "parse_cell_ref",
    "cell_ref",
    "load_codebook",
    "pack_values",
    "unpack_values",
    "pack_grid_cells",
    "unpack_grid_cells",
]
