import numpy as np

from vyse_eye.compiler import encode_image_ir
from vyse_eye.grid_encoder import encode_grid, parse_token, parse_token_grid, zoom_cell


def synthetic():
    img = np.zeros((256, 256, 3), np.float32)
    img[:, :] = [0.25, 0.35, 0.6]          # cool background
    img[90:166, 90:166] = [0.85, 0.55, 0.35]  # warm subject block centre
    img[20:44, 20:44] = [1.0, 1.0, 1.0]    # bright distraction top-left
    return img


def test_grid_encoding():
    g = encode_grid(synthetic())
    assert g.cells.shape == (12, 12, 4)
    assert g.cells.min() >= 0 and g.cells.max() <= 99
    # centre cell brighter than corner cell
    assert g.value(6, 6)[0] > g.value(0, 11)[0]
    assert len(g.token(0, 0)) == 5  # LLABF


def test_zoom_cell():
    z = zoom_cell(synthetic(), 6, 6, subgrid=8)
    assert z.cells.shape == (8, 8, 4)


def test_llabf_token_semantics():
    # neutral grey: LL~55 (sRGB 0.35), A=B=5 neutral, F=0 smooth
    g = encode_grid(np.full((48, 48, 3), 0.35, np.float32))
    ll, a, b, f = parse_token(g.token(0, 0))
    assert 45 <= ll <= 65 and a == 5 and b == 5 and f == 0


def test_photo_ir_text_and_telemetry():
    ir = encode_image_ir(synthetic())
    assert ir.text.startswith("Photo-IR v2 ")
    grid_lines = "\n".join(ir.text.splitlines()[-12:])
    parsed = parse_token_grid(grid_lines)
    assert parsed.shape == (12, 12, 4)
    # LL preserved exactly; A/B/F are the 00..99 values quantised to digits
    assert (parsed[..., 0] == ir.grid.cells[..., 0]).all()
    assert (parsed[..., 1] == np.clip(np.rint(ir.grid.cells[..., 1] / 10.0), 0, 9)).all()
    assert float(ir.telemetry.zone_pct.sum()) == np.float32(100.0) or abs(float(ir.telemetry.zone_pct.sum()) - 100.0) < 0.01
    assert ir.telemetry.highlight_clip_pct > 0  # white block clips
