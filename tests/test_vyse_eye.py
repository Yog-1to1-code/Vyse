import numpy as np

from vyse_eye.compiler import encode_image_ir
from vyse_eye.grid_encoder import encode_grid, zoom_cell


def synthetic():
    img = np.zeros((256, 256, 3), np.float32)
    img[:, :] = [0.25, 0.35, 0.6]          # cool background
    img[90:166, 90:166] = [0.85, 0.55, 0.35]  # warm subject block centre
    img[20:44, 20:44] = [1.0, 1.0, 1.0]    # bright distraction top-left
    return img


def test_grid_encoding():
    g = encode_grid(synthetic())
    assert g.cells.shape == (16, 16, 4)
    assert g.cells.min() >= 0 and g.cells.max() <= 99
    # centre cell brighter than corner cell
    assert g.value(8, 8)[0] > g.value(0, 15)[0]
    assert len(g.token(0, 0)) == 8


def test_zoom_cell():
    z = zoom_cell(synthetic(), 8, 8, subgrid=8)
    assert z.cells.shape == (8, 8, 4)


def test_photo_ir_text_and_telemetry():
    ir = encode_image_ir(synthetic())
    assert ir.text.startswith("IR2 ")  # v2 packed format (real Qwen tokens <650)
    from vyse_eye.grid_encoder import unpack_grid_cells
    packed = "\n".join(ir.text.splitlines()[-16:])
    assert (unpack_grid_cells(packed) == ir.grid.cells).all()  # lossless grid round-trip
    assert ir.approx_tokens() < 1500  # generous bound; grid dominates
    assert float(ir.telemetry.zone_pct.sum()) == np.float32(100.0) or abs(float(ir.telemetry.zone_pct.sum()) - 100.0) < 0.01
    assert ir.telemetry.highlight_clip_pct > 0  # white block clips
