"""Renderer: load -> sequential float32 ops -> quantise only on export."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Union

import numpy as np

from vyse_engine.ops import apply_op
from vyse_eye.image_io import load_linear_float32, save_srgb_float32
from vyse_eye.oklab import linear_to_srgb
from vyse_mind.schema import EditOp


def apply_ops(linear_rgb: np.ndarray, ops: Iterable[Union[EditOp, dict]], inplace: bool = False) -> np.ndarray:
    """Apply ops sequentially. inplace=True lets exposure/vignette reuse the
    buffer (cuts peak RSS on native-res winner renders)."""
    img = np.asarray(linear_rgb, dtype=np.float32)
    for raw in ops:
        op = raw if isinstance(raw, EditOp) else EditOp(**dict(raw))
        img = apply_op(img, op, inplace=inplace)
    return img.astype(np.float32, copy=False)


def render_image(source, ops, output_path=None) -> np.ndarray:
    """Render path/array -> linear float32 result; save gamma-sRGB if output_path given.
    Returns the linear float32 render (clip/quantise only happens in the file)."""
    linear = load_linear_float32(source)
    rendered = apply_ops(linear, ops)
    if output_path is not None:
        # No hard clip here: linear_to_srgb extends linearly below 0, and
        # save_srgb_float32 applies the soft gamut shoulder at quantisation.
        save_srgb_float32(linear_to_srgb(rendered), output_path)
    return rendered


def load_ops_json(path) -> list[EditOp]:
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict) and "edit_ops" in data:
        data = data["edit_ops"]
    return [EditOp(**o) for o in data]


__all__ = ["apply_ops", "render_image", "load_ops_json"]
