"""Renderer: load -> sequential float32 ops -> quantise only on export."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Union

import numpy as np

from vyse_engine.ops import CANONICAL_ORDER, apply_op
from vyse_eye.image_io import load_linear_float32, save_srgb_float32
from vyse_eye.oklab import linear_to_srgb
from vyse_mind.schema import EditOp

_ORDER_INDEX = {name: i for i, name in enumerate(CANONICAL_ORDER)}


def canonical_sort(ops) -> list:
    """Stable sort into canonical photographic order (Schema v2):
    exposure -> oklab_wb -> tone_curve -> hsl_shift -> grade -> local ->
    clarity_grain -> vignette. Unknown ops sort last (apply_op rejects them)."""
    return sorted(ops, key=lambda o: _ORDER_INDEX.get(o.op, len(_ORDER_INDEX)))


def apply_ops(linear_rgb: np.ndarray, ops: Iterable[Union[EditOp, dict]], inplace: bool = False) -> np.ndarray:
    """Apply ops in canonical order. inplace=True lets exposure/vignette
    reuse the buffer (cuts peak RSS on native-res winner renders)."""
    img = np.asarray(linear_rgb, dtype=np.float32)
    parsed = [(raw if isinstance(raw, EditOp) else EditOp(**dict(raw))) for raw in ops]
    for op in canonical_sort(parsed):
        img = apply_op(img, op, inplace=inplace)
    return img.astype(np.float32, copy=False)


def render_plan(linear_rgb: np.ndarray, plan) -> np.ndarray:
    """Render an EditPlan (or op list) in canonical order -> linear float32.

    Pre-quantization: no gamut shoulder/clip applied (mirrors
    fit_fivek_v2.render() before its final soft_clip; parity harness
    applies vyse_eye.oklab.soft_shoulder_high(knee=0.15) to both)."""
    ops = plan.edit_ops if hasattr(plan, "edit_ops") else plan
    return apply_ops(linear_rgb, ops)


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


__all__ = ["apply_ops", "canonical_sort", "render_plan", "render_image", "load_ops_json"]
