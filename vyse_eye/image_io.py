"""Image loading into float32 sRGB. Shared by Eye (analysis) and Engine (render).

Convention everywhere in Vyse:
  * gamma-encoded sRGB float32 in [0,1]  -- on disk / display
  * linear sRGB float32                  -- inside the engine's math
RAW files (.dng/.arw/.cr2/.nef/.rw2/.orf) go through rawpy when installed;
without it a clear ImportError is raised (never a silent fake decode).
"""
from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np

RAW_EXTENSIONS = {".dng", ".arw", ".cr2", ".cr3", ".nef", ".rw2", ".orf", ".pef", ".srw"}


def load_srgb_float32(source) -> np.ndarray:
    """Load an image path/bytes/PIL image/ndarray -> gamma sRGB float32 HxWx3 in [0,1].

    ndarray input: uint8 assumed sRGB-encoded; float assumed gamma sRGB in [0,1]
    (pass ``assume_linear=True`` via load_linear_float32 instead for linear data).
    Grayscale/RGBA inputs are normalised to RGB (alpha dropped, gray replicated).
    """
    if isinstance(source, np.ndarray):
        arr = source
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        if arr.dtype == np.uint8:
            return (arr.astype(np.float32) / 255.0).astype(np.float32)
        if arr.dtype == np.uint16:
            return (arr.astype(np.float32) / 65535.0).astype(np.float32)
        return np.clip(arr.astype(np.float32), 0.0, 1.0)
    # PIL images and paths
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Pillow required to load images") from exc
    if hasattr(source, "convert"):  # PIL Image
        img = ImageOps.exif_transpose(source).convert("RGB")
        return (np.asarray(img).astype(np.float32) / 255.0).astype(np.float32)
    path = Path(source)
    if path.suffix.lower() in RAW_EXTENSIONS:
        return load_raw_srgb_float32(path)
    with Image.open(path) as img:
        # exif_transpose honours EXIF orientation (phone photos are commonly
        # stored sideways with orientation 6/8; ignoring it fed sideways
        # frames into Eye/Engine in the Phase-1 real-photo audit).
        img = ImageOps.exif_transpose(img).convert("RGB")
        return (np.asarray(img).astype(np.float32) / 255.0).astype(np.float32)


def load_raw_srgb_float32(path) -> np.ndarray:
    """Decode RAW via rawpy -> linear float, tone-mapped to sRGB gamma float32."""
    try:
        import rawpy
    except ImportError as exc:
        raise ImportError(
            "rawpy is required for RAW files: pip install 'vyse[raw]' (needs libraw)"
        ) from exc
    with rawpy.imread(str(path)) as raw:
        # postprocess gives 8/16-bit sRGB; for Phase 1 we normalise to float32 gamma.
        rgb = raw.postprocess(
            output_bps=16, no_auto_bright=True, use_camera_wb=True, gamma=(2.222, 4.5)
        )
    return (rgb.astype(np.float32) / 65535.0).astype(np.float32)


def load_linear_float32(source) -> np.ndarray:
    """Gamma -> linear float32 [0,1] (values may exceed 1 later during edits)."""
    from vyse_eye.oklab import srgb_to_linear

    return srgb_to_linear(load_srgb_float32(source))


def save_srgb_float32(img_srgb: np.ndarray, path) -> str:
    """Gamma sRGB float32 -> 8-bit PNG/JPEG on disk (only quantisation point)."""
    from PIL import Image

    arr = np.clip(np.asarray(img_srgb, dtype=np.float32), 0.0, 1.0)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8)).save(out)
    return str(out)


__all__ = [
    "RAW_EXTENSIONS",
    "load_srgb_float32",
    "load_raw_srgb_float32",
    "load_linear_float32",
    "save_srgb_float32",
]
