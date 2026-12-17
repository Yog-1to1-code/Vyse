"""Image loading into float32 sRGB. Shared by Eye (analysis) and Engine (render).

Convention everywhere in Vyse:
  * gamma-encoded sRGB float32 in [0,1]  -- on disk / display
  * linear sRGB float32                  -- inside the engine's math
RAW files (.dng/.arw/.cr2/.nef/.rw2/.orf) go through rawpy when installed;
without it a clear ImportError is raised (never a silent fake decode).
EXIF orientation is honoured via PIL.ImageOps.exif_transpose (Phase-1 audit fix).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

RAW_EXTENSIONS = {".dng", ".arw", ".cr2", ".cr3", ".nef", ".rw2", ".orf", ".pef", ".srw"}


def load_srgb_float32(source) -> np.ndarray:
    """Load a path/PIL image/ndarray -> gamma sRGB float32 HxWx3 in [0,1]."""
    if isinstance(source, np.ndarray):
        arr = source
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        if arr.dtype == np.uint8:
            return (arr.astype(np.float32, copy=False) / 255.0).astype(np.float32, copy=False)
        if arr.dtype == np.uint16:
            return (arr.astype(np.float32, copy=False) / 65535.0).astype(np.float32, copy=False)
        return np.clip(arr.astype(np.float32, copy=False), 0.0, 1.0)
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Pillow required to load images") from exc
    if hasattr(source, "convert"):  # PIL Image
        img = ImageOps.exif_transpose(source).convert("RGB")
        return (np.asarray(img).astype(np.float32, copy=False) / 255.0).astype(np.float32, copy=False)
    path = Path(source)
    if path.suffix.lower() in RAW_EXTENSIONS:
        return load_raw_srgb_float32(path)
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        return (np.asarray(img).astype(np.float32, copy=False) / 255.0).astype(np.float32, copy=False)


def load_raw_srgb_float32(path) -> np.ndarray:
    """Decode RAW via rawpy -> gamma sRGB float32 (16-bit postprocess, normalised)."""
    try:
        import rawpy
    except ImportError as exc:
        raise ImportError(
            "rawpy is required for RAW files: pip install 'vyse[raw]' (needs libraw)"
        ) from exc
    with rawpy.imread(str(path)) as raw:
        rgb = raw.postprocess(
            output_bps=16, no_auto_bright=True, use_camera_wb=True, gamma=(2.222, 4.5)
        )
    return (rgb.astype(np.float32, copy=False) / 65535.0).astype(np.float32, copy=False)


def load_uint8_srgb(source) -> np.ndarray:
    """Decode any supported source -> uint8 HxWx3 gamma sRGB (lightweight handle)."""
    if isinstance(source, np.ndarray):
        arr = source
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        if arr.dtype == np.uint8:
            return arr
        if arr.dtype == np.uint16:
            return (arr / 257).astype(np.uint8)
        return (np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8)
    from PIL import Image, ImageOps
    if hasattr(source, "convert"):
        return np.asarray(ImageOps.exif_transpose(source).convert("RGB"))
    path = Path(source)
    if path.suffix.lower() in RAW_EXTENSIONS:
        return (load_raw_srgb_float32(path) * 255 + 0.5).astype(np.uint8)
    with Image.open(path) as img:
        return np.asarray(ImageOps.exif_transpose(img).convert("RGB"))


def load_linear_float32(source) -> np.ndarray:
    """Gamma -> linear float32 [0,1]. uint8-decodable sources use the exact LUT fast
    path (strict float32; avoids a pow() over the full 12MP frame)."""
    from vyse_eye.oklab import srgb_to_linear
    if isinstance(source, np.ndarray) and source.dtype == np.float32:
        return srgb_to_linear(source)
    lut = srgb_to_linear(np.arange(256, dtype=np.float32) / 255.0)
    return lut[load_uint8_srgb(source)].astype(np.float32, copy=False)


def downscale_area(arr: np.ndarray, max_dim: int) -> np.ndarray:
    """Area-average downscale of an HxWx3 float array to max_dim (no-op if smaller)."""
    h, w = arr.shape[:2]
    if max(h, w) <= max_dim:
        return arr
    nw = max(1, int(w * max_dim / max(h, w)))
    nh = max(1, int(h * max_dim / max(h, w)))
    try:
        import cv2
        out = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)
        return out if arr.dtype == np.uint8 else out.astype(np.float32, copy=False)
    except Exception:
        from PIL import Image
        im = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).resize((nw, nh), Image.BOX)
        return (np.asarray(im).astype(np.float32, copy=False) / 255.0)


def save_srgb_float32(img_srgb: np.ndarray, path) -> str:
    """Gamma sRGB float32 -> 8-bit PNG/JPEG on disk (only quantisation point).

    Phase-3: out-of-gamut values take a soft shoulder (soft_clip01) instead of
    a hard clip — hard clipping embossed a wavy plateau-boundary contour into
    smooth skies on run_01/run_02 stress renders."""
    from PIL import Image

    from vyse_eye.oklab import soft_shoulder_high

    # upper soft shoulder only (identity in shadows — see soft_shoulder_high);
    # knee=0.15 matches fit_fivek_v2's soft_clip(0.85) exactly (parity).
    # final clip bounds the <0 crushed-black excursions.
    arr = np.clip(soft_shoulder_high(np.asarray(img_srgb, dtype=np.float32), knee=0.15), 0.0, 1.0)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr *= np.float32(255.0); arr += np.float32(0.5)  # in-place scale (no extra full-frame temp)
    img = Image.fromarray(arr.astype(np.uint8))
    if out.suffix.lower() in (".jpg", ".jpeg"):
        # q92 4:4:4: PIL defaults (q75 4:2:0) band smooth skies badly enough
        # to trip the Critic smudge detector on legitimate renders (run_04).
        img.save(out, quality=92, subsampling=1)
    else:
        img.save(out)
    return str(out)


__all__ = [
    "RAW_EXTENSIONS",
    "load_srgb_float32",
    "load_raw_srgb_float32",
    "load_linear_float32",
    "load_uint8_srgb",
    "downscale_area",
    "save_srgb_float32",
]
