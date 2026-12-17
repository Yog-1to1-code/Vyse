"""Parse Lightroom / Darktable .xmp sidecars -> Vyse edit ops.

Lightroom slider keys (crs: namespace, values are strings in XML):
  Exposure2012 (EV), Highlights2012/Shadows2012/Whites2012/Blacks2012 (-100..100),
  Temperature/Tint (Kelvin/tint -> approximated into oklab_wb deltas),
  HueAdjustment*/SaturationAdjustment*/LightnessAdjustment* per colour family,
  VignetteAmount/PostCropVignetteAmount,
  SplitToningShadowHue/Saturation, SplitToningHighlightHue/Saturation,
  SplitToningBalance -> Schema-v2 `grade` op.
Darktable `darktable:iop` exif blobs are ignored in Phase 2 v1 (documented gap).
Schema v2: emitted ops are quantized (EV 0.1, hue 5deg, chroma 2dp) by the
consumer (build_dataset); standalone cell-spot locals are never emitted here
into FiveK SFT targets (cells are an ROI prior only — see vyse_mind/schema.py).
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

CRS = "{http://ns.adobe.com/camera-raw-settings/1.0/}"


def _f(el, name):
    v = el.get(CRS + name)
    return float(v) if v not in (None, "") else None


def parse_xmp_file(path) -> list[dict]:
    """Parse an XMP sidecar from a path, XML string, or binary file-like (streaming)."""
    if isinstance(path, bytes):
        tree = ET.fromstring(path.decode("utf-8", "replace"))
        root = tree
        return _ops_from_root(root)
    if isinstance(path, str) and path.lstrip().startswith("<"):
        return _ops_from_root(ET.fromstring(path))
    tree = ET.parse(path)
    return _ops_from_root(tree.getroot())


def _ops_from_root(root) -> list[dict]:
    # sliders may live on any rdf:Description element
    descs = [e for e in root.iter() if e.tag.endswith("Description")]
    slider_el = next((e for e in descs if _f(e, "Exposure2012") is not None or _f(e, "Shadows2012") is not None), descs[0] if descs else root)
    ops: list[dict] = []
    ev = _f(slider_el, "Exposure2012")
    if ev:
        ops.append({"op": "exposure", "scope": "global", "ev": max(-3.0, min(3.0, ev))})
    # Schema-v2 tone parametrization (contrast/shadows/highlights/matte):
    # LR Shadows/Highlights sliders map x0.3 onto the bump multipliers;
    # Whites/Blacks fold at half weight into highlights/shadows (no direct
    # equivalent in the identifiable parametrization).
    def _slider(k):
        return (_f(slider_el, f"{k}2012") or 0.0) / 100.0
    shadows = max(-0.3, min(0.3, _slider("Shadows") * 0.3 + _slider("Blacks") * 0.15))
    highlights = max(-0.3, min(0.3, _slider("Highlights") * 0.3 + _slider("Whites") * 0.15))
    if abs(shadows) > 0.003 or abs(highlights) > 0.003:
        ops.append({"op": "tone_curve", "scope": "global",
                    "shadows": shadows, "highlights": highlights})
    temp, tint = _f(slider_el, "Temperature"), _f(slider_el, "Tint")
    if temp is not None or tint is not None:
        # Kelvin 6500 neutral; ~30000K per Oklab-b unit (matches telemetry heuristic)
        db = -(6500.0 - (temp or 6500.0)) / 30000.0
        da = (tint or 0.0) / 5000.0
        if abs(db) > 0.005 or abs(da) > 0.005:
            ops.append({"op": "oklab_wb", "scope": "global",
                        "delta_a": max(-0.3, min(0.3, da)), "delta_b": max(-0.3, min(0.3, db))})
    vig = _f(slider_el, "VignetteAmount") or _f(slider_el, "PostCropVignetteAmount")
    if vig:
        # LR vignette amount is a linear multiplier (1 + vig/100 at corners);
        # Schema-v2 vignette is EV: ev = log2(multiplier), clamped to [-3, 1].
        mult = max(0.05, 1.0 + vig / 100.0)
        import math
        ops.append({"op": "vignette", "scope": "global",
                    "ev": max(-3.0, min(1.0, math.log2(mult)))})
    # split-toning/color grading -> grade (Schema v2). LR saturation is
    # 0..100; Vyse grade chroma is Oklab units 0..0.08 (~x0.0008 scale).
    st_sh_h, st_sh_s = _f(slider_el, "SplitToningShadowHue"), _f(slider_el, "SplitToningShadowSaturation")
    st_hi_h, st_hi_s = _f(slider_el, "SplitToningHighlightHue"), _f(slider_el, "SplitToningHighlightSaturation")
    st_bal = _f(slider_el, "SplitToningBalance")
    if (st_sh_s or 0) > 0.5 or (st_hi_s or 0) > 0.5:
        def _pt(h, s):
            return {"h": float(h or 0.0) % 360.0, "c": max(0.0, min(0.08, (s or 0.0) * 0.0008))}
        ops.append({"op": "grade", "scope": "global",
                    "sh": _pt(st_sh_h, st_sh_s), "hi": _pt(st_hi_h, st_hi_s),
                    "bal": max(-1.0, min(1.0, (st_bal or 0.0) / 100.0))})
    return ops


def find_sidecars(root_dir) -> list[Path]:
    return sorted(Path(root_dir).rglob("*.xmp"))


if __name__ == "__main__":
    import json, sys
    for p in sys.argv[1:]:
        print(p, json.dumps(parse_xmp_file(p)))
