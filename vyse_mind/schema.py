"""Pydantic v2 schemas for Vyse-Mind output + XML-blocking parser.

Model output contract:
    <vision>...</vision> <critique>...</critique> <edit_ops>[...JSON...]</edit_ops>
Validation is strict: unknown ops / out-of-range parameters fail loudly so
invalid plans never reach the deterministic engine.

Schema v2.0 (architectural freeze, run_04) — locked for LoRA-1 (vyse-base)
and LoRA-2 (vyse-vision):
  * `local_dodge_burn` replaced by unified `local` (grad/sem/rad/cells shapes,
    optional Oklab-L `range` mask). Standalone `cells` (ROI prior with no
    range/sem intersection) is rejected — small-cell spots caused the
    run_01/run_02 floating-box smudges.
  * `grade` (3-way Oklab split-toning) added.
  * `tone_curve.matte` (black lift) added.
  * Parameter quantization for training/serialization: EV to 0.1, hue to
    5deg, chroma to 2 decimals (`quantize_ops`).
  * FiveK parity revision (run_05): `tone_curve` adopts the identifiable
    monotone parametrization (contrast/shadows/highlights/matte, pinned
    f(0.5)=0.5 via logit-gamma + smooth bumps — whites/blacks removed);
    `hsl_shift` adopts 8 Oklab hue bands + "all" global band
    (`bands: [{band, h, s, l}]`, chroma-gated polar rotation/scale);
    `vignette` is EV-based with the fixed mirror profile
    (soft landing at r=0.4, amount/midpoint/roundness removed).
    These match training/fit_fivek_v2.py's PyTorch mirror exactly.
"""
from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "2.0"

OpName = Literal[
    "exposure", "tone_curve", "oklab_wb", "hsl_shift",
    "grade", "local", "clarity_grain", "vignette",
]

_Cfg = ConfigDict(populate_by_name=True)


def _rng(field: str, lo: float, hi: float):
    return Field(default=0.0, ge=lo, le=hi, description=f"{field} in [{lo},{hi}]")


def _round_to(v: float, step: float) -> float:
    return float(round(round(float(v) / step) * step, 10))


def _check_xy(v, name: str):
    if v is None:
        raise ValueError(f"{name} required")
    v = [float(x) for x in v]
    if len(v) != 2 or not all(0.0 <= x <= 1.0 for x in v):
        raise ValueError(f"{name} must be [x, y] in [0, 1], got {v!r}")
    return v


HslBandName = Literal["all", "red", "orange", "yellow", "green", "cyan", "blue", "purple", "magenta"]

# Oklab hue centres (deg) for the 8 bands — must match fit_fivek_v2 CENTERS.
HSL_BAND_CENTERS = {"red": 30.0, "orange": 75.0, "yellow": 120.0, "green": 165.0,
                    "cyan": 210.0, "blue": 255.0, "purple": 300.0, "magenta": 345.0}


class HslBand(BaseModel):
    """One Oklab hue-band adjustment for hsl_shift (polar: rotate by h deg,
    scale chroma by exp(s), shift L by l; triangular hue weights with
    chroma gate C/(C+0.03) in the engine). The "all" band is the global
    saturation/rotation/lightness applied ungated."""
    model_config = _Cfg
    band: HslBandName
    h: float = _rng("h(deg)", -180.0, 180.0)
    s: float = _rng("s(log sat)", -1.0, 1.0)
    l: float = _rng("l", -0.3, 0.3)


class GradePoint(BaseModel):
    model_config = _Cfg
    h: float = Field(default=0.0, ge=0.0, le=360.0, description="Oklab hue angle (deg)")
    c: float = Field(default=0.0, ge=0.0, le=0.08, description="chroma shift 0..0.08")


class LocalRange(BaseModel):
    """Oklab lightness range mask bounds (C2 smootherstep edges in engine)."""
    model_config = _Cfg
    lo: float = Field(ge=0.0, le=1.0)
    hi: float = Field(ge=0.0, le=1.0)
    soft: float = Field(default=0.12, ge=0.01, le=0.5)

    @model_validator(mode="after")
    def _lo_lt_hi(self):
        if not self.lo < self.hi:
            raise ValueError(f"range.lo ({self.lo}) must be < range.hi ({self.hi})")
        return self


SemTarget = Literal["sky", "person", "skin", "bg"]


class LocalShape(BaseModel):
    """Spatial shape of a `local` op. Exactly the fields for `t` are used."""
    model_config = _Cfg
    t: Literal["grad", "sem", "rad", "cells"]
    # grad
    from_pt: list[float] | None = Field(default=None, alias="from")
    to_pt: list[float] | None = Field(default=None, alias="to")
    # sem
    target: SemTarget | None = None
    # rad
    c: list[float] | None = None
    r: float | None = Field(default=None, ge=0.12, le=1.5,
                            description="radial radius (normalized); >=0.12 floor — sensor-dust scales impossible")
    # cells (ROI prior only; needs range or intersect, enforced on EditOp)
    cells: str | None = None
    intersect: SemTarget | None = None

    @model_validator(mode="after")
    def _per_type(self):
        if self.t == "grad":
            self.from_pt = _check_xy(self.from_pt, "shape.from")
            self.to_pt = _check_xy(self.to_pt, "shape.to")
        elif self.t == "sem":
            if self.target is None:
                raise ValueError("shape.target (sky|person|skin|bg) required for t='sem'")
        elif self.t == "rad":
            self.c = _check_xy(self.c, "shape.c")
            if self.r is None:
                raise ValueError("shape.r required for t='rad'")
        elif self.t == "cells":
            if not self.cells:
                raise ValueError("shape.cells (e.g. 'D3' or 'D3-F6') required for t='cells'")
        return self


class EditOp(BaseModel):
    model_config = _Cfg
    op: OpName
    scope: str = Field(default="global", description="global | mask name | cell_XY | cell_XY-ZW (non-local ops)")

    # exposure / local
    ev: float = _rng("ev", -3.0, 3.0)
    # tone_curve: identifiable monotone parametrization (fit_fivek_v2 parity).
    # contrast: logit-gamma exponent offset, pinned f(0.5)=0.5.
    # shadows/highlights: exp-space bump multipliers. matte: black lift.
    contrast: float = _rng("contrast", -0.6, 0.6)
    highlights: float = _rng("highlights", -0.3, 0.3)
    shadows: float = _rng("shadows", -0.3, 0.3)
    matte: float = Field(default=0.0, ge=0.0, le=0.08, description="black lift 0..0.08 (faded-film)")
    # oklab_wb
    delta_a: float = _rng("delta_a", -0.3, 0.3)
    delta_b: float = _rng("delta_b", -0.3, 0.3)
    # hsl_shift (8 Oklab bands + optional all)
    bands: list[HslBand] | None = None
    # grade (3-way split-toning)
    sh: GradePoint | None = None
    mid: GradePoint | None = None
    hi: GradePoint | None = None
    bal: float = _rng("bal", -1.0, 1.0)
    # local
    shape: LocalShape | None = None
    range_: LocalRange | None = Field(default=None, alias="range")
    # clarity_grain / scoped legacy fields
    feather_px: float = Field(default=32.0, ge=0.0, le=512.0)
    micro_contrast: float = _rng("micro_contrast", -1.0, 1.0)
    grain_sigma: float = Field(default=0.0, ge=0.0, le=0.5)
    grain_seed: int = 0
    # vignette: EV-based (ev field above; fixed mirror profile ss(0.4, 1.0, r),
    # r corner-normalized). Negative ev darkens corners.

    @field_validator("scope")
    @classmethod
    def _scope_syntax(cls, s: str) -> str:
        s = str(s).strip()
        if s == "global" or not s.startswith("cell_"):
            return s
        ref = s[5:].upper()
        parts = ref.split("-", 1) if "-" in ref else [ref]
        for part in parts:
            if not (len(part) >= 2 and part[0].isalpha() and part[1:].isdigit()):
                raise ValueError(f"bad cell scope {s!r}, expected e.g. cell_B2 or cell_D4-E5")
        return s

    @model_validator(mode="after")
    def _v2_rules(self):
        if self.op == "local":
            if self.shape is None:
                raise ValueError("op 'local' requires shape {t: grad|sem|rad|cells, ...}")
            t = self.shape.t
            if t == "rad" and abs(self.ev) > 1.0:
                raise ValueError(f"|ev| <= 1.0 for rad local ops, got {self.ev}")
            if t != "sem" and abs(self.ev) > 1.5:
                raise ValueError(f"|ev| <= 1.5 for non-sem local ops, got {self.ev}")
            if t == "cells" and self.range_ is None and self.shape.intersect is None:
                raise ValueError(
                    "standalone 'cells' shape rejected: cells are an ROI prior only — "
                    "pair with a lightness 'range' or a sem 'intersect'")
        return self

    def quantized_dict(self) -> dict:
        """Canonical training/serialization form: EV->0.1, hue->5deg,
        chroma->2dp, everything else 3dp; aliases resolved (from/to/range)."""
        d = self.model_dump(by_alias=True, exclude_none=True)
        out = {}
        for k, v in d.items():
            if k in ("ev",):
                out[k] = _round_to(v, 0.1)
            elif k == "bands" and isinstance(v, list):
                out[k] = [{"band": b["band"],
                           "h": _round_to(b.get("h", 0.0), 5.0),
                           "s": round(float(b.get("s", 0.0)), 2),
                           "l": round(float(b.get("l", 0.0)), 2)} for b in v]
            elif k in ("sh", "mid", "hi") and isinstance(v, dict):
                out[k] = {"h": _round_to(v.get("h", 0.0), 5.0) % 360.0,
                          "c": round(float(v.get("c", 0.0)), 2)}
            elif k == "shape" and isinstance(v, dict):
                s = dict(v)
                if "r" in s:
                    s["r"] = round(float(s["r"]), 2)
                for kk in ("from", "to", "c"):
                    if kk in s and s[kk] is not None:
                        s[kk] = [round(float(x), 2) for x in s[kk]]
                out[k] = s
            elif k == "range" and isinstance(v, dict):
                out[k] = {kk: round(float(vv), 2) for kk, vv in v.items()}
            elif isinstance(v, float):
                out[k] = round(v, 3)
            else:
                out[k] = v
        return out


def quantize_ops(ops) -> list[dict]:
    """Training-data/serialization quantization for a list of ops (dicts or EditOp)."""
    return [(o if isinstance(o, EditOp) else EditOp(**dict(o))).quantized_dict() for o in ops]


class EditPlan(BaseModel):
    model_config = _Cfg
    schema_version: str = SCHEMA_VERSION
    vision: str = ""
    critique: str = ""
    edit_ops: list[EditOp] = Field(default_factory=list)

    @model_validator(mode="after")
    def _version(self):
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version {self.schema_version!r} (expected {SCHEMA_VERSION!r})")
        return self

    def to_xml(self) -> str:
        ops = json.dumps(quantize_ops(self.edit_ops), separators=(",", ":"))
        return f"<vision>\n{self.vision.strip()}\n</vision>\n<critique>\n{self.critique.strip()}\n</critique>\n<edit_ops>\n{ops}\n</edit_ops>"


_BLOCK = {name: re.compile(rf"<{name}>(.*?)</{name}>", re.DOTALL | re.IGNORECASE) for name in ("vision", "critique", "edit_ops")}


def parse_mind_response(text: str) -> EditPlan:
    """Parse the strict 3-block model output. Raises ValueError on any violation."""
    found = {}
    for name, rx in _BLOCK.items():
        m = rx.search(text)
        if not m:
            raise ValueError(f"missing <{name}> block in Vyse-Mind output")
        found[name] = m.group(1).strip()
    try:
        raw_ops = json.loads(found["edit_ops"])
    except json.JSONDecodeError as exc:
        raise ValueError(f"<edit_ops> is not valid JSON: {exc}") from exc
    if not isinstance(raw_ops, list):
        raise ValueError("<edit_ops> must be a JSON array")
    return EditPlan(vision=found["vision"], critique=found["critique"],
                    edit_ops=[EditOp(**o) for o in raw_ops])


# --------------------------------------------------------------------------- #
# v8 compact form (LoRA-1 token surgery): bare edit_ops JSON, canonical key
# order, identity/zero ops omitted, no <vision>/<critique> prose.
# Deterministic round-trip: ops_from_v8(ops_to_v8_text(ops)) == ops_to_v8(ops)
# (as EditOp list). V7 3-block format remains the default elsewhere.
# --------------------------------------------------------------------------- #
OP_ORDER = ["exposure", "oklab_wb", "tone_curve", "hsl_shift", "grade", "local",
            "clarity_grain", "vignette"]
_OP_KEYS = {
    "exposure": ["op", "scope", "ev"],
    "oklab_wb": ["op", "scope", "delta_a", "delta_b"],
    "tone_curve": ["op", "scope", "contrast", "shadows", "highlights", "matte"],
    "hsl_shift": ["op", "scope", "bands"],
    "grade": ["op", "scope", "sh", "mid", "hi", "bal"],
    "local": ["op", "scope", "ev", "shape", "range"],
    "clarity_grain": ["op", "scope", "micro_contrast", "grain_sigma", "grain_seed"],
    "vignette": ["op", "scope", "ev"],
}
_BAND_ORDER = ["all", "red", "orange", "yellow", "green", "cyan", "blue", "purple", "magenta"]


def _is_identity_op(d: dict) -> bool:
    op = d.get("op")
    if op == "exposure" or op == "vignette":
        return float(d.get("ev", 0.0)) == 0.0
    if op == "oklab_wb":
        return float(d.get("delta_a", 0.0)) == 0.0 and float(d.get("delta_b", 0.0)) == 0.0
    if op == "tone_curve":
        return all(float(d.get(k, 0.0)) == 0.0 for k in ("contrast", "shadows", "highlights", "matte"))
    if op == "clarity_grain":
        return float(d.get("micro_contrast", 0.0)) == 0.0 and float(d.get("grain_sigma", 0.0)) == 0.0
    if op == "hsl_shift":
        return not d.get("bands")
    if op == "grade":
        return float(d.get("bal", 0.0)) == 0.0 and not any(d.get(k) for k in ("sh", "mid", "hi"))
    return False  # local: shape carries meaning even at ev=0


def ops_to_v8(ops) -> list[dict]:
    """Quantized ops -> canonical v8 dicts (key order fixed, identity ops and
    zero hsl bands/grade points dropped, ops in canonical pipeline order)."""
    out = []
    for d in quantize_ops(ops):
        d = dict(d)
        if d.get("op") == "hsl_shift":
            bands = [b for b in (d.get("bands") or [])
                     if not (float(b.get("h", 0)) == 0.0 and float(b.get("s", 0)) == 0.0
                             and float(b.get("l", 0)) == 0.0)]
            bands.sort(key=lambda b: _BAND_ORDER.index(b["band"]) if b["band"] in _BAND_ORDER else 99)
            d["bands"] = bands
        if d.get("op") == "grade":
            for k in ("sh", "mid", "hi"):
                p = d.get(k)
                if p and float(p.get("c", 0.0)) == 0.0:
                    d.pop(k, None)
        if _is_identity_op(d):
            continue
        ordered = {k: d[k] for k in _OP_KEYS.get(d["op"], ["op"]) if k in d and d[k] not in (None, "global")}
        if d.get("scope", "global") != "global":
            ordered["scope"] = d["scope"]
            ordered = {k: ordered[k] for k in _OP_KEYS.get(d["op"], ["op"]) if k in ordered}
        out.append(ordered)
    out.sort(key=lambda d: OP_ORDER.index(d["op"]) if d["op"] in OP_ORDER else 99)
    return out


def ops_to_v8_text(ops) -> str:
    return json.dumps(ops_to_v8(ops), separators=(",", ":"))


def strip_think(text: str) -> str:
    """Remove <think>...</think> leakage (thinking-mode guard) so bare-JSON
    parsing sees only the final answer. No-op when no think tags present."""
    return re.sub(r"<think>.*?</think>", "", str(text or ""), flags=re.DOTALL | re.IGNORECASE).strip()


def ops_from_v8(text: str) -> list[EditOp]:
    """Parse v8 completion: bare JSON array, {'edit_ops': [...]}, or the
    legacy <edit_ops>...</edit_ops> wrapper. Schema-validated strictly."""
    t = strip_think(text)
    m = re.search(r"<edit_ops>(.*?)</edit_ops>", t, re.DOTALL | re.IGNORECASE)
    if m:
        t = m.group(1).strip()
    try:
        raw = json.loads(t)
    except json.JSONDecodeError:
        i, j = t.find("["), t.rfind("]")
        if i < 0 or j <= i:
            raise
        raw = json.loads(t[i:j + 1])
    if isinstance(raw, dict):
        raw = raw.get("edit_ops")
    if not isinstance(raw, list):
        raise ValueError("v8 completion must be a JSON array of ops")
    return [EditOp(**o) for o in raw]


def parse_v8_response(text: str) -> EditPlan:
    """v8 has no prose blocks; vision/critique are deterministic templates
    synthesized from the ops (served at inference, never trained)."""
    ops = ops_from_v8(text)
    kinds = ", ".join(o.op for o in ops) or "no-op"
    return EditPlan(vision=f"Apply {kinds}.", critique="", edit_ops=ops)


__all__ = ["SCHEMA_VERSION", "EditOp", "EditPlan", "GradePoint", "HslBand", "HSL_BAND_CENTERS",
           "LocalRange", "LocalShape", "parse_mind_response", "parse_v8_response",
           "ops_to_v8", "ops_to_v8_text", "ops_from_v8", "strip_think", "OP_ORDER",
           "quantize_ops", "OpName", "SemTarget", "HslBandName"]
