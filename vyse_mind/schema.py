"""Pydantic v2 schemas for Vyse-Mind output + XML-blocking parser.

Model output contract:
    <vision>...</vision> <critique>...</critique> <edit_ops>[...JSON...]</edit_ops>
Validation is strict: unknown ops / out-of-range parameters fail loudly so
invalid plans never reach the deterministic engine.
"""
from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, Field, model_validator

OpName = Literal[
    "exposure", "tone_curve", "oklab_wb", "hsl_shift",
    "local_dodge_burn", "clarity_grain", "vignette",
]


def _rng(field: str, lo: float, hi: float):
    return Field(default=0.0, ge=lo, le=hi, description=f"{field} in [{lo},{hi}]")


class EditOp(BaseModel):
    op: OpName
    scope: str = Field(default="global", description="global | mask name | cell_XY | cell_XY-ZW")

    # exposure
    ev: float = _rng("ev", -3.0, 3.0)
    # tone_curve
    highlights: float = _rng("highlights", -1.0, 1.0)
    shadows: float = _rng("shadows", -1.0, 1.0)
    whites: float = _rng("whites", -1.0, 1.0)
    blacks: float = _rng("blacks", -1.0, 1.0)
    # oklab_wb
    delta_a: float = _rng("delta_a", -0.3, 0.3)
    delta_b: float = _rng("delta_b", -0.3, 0.3)
    # hsl_shift
    hue_center: float = Field(default=0.0, ge=0.0, le=360.0)
    delta_h: float = _rng("delta_h(deg)", -180.0, 180.0)
    delta_s: float = _rng("delta_s", -1.0, 1.0)
    delta_l: float = _rng("delta_l", -1.0, 1.0)
    # local_dodge_burn / clarity_grain
    feather_px: float = Field(default=32.0, ge=0.0, le=512.0)
    micro_contrast: float = _rng("micro_contrast", -1.0, 1.0)
    grain_sigma: float = Field(default=0.0, ge=0.0, le=0.5)
    grain_seed: int = 0
    # vignette
    amount: float = _rng("amount", -1.0, 1.0)
    midpoint: float = Field(default=0.65, ge=0.0, le=1.0)
    roundness: float = Field(default=1.0, ge=0.0, le=2.0)

    @model_validator(mode="after")
    def _scope_syntax(self):
        s = self.scope.strip()
        if s == "global" or not s.startswith("cell_"):
            return self
        ref = s[5:].upper()
        if "-" in ref:
            a, b = ref.split("-", 1)
            for part in (a, b):
                if not (len(part) >= 2 and part[0].isalpha() and part[1:].isdigit()):
                    raise ValueError(f"bad cell range in scope {self.scope!r}")
        elif not (len(ref) >= 2 and ref[0].isalpha() and ref[1:].isdigit()):
            raise ValueError(f"bad cell scope {self.scope!r}, expected e.g. cell_B2 or cell_D4-E5")
        return self


class EditPlan(BaseModel):
    vision: str = ""
    critique: str = ""
    edit_ops: list[EditOp] = Field(default_factory=list)

    def to_xml(self) -> str:
        ops = json.dumps([o.model_dump() for o in self.edit_ops], indent=2)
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


__all__ = ["EditOp", "EditPlan", "parse_mind_response", "OpName"]
