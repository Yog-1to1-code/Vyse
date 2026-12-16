"""Closed-loop selector: render N candidate plans, score, return the winner.

Composite score (higher is better):
    score = separation_after
            - 0.5 * physics_penalty
            - 0.02 * (highlight+shadow clip% after)     [mild absolute term]
Deterministic: same inputs always pick the same branch (ties -> earliest).
Runner-up renders are returned too so [AUTO] mode can offer alternatives.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Union

import numpy as np

from vyse_critic.physics import CriticReport, analyze_images, suggested_fix
from vyse_engine.renderer import apply_ops
from vyse_eye.image_io import load_linear_float32
from vyse_mind.schema import EditOp, EditPlan


@dataclass
class BranchResult:
    index: int
    plan: EditPlan
    rendered_linear: np.ndarray
    report: CriticReport
    score: float


@dataclass
class BestBranchResult:
    winner: BranchResult
    branches: list[BranchResult] = field(default_factory=list)
    suggested_fixes: list[dict] = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"winner=branch#{self.winner.index} score={self.winner.score:.4f}"]
        for b in self.branches:
            lines.append(f" branch#{b.index} score={b.score:.4f} penalty={b.report.penalty:.3f} "
                         f"sep={b.report.separation_after:.3f}")
        if self.suggested_fixes:
            lines.append(f" suggested 1-step fixes: {self.suggested_fixes}")
        return "\n".join(lines)


def _as_plan(raw, idx: int) -> EditPlan:
    if isinstance(raw, EditPlan):
        return raw
    if isinstance(raw, dict) and "edit_ops" in raw:
        return EditPlan(vision=str(raw.get("vision", "")), critique=str(raw.get("critique", "")),
                        edit_ops=[EditOp(**o) for o in raw["edit_ops"]])
    if isinstance(raw, (list, tuple)):
        return EditPlan(vision=f"branch {idx}", edit_ops=[o if isinstance(o, EditOp) else EditOp(**o) for o in raw])
    raise TypeError(f"candidate plan #{idx} must be EditPlan | dict | list[EditOp], got {type(raw)}")


def select_best_branch(original, candidate_plans) -> BestBranchResult:
    """original: path or gamma/uint8 array. candidate_plans: >=1 plans (3 in [AUTO])."""
    if not candidate_plans:
        raise ValueError("select_best_branch needs at least one candidate plan")
    linear = load_linear_float32(original) if not isinstance(original, np.ndarray) or original.dtype != np.float32 else original
    # ndarray float32 input is treated as gamma sRGB (documented in image_io)
    if isinstance(original, np.ndarray) and original.dtype == np.float32:
        from vyse_eye.oklab import srgb_to_linear
        linear = srgb_to_linear(original)
    branches: list[BranchResult] = []
    for i, raw in enumerate(candidate_plans):
        plan = _as_plan(raw, i)
        rendered = apply_ops(linear, plan.edit_ops)
        rep = analyze_images(linear, rendered)
        from vyse_eye.oklab import linear_srgb_to_oklab
        from vyse_eye.telemetry import compute_telemetry
        t = compute_telemetry(linear_srgb_to_oklab(np.clip(rendered, 0, None)))
        score = rep.separation_after - 0.5 * rep.penalty - 0.02 * (t.highlight_clip_pct + t.shadow_clip_pct)
        branches.append(BranchResult(i, plan, rendered, rep, float(score)))
    winner = max(branches, key=lambda b: (b.score, -b.index))
    return BestBranchResult(winner=winner, branches=branches,
                            suggested_fixes=suggested_fix(winner.report) if not winner.report.clean else [])


__all__ = ["BranchResult", "BestBranchResult", "select_best_branch"]
