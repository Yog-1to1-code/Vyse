"""Closed-loop selector: render N candidate plans, score, return the winner.

Phase 2: candidate rendering + Critic scoring run on a <=1024px preview;
only the winning branch is re-rendered at native resolution.
Composite score (higher is better):
    score = separation_after
            - 0.5 * physics_penalty
            - 0.02 * (highlight+shadow clip% after)     [mild absolute term]
Deterministic: same inputs always pick the same branch (ties -> earliest).
Runner-up renders are preview-resolution; the winner's rendered_linear is native.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from vyse_critic.physics import CriticReport, analyze_oklab, suggested_fix
from vyse_engine.renderer import apply_ops
from vyse_eye.image_io import downscale_area, load_linear_float32
from vyse_eye.oklab import linear_srgb_to_oklab
from vyse_eye.telemetry import compute_telemetry
from vyse_mind.schema import EditOp, EditPlan

PREVIEW_MAX_DIM = 1024


@dataclass
class BranchResult:
    index: int
    plan: EditPlan
    rendered_linear: np.ndarray  # native-res for the winner, preview-res for runners-up
    report: CriticReport
    score: float


@dataclass
class BestBranchResult:
    winner: BranchResult
    branches: list[BranchResult] = field(default_factory=list)
    suggested_fixes: list[dict] = field(default_factory=list)
    preview_max_dim: int = PREVIEW_MAX_DIM
    native_winner_rendered: bool = False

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


def _combined_local_mask(preview: np.ndarray, plan: EditPlan):
    """Union of scoped-op masks (for the mask-edge halo detector), or None."""
    from vyse_engine.masks import local_mask, resolve_mask
    union = None
    for op in plan.edit_ops:
        if op.op == "local":
            m = local_mask(op, preview)
        elif op.scope == "global":
            continue
        else:
            m = resolve_mask(op.scope, preview, feather_px=op.feather_px)
        union = m if union is None else np.maximum(union, m)
    return union


def select_best_branch(original, candidate_plans, preview_max_dim: int = PREVIEW_MAX_DIM,
                       render_native_winner: bool = True) -> BestBranchResult:
    """original: path | uint8/float-gamma ndarray | linear float32 flagged by caller convention
    (ndarray float32 = gamma sRGB, matching Phase-1 behaviour; paths/uint8 via LUT)."""
    if not candidate_plans:
        raise ValueError("select_best_branch needs at least one candidate plan")
    if isinstance(original, np.ndarray) and original.dtype == np.float32:
        from vyse_eye.oklab import srgb_to_linear
        native = srgb_to_linear(original)
    else:
        native = load_linear_float32(original)
    preview = downscale_area(native, preview_max_dim) if preview_max_dim else native
    is_preview = preview.shape != native.shape
    before_ok = linear_srgb_to_oklab(preview)
    branches: list[BranchResult] = []
    for i, raw in enumerate(candidate_plans):
        plan = _as_plan(raw, i)
        rendered = apply_ops(preview, plan.edit_ops)
        after_ok = linear_srgb_to_oklab(np.clip(rendered, 0, None))
        mask = _combined_local_mask(preview, plan)
        rep = analyze_oklab(before_ok, after_ok, mask=mask)
        t = compute_telemetry(after_ok)
        score = rep.separation_after - 0.5 * rep.penalty - 0.02 * (t.highlight_clip_pct + t.shadow_clip_pct)
        branches.append(BranchResult(i, plan, rendered, rep, float(score)))
    winner = max(branches, key=lambda b: (b.score, -b.index))
    native_done = False
    if is_preview and render_native_winner:
        winner.rendered_linear = apply_ops(native, winner.plan.edit_ops, inplace=True)
        native_done = True
    return BestBranchResult(winner=winner, branches=branches,
                            suggested_fixes=suggested_fix(winner.report) if not winner.report.clean else [],
                            preview_max_dim=preview_max_dim, native_winner_rendered=native_done)


__all__ = ["BranchResult", "BestBranchResult", "select_best_branch", "PREVIEW_MAX_DIM"]
