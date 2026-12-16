"""Vyse MCP server (FastMCP).

Run:  python -m mcp_server.server        (stdio transport, for MCP clients)
Tools wrap the deterministic Phase-1 core so any external agent (or a future
local Vyse-Mind) can inspect -> plan -> render -> verify a photo.
"""
from __future__ import annotations

import json

from vyse_eye.compiler import encode_image_ir
from vyse_eye.grid_encoder import zoom_cell as zoom_grid_cell
from vyse_eye.image_io import load_linear_float32
from vyse_engine.renderer import render_image
from vyse_mind.inference import read_guide
from vyse_mind.schema import EditOp


def build_server():
    try:
        from fastmcp import FastMCP
    except ImportError as exc:  # pragma: no cover
        raise ImportError("fastmcp required: pip install fastmcp (part of vyse deps)") from exc

    mcp = FastMCP("vyse")

    @mcp.resource("vyse://read-guide")
    def guide() -> str:
        return read_guide()

    @mcp.tool()
    def inspect_photo(image_path: str) -> str:
        """Return the Photo-IR text block for an image (no pixels leave the machine)."""
        return encode_image_ir(image_path).text

    @mcp.tool()
    def zoom_cell(image_path: str, row: int, col: int) -> str:
        """8x8 native-resolution LL-AA-BB-FF subgrid for one 16x16 cell (row/col 0-based)."""
        return zoom_grid_cell(image_path, row, col).to_text()

    @mcp.tool()
    def apply_edits(image_path: str, edit_ops_json: str, output_path: str) -> str:
        """Render edit_ops_json (JSON array) onto image_path -> output_path. Returns JSON summary."""
        ops = [EditOp(**o) for o in json.loads(edit_ops_json)]
        rendered = render_image(image_path, ops, output_path)
        return json.dumps({"output": output_path, "ops_applied": len(ops),
                           "shape": list(rendered.shape)})

    @mcp.tool()
    def auto_retouch(image_path: str, output_path: str) -> str:
        """Deterministic conservative auto-retouch (Phase-1 heuristic brain:
        lift crushed shadows, roll off clipped highlights, gentle vignette).
        Replaced by the trained Vyse-Mind LoRA in Phase 3."""
        from vyse_critic.loop import select_best_branch

        ir = encode_image_ir(image_path)
        t = ir.telemetry
        plans = []
        base = []
        if t.shadow_clip_pct > 2 or t.zone_pct[0] + t.zone_pct[1] > 15:
            base.append(EditOp(op="tone_curve", shadows=0.3, blacks=0.1))
        if t.highlight_clip_pct > 1 or t.zone_pct[10] > 2:
            base.append(EditOp(op="tone_curve", highlights=-0.35, whites=-0.2))
        if not base:
            base.append(EditOp(op="exposure", ev=0.1))
        candidates = [base,
                      base + [EditOp(op="vignette", amount=-0.15)],
                      [EditOp(op="tone_curve", shadows=0.15, highlights=-0.15)]]
        from vyse_mind.schema import EditPlan
        res = select_best_branch(image_path, [EditPlan(edit_ops=c) for c in candidates])
        from vyse_engine.renderer import apply_ops
        from vyse_eye.image_io import save_srgb_float32
        from vyse_eye.oklab import linear_to_srgb
        import numpy as np
        save_srgb_float32(linear_to_srgb(np.clip(res.winner.rendered_linear, 0, None)), output_path)
        return json.dumps({"output": output_path, "winner_branch": res.winner.index,
                           "summary": res.summary()})

    @mcp.tool()
    def verify_edit(before_path: str, after_path: str) -> str:
        """Physics-verify before->after; returns the Critic report as text."""
        from vyse_critic.physics import analyze_images

        rep = analyze_images(load_linear_float32(before_path), load_linear_float32(after_path))
        return rep.to_text()

    return mcp


def main():
    build_server().run()  # stdio


if __name__ == "__main__":
    main()
