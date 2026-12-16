"""Vyse CLI: inspect | zoom | render | verify | auto"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="vyse", description="Project Vyse — neuro-symbolic photo editing")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("inspect"); p.add_argument("image")
    p = sub.add_parser("zoom"); p.add_argument("image"); p.add_argument("row", type=int); p.add_argument("col", type=int)
    p = sub.add_parser("render"); p.add_argument("image"); p.add_argument("ops_json"); p.add_argument("out")
    p = sub.add_parser("verify"); p.add_argument("before"); p.add_argument("after")
    p = sub.add_parser("auto"); p.add_argument("image"); p.add_argument("out")
    p = sub.add_parser("export"); p.add_argument("ops_json"); p.add_argument("image")
    p.add_argument("--xmp"); p.add_argument("--cube")
    args = ap.parse_args(argv)

    if args.cmd == "inspect":
        from vyse_eye.compiler import encode_image
        print(encode_image(args.image))
    elif args.cmd == "zoom":
        from vyse_eye.grid_encoder import zoom_cell
        print(zoom_cell(args.image, args.row, args.col).to_text())
    elif args.cmd == "render":
        from vyse_engine.renderer import load_ops_json, render_image
        render_image(args.image, load_ops_json(args.ops_json), args.out)
        print(f"rendered -> {args.out}")
    elif args.cmd == "verify":
        from vyse_critic.physics import analyze_images
        from vyse_eye.image_io import load_linear_float32
        print(analyze_images(load_linear_float32(args.before), load_linear_float32(args.after)).to_text())
    elif args.cmd == "auto":
        # Phase-2 fast path: single decode; telemetry-only (no neural Eye);
        # branch search on 1024px preview; winner rendered once at native res.
        from vyse_critic.loop import select_best_branch
        from vyse_eye.image_io import downscale_area, load_uint8_srgb, save_srgb_float32
        from vyse_eye.oklab import linear_srgb_to_oklab, linear_to_srgb, srgb_to_linear
        from vyse_eye.telemetry import compute_telemetry
        from vyse_mind.schema import EditOp, EditPlan
        import numpy as np
        u8 = load_uint8_srgb(args.image)
        # Resize uint8 first (full-frame float copy avoided), then convert the small preview.
        from vyse_eye.oklab import srgb_to_linear as _s2l
        preview_u8 = downscale_area(u8, 1024)  # uint8 preserved
        preview_gamma = preview_u8.astype(np.float32) / 255.0
        t = compute_telemetry(linear_srgb_to_oklab(_s2l(preview_gamma)))
        base = []
        if t.shadow_clip_pct > 2: base.append(EditOp(op="tone_curve", shadows=0.3, blacks=0.1))
        if t.highlight_clip_pct > 1: base.append(EditOp(op="tone_curve", highlights=-0.35, whites=-0.2))
        if not base: base.append(EditOp(op="exposure", ev=0.1))
        res = select_best_branch(u8, [EditPlan(edit_ops=base),
                                              EditPlan(edit_ops=base + [EditOp(op="vignette", amount=-0.15)]),
                                              EditPlan(edit_ops=[EditOp(op="tone_curve", shadows=0.15, highlights=-0.15)])])
        save_srgb_float32(linear_to_srgb(res.winner.rendered_linear), args.out)
        print(res.summary()); print(f"auto-retouched -> {args.out} (branch {res.winner.index})")
    elif args.cmd == "export":
        from vyse_engine.exporter import export_cube, export_xmp
        from vyse_engine.renderer import load_ops_json
        ops = load_ops_json(args.ops_json)
        if args.xmp: print("xmp:", export_xmp(ops, args.image, args.xmp))
        if args.cube:
            path, skipped = export_cube(ops, args.cube)
            print(f"cube: {path}" + (f" skipped(spatial): {skipped}" if skipped else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
