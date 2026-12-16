"""MIT-Adobe FiveK + PlayRaw .xmp stacks -> SFT JSONL with 50/50 intent dropout.

Usage:
  python -m training.parse_fivek --root /data/fivek --out data/sft.jsonl --seed 0
  python -m training.parse_fivek --root /data/fivek --out data/sft.jsonl --no-photo-ir

Each output line: {image, xmp, intent, edit_ops, photo_ir?}
Intent is a short human prompt when present in a sibling .txt/.json, else a
template derived from the dominant ops; with probability 0.5 (seeded) the
intent is replaced by "[AUTO]" (Intent Dropout). Photo-IR is compiled when
the source image exists next to its sidecar and --no-photo-ir is not passed
(compiling 5k images is slow; do it in the distillation pass instead).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from training.parse_xmp import parse_xmp_file


def _intent_for(ops: list[dict], xmp_path: Path) -> str:
    txt = xmp_path.with_suffix(".txt")
    if txt.exists():
        return txt.read_text().strip()[:200]
    kinds = {o["op"] for o in ops}
    hints = []
    if "vignette" in kinds: hints.append("framed with a vignette")
    if any(o["op"] == "tone_curve" and o.get("highlights", 0) < -0.1 for o in ops): hints.append("highlight roll-off")
    if any(o["op"] == "oklab_wb" and o.get("delta_b", 0) > 0.02 for o in ops): hints.append("warm")
    if any(o["op"] == "oklab_wb" and o.get("delta_b", 0) < -0.02 for o in ops): hints.append("cool")
    return ("Make it " + ", ".join(hints)) if hints else "Clean natural edit"


def build_dataset(root: Path, dropout: float = 0.5, seed: int = 0, with_photo_ir: bool = False):
    rng = random.Random(seed)
    records = []
    for xmp in sorted(root.rglob("*.xmp")):
        try:
            ops = parse_xmp_file(xmp)
        except Exception as exc:
            print(f"skip {xmp}: {exc}")
            continue
        img_candidates = [xmp.with_suffix(ext) for ext in (".dng", ".DNG", ".jpg", ".png", ".tif")]
        img = next((c for c in img_candidates if c.exists()), None)
        intent = "[AUTO]" if rng.random() < dropout else _intent_for(ops, xmp)
        rec = {"image": img.name if img else None, "xmp": str(xmp), "intent": intent, "edit_ops": ops}
        if with_photo_ir and img is not None:
            from vyse_eye.compiler import encode_image
            rec["photo_ir"] = encode_image(str(img))
        records.append(rec)
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-photo-ir", action="store_true", help="default: Photo-IR only when image present")
    args = ap.parse_args()
    recs = build_dataset(Path(args.root), args.dropout, args.seed, with_photo_ir=not args.no_photo_ir)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    n_auto = sum(r["intent"] == "[AUTO]" for r in recs)
    print(f"wrote {len(recs)} records -> {out} ([AUTO]={n_auto}, steered={len(recs)-n_auto})")


if __name__ == "__main__":
    main()
