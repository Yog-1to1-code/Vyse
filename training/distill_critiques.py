"""Offline teacher distillation of <vision>/<critique> traces.

For each dataset record (Photo-IR_before + expert edit_ops [+ Photo-IR_after
when the source image exists]), ask a strong teacher model (any
OpenAI-compatible endpoint: OpenAI, Gemini via its OpenAI-compat layer,
local vLLM, …) to write just the <vision> and <critique> blocks. The
<edit_ops> always come from the expert XMP — never from the teacher.

Resume-on-interrupt: results are appended to --out as JSONL; keys already
present are skipped on rerun.

Env: VYSE_TEACHER_API_KEY (or OPENAI_API_KEY), VYSE_TEACHER_BASE_URL
(default https://api.openai.com/v1), VYSE_TEACHER_MODEL (default gpt-4o-mini).
--dry-run prints the exact prompt for the first record (no network, no key).
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path

SYSTEM = """You are a senior photo retoucher. Given Photo-IR measurements and the expert's edit operations, write ONLY two XML blocks:
<vision>one or two sentences naming the intended final photograph (specific zones/cells/colour)</vision>
<critique>what is measurably wrong in the BEFORE photo, citing exact grid cells, LL/AA/BB values and zone stats from the Photo-IR</critique>
Do not output edit_ops. Do not invent numbers not in the Photo-IR."""


def build_prompt(rec: dict, photo_ir_after: str | None) -> str:
    parts = [f"BEFORE Photo-IR:\n{rec.get('photo_ir', '')}",
             f"Expert edit_ops (ground truth):\n{json.dumps(rec.get('edit_ops') or [])}"]
    if photo_ir_after:
        parts.append(f"AFTER Photo-IR:\n{photo_ir_after}")
    return "\n\n".join(parts)


def call_teacher(prompt: str, model: str, base_url: str, api_key: str, timeout: int = 120) -> str:
    body = json.dumps({"model": model, "temperature": 0.2,
                       "messages": [{"role": "system", "content": SYSTEM},
                                    {"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read())
    return data["choices"][0]["message"]["content"]


def parse_trace(text: str) -> tuple[str, str]:
    import re
    v = re.search(r"<vision>(.*?)</vision>", text, re.DOTALL)
    c = re.search(r"<critique>(.*?)</critique>", text, re.DOTALL)
    if not (v and c):
        raise ValueError(f"teacher output missing blocks: {text[:300]}")
    return v.group(1).strip(), c.group(1).strip()


def _after_photo_ir(rec: dict, root: Path) -> str | None:
    if not rec.get("image"):
        return None
    img = root / rec["image"]
    if not img.exists() or not rec.get("edit_ops"):
        return None
    try:
        from vyse_engine.renderer import apply_ops
        from vyse_eye.compiler import compile_photo_ir
        from vyse_eye.image_io import downscale_area, load_linear_float32
        from vyse_eye.oklab import linear_to_srgb
        preview = downscale_area(load_linear_float32(str(img)), 1024)
        rendered = apply_ops(preview, rec["edit_ops"])
        return compile_photo_ir(linear_to_srgb(rendered)).text
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="JSONL from build_dataset (pre-distill: image/intent/edit_ops/photo_ir)")
    ap.add_argument("--root", default=".", help="image root for Photo-IR_after rendering")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.environ.get("VYSE_TEACHER_MODEL", "gpt-4o-mini"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="print first prompt and exit (no network/key needed)")
    args = ap.parse_args()

    records = [json.loads(l) for l in Path(args.dataset).read_text().splitlines() if l.strip()]
    if args.limit:
        records = records[: args.limit]
    if args.dry_run:
        rec = records[0]
        print(SYSTEM + "\n\n" + build_prompt(rec, _after_photo_ir(rec, Path(args.root))))
        return

    api_key = os.environ.get("VYSE_TEACHER_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("set VYSE_TEACHER_API_KEY or OPENAI_API_KEY (or use --dry-run)")
    base_url = os.environ.get("VYSE_TEACHER_BASE_URL", "https://api.openai.com/v1")

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                r = json.loads(line); done[r["image"]] = r
    # Resume-by-ID sqlite checkpoint (survives partial last line / file truncation).
    from training.stream_dataset import CheckpointStore
    store = CheckpointStore(out.parent / "distill_checkpoint.sqlite", flush_every=1)
    done_ids = set(done) | store.processed_ids()
    root = Path(args.root)
    try:
        with out.open("a") as fh:
            for rec in records:
                if rec.get("image") in done_ids:
                    continue
                prompt = build_prompt(rec, _after_photo_ir(rec, root))
                vision, critique = parse_trace(call_teacher(prompt, args.model, base_url, api_key))
                row = {"image": rec.get("image"), "vision": vision, "critique": critique}
                fh.write(json.dumps(row) + "\n"); fh.flush(); os.fsync(fh.fileno())
                store.mark_processed(row["image"], "distill")
                print(f"distilled {row['image']}")
    finally:
        store.close()
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
