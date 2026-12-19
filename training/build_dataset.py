"""Compile parsed FiveK/XMP records into chat-formatted SFT JSONL.

Input : --root with images + .xmp sidecars (training/parse_fivek.py logic),
        optional --traces teacher JSONL ({image, vision, critique}) from
        training/distill_critiques.py.
Output: JSONL, one record per photo:
  {image, intent, edit_ops,
   messages: [system=Read Guide, user="Intent: …\\n\\n<Photo-IR v2>", assistant="<vision>…<critique>…<edit_ops>…"],
   prompt, completion}   # legacy text fields (raw concat) — SFT training tokenizes
                          # `messages` via the Qwen chat template (completion-only
                          # masking in train_sft_cuda.build_example); do not train on these
50/50 [AUTO] intent dropout is seeded (--seed) via parse_fivek.build_dataset.
Without teacher traces a *templated* grounded trace is synthesised from the
ops/telemetry (marked source="template") so the pipeline runs end-to-end;
run distill_critiques.py first for real teacher traces.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from training.parse_fivek import build_dataset as _build_records

READ_GUIDE = Path(__file__).resolve().parents[1] / "vyse_mind" / "read_guide.md"


def _template_trace(rec: dict) -> tuple[str, str]:
    ops = rec.get("edit_ops") or []
    kinds = ", ".join(sorted({o["op"] for o in ops})) or "no-op"
    vision = f"Execute the expert edit plan ({kinds}) faithfully: protect highlights, keep skin natural, preserve the photographer's intent."
    critique = f"Expert reference edit uses: {json.dumps(ops, separators=(',', ':'))}"
    return vision, critique


def to_chat_record(rec: dict, traces: dict, guide_text: str) -> dict:
    ops = rec["edit_ops"]
    trace = traces.get(rec.get("image") or "")
    if trace:
        vision, critique, source = trace["vision"], trace["critique"], "teacher"
    else:
        vision, critique = _template_trace(rec)
        source = "template"
    from vyse_mind.schema import EditOp, EditPlan, quantize_ops
    # Schema-v2 quantization (EV 0.1 / hue 5deg / chroma 2dp) for training data
    ops = quantize_ops(ops)
    assistant = EditPlan(vision=vision, critique=critique,
                         edit_ops=[EditOp(**o) for o in ops]).to_xml()
    user = f"Intent: {rec['intent']}\n\n{rec.get('photo_ir', '')}"
    return {
        "image": rec.get("image"), "intent": rec["intent"], "edit_ops": ops, "trace_source": source,
        "messages": [
            {"role": "system", "content": guide_text},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "prompt": f"{guide_text}\n\n{user}\n",
        "completion": assistant,
    }


def to_chat_record_v8(rec: dict, header_text: str, grid: str = "4x4") -> dict:
    """v8 record: compact header system, (optionally downsampled) Photo-IR
    user, bare edit_ops JSON assistant (no vision/critique prose)."""
    from vyse_eye.compiler import compact_photo_ir_text, downsample_photo_ir_grid
    from vyse_mind.schema import ops_from_v8, ops_to_v8_text
    ir = compact_photo_ir_text(rec.get("photo_ir", ""))
    if grid == "4x4":
        ir = downsample_photo_ir_grid(ir, 4, 4)
    completion = ops_to_v8_text(rec["edit_ops"])
    ops = [o.model_dump(by_alias=True, exclude_none=True) for o in ops_from_v8(completion)]
    user = f"Intent: {rec['intent']}\n\n{ir}"
    return {
        "image": rec.get("image"), "intent": rec["intent"], "edit_ops": ops,
        "format": "v8", "trace_source": "v8-compact",
        "messages": [
            {"role": "system", "content": header_text},
            {"role": "user", "content": user},
            {"role": "assistant", "content": completion},
        ],
        "prompt": f"{header_text}\n\n{user}\n",
        "completion": completion,
    }


def load_traces(path: str | None) -> dict:
    if not path:
        return {}
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["image"]] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="local photo+XMP root (omit with --manifest)")
    ap.add_argument("--manifest", default=None, help="streamed manifest JSONL/URL (see training/stream_dataset.py)")
    ap.add_argument("--out", required=True, help="train JSONL out (streamed mode: run dir's dataset_train.jsonl parent)")
    ap.add_argument("--traces", default=None, help="teacher traces JSONL from distill_critiques.py")
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.05)
    args = ap.parse_args()
    if args.manifest:
        # Streamed mode: metadata upfront, pixels fetched/discarded per sample,
        # sqlite-checkpointed resume, hash split. --out is the train file path;
        # its parent is the run dir.
        from training.stream_dataset import run_stream
        stats = run_stream(args.manifest, Path(args.out).parent, limit=args.limit,
                           seed=args.seed, dropout=args.dropout)
        print(f"streamed: {json.dumps(stats)} -> {Path(args.out).parent}/dataset_train.jsonl (+_val, checkpoint_state.sqlite)")
        return
    if not args.root:
        ap.error("--root required without --manifest")
    guide = READ_GUIDE.read_text()
    traces = load_traces(args.traces)
    records = _build_records(Path(args.root), dropout=args.dropout, seed=args.seed, with_photo_ir=True)
    if args.limit:
        records = records[: args.limit]
    chat = [to_chat_record(r, traces, guide) for r in records]
    # Deterministic hash split by image id (same rule as streamed mode; no leakage across restarts).
    from training.stream_dataset import split_for_id
    val_rows = [r for r in chat if split_for_id(r.get("image") or "") == "val"]
    train_rows = [r for r in chat if split_for_id(r.get("image") or "") == "train"]
    n_val = len(val_rows)
    chat = train_rows + val_rows
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    val_path = out.with_name(out.stem + "_val" + out.suffix)
    with out.open("w") as fh:
        for r in train_rows:
            fh.write(json.dumps(r) + "\n")
    with val_path.open("w") as fh:
        for r in val_rows:
            fh.write(json.dumps(r) + "\n")
    n_auto = sum(r["intent"] == "[AUTO]" for r in chat)
    n_teacher = sum(r["trace_source"] == "teacher" for r in chat)
    print(f"wrote {len(chat) - n_val} train -> {out}, {n_val} val -> {val_path} "
          f"([AUTO]={n_auto}, teacher_traces={n_teacher}, templates={len(chat) - n_teacher})")


if __name__ == "__main__":
    main()
