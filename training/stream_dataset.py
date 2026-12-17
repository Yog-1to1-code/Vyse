"""Streamed dataset compilation: metadata upfront, pixels on demand, zero disk bloat.

Manifest: JSONL with one object per sample:
  {"id": str, "image_url": str,
   "edit_ops": [...] | "xmp": "<xml…>" | "xmp_url": str,   (one required)
   "edited_url": str (optional; fetched+decoded then discarded),
   "intent": str (optional; else derived from ops, then 50/50 [AUTO] dropout)}
HF streaming alternative: build such a manifest from a datasets URL list, or
feed entries programmatically (see notebooks/01).

For each entry we fetch image bytes (retry x3, exponential backoff), compile
Photo-IR v2 (12x12 LLABF) in memory, validate the EditPlan, append one chat
record to dataset_train.jsonl / dataset_val.jsonl (hash split 95/5 by id),
optionally write a 512px GRPO preview JPEG, then discard the raw bytes.
A 1-step prefetch (ThreadPoolExecutor, 2 workers) downloads the next image
while the current one compiles. Progress/checkpoint state lives in
checkpoint_state.sqlite; reruns skip processed ids exactly. Failures land in
failed_ids.jsonl and never abort the batch.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import sqlite3
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from training.build_dataset import to_chat_record as _to_chat_record
from training.parse_xmp import parse_xmp_file

READ_GUIDE = Path(__file__).resolve().parents[1] / "vyse_mind" / "read_guide.md"
PREVIEW_MAX = 512


class FetchError(RuntimeError):
    pass


def split_for_id(sample_id: str) -> str:
    """Deterministic 95/5 hash split by image ID (stable across restarts)."""
    h = int(hashlib.sha256(str(sample_id).encode()).hexdigest()[:8], 16)
    return "val" if h % 100 >= 95 else "train"


def _intent_dropout(sample_id: str, seed: int, dropout: float) -> bool:
    h = int(hashlib.sha256(f"{seed}:{sample_id}".encode()).hexdigest()[:8], 16)
    return (h % 10000) / 10000.0 < dropout


def _intent_for_ops(ops: list[dict]) -> str:
    hints = []
    if any(o.get("op") == "vignette" for o in ops):
        hints.append("framed with a vignette")
    if any(o.get("op") == "tone_curve" and o.get("highlights", 0) < -0.1 for o in ops):
        hints.append("highlight roll-off")
    if any(o.get("op") == "oklab_wb" and o.get("delta_b", 0) > 0.02 for o in ops):
        hints.append("warm")
    if any(o.get("op") == "oklab_wb" and o.get("delta_b", 0) < -0.02 for o in ops):
        hints.append("cool")
    return ("Make it " + ", ".join(hints)) if hints else "Clean natural edit"


def fetch_bytes(url: str, retries: int = 3, backoff_base: float = 0.1, timeout: int = 60) -> bytes:
    last = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last = exc
            if attempt + 1 < retries:
                time.sleep(backoff_base * (2 ** attempt))
    raise FetchError(f"GET {url} failed after {retries} retries: {type(last).__name__}: {last}")


class CheckpointStore:
    """SQLite-backed processed/failed registry with batched commits (fsync at flush)."""

    def __init__(self, path: Path, flush_every: int = 25):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.execute("CREATE TABLE IF NOT EXISTS processed (id TEXT PRIMARY KEY, split TEXT)")
        self.conn.execute("CREATE TABLE IF NOT EXISTS failed (id TEXT PRIMARY KEY, error TEXT)")
        self.conn.commit()
        self.flush_every = max(1, flush_every)
        self._pending = 0

    def processed_ids(self) -> set:
        return {r[0] for r in self.conn.execute("SELECT id FROM processed")}

    def mark_processed(self, sample_id: str, split: str) -> None:
        self.conn.execute("INSERT OR IGNORE INTO processed VALUES (?,?)", (str(sample_id), split))
        self._pending += 1
        if self._pending >= self.flush_every:
            self.flush()

    def mark_failed(self, sample_id: str, error: str) -> None:
        self.conn.execute("INSERT OR REPLACE INTO failed VALUES (?,?)", (str(sample_id), error[:500]))
        self.flush()

    def flush(self) -> None:
        self.conn.commit()
        self._pending = 0
        try:
            fd = os.open(str(self.path), os.O_RDONLY)
            os.fsync(fd); os.close(fd)
        except OSError:
            pass

    def close(self) -> None:
        self.flush(); self.conn.close()


def _fetch_entry(entry: dict, retries: int, backoff_base: float) -> dict:
    out = {"id": entry["id"]}
    out["image_bytes"] = fetch_bytes(entry["image_url"], retries, backoff_base)
    if entry.get("edited_url"):
        out["edited_bytes"] = fetch_bytes(entry["edited_url"], retries, backoff_base)  # decoded+discarded downstream
    if entry.get("xmp_url"):
        out["xmp_text"] = fetch_bytes(entry["xmp_url"], retries, backoff_base).decode("utf-8", "replace")
    return out


def _compile_entry(entry: dict, fetched: dict, seed: int, dropout: float, guide: str) -> dict:
    from PIL import Image, ImageOps
    with Image.open(io.BytesIO(fetched["image_bytes"])) as im:
        pil = ImageOps.exif_transpose(im).convert("RGB")
        arr_u8 = np.asarray(pil)
    if fetched.get("edited_bytes"):
        with Image.open(io.BytesIO(fetched["edited_bytes"])) as im:  # validate decodable, then discard
            ImageOps.exif_transpose(im).convert("RGB").load()
    if entry.get("edit_ops") is not None:
        ops = entry["edit_ops"]
    elif fetched.get("xmp_text"):
        ops = parse_xmp_file(fetched["xmp_text"])
    elif entry.get("xmp"):
        ops = parse_xmp_file(entry["xmp"])
    else:
        raise ValueError(f"entry {entry['id']}: no edit_ops/xmp/xmp_url")
    from vyse_eye.compiler import compile_photo_ir
    photo_ir = compile_photo_ir(arr_u8.astype(np.float32) / 255.0).text  # gamma float [0,1]
    intent = "[AUTO]" if _intent_dropout(str(entry["id"]), seed, dropout) else entry.get("intent") or _intent_for_ops(ops)
    rec = {"image": str(entry["id"]), "intent": intent, "edit_ops": ops, "photo_ir": photo_ir}
    chat = _to_chat_record(rec, {}, guide)
    # validate strictly (raises on invalid ops -> caller logs failed)
    from vyse_mind.schema import parse_mind_response
    parse_mind_response(chat["messages"][2]["content"])
    chat["_preview_pil"] = pil.copy()  # only for optional preview write; dropped by caller
    return chat


def _write_preview(pil_img, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = pil_img.copy()
    im.thumbnail((PREVIEW_MAX, PREVIEW_MAX))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    path.write_bytes(buf.getvalue())


def load_manifest(source: str) -> list[dict]:
    """Manifest JSONL from a local path or http(s) URL."""
    if source.startswith("http://") or source.startswith("https://"):
        raw = fetch_bytes(source).decode("utf-8", "replace")
        lines = raw.splitlines()
    else:
        lines = Path(source).read_text().splitlines()
    return [json.loads(l) for l in lines if l.strip()]


def run_stream(manifest_source: str, out_dir: str | Path, *, limit: int = 0, seed: int = 42,
               dropout: float = 0.5, save_previews: bool = True, flush_every: int = 25,
               retries: int = 3, backoff_base: float = 0.1) -> dict:
    """Stream-compile a manifest into <out_dir>/dataset_{train,val}.jsonl (resumable)."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    guide = READ_GUIDE.read_text()
    store = CheckpointStore(out_dir / "checkpoint_state.sqlite", flush_every=flush_every)
    done = store.processed_ids()
    entries = [e for e in load_manifest(manifest_source) if str(e["id"]) not in done]
    if limit:
        entries = entries[:limit]
    writers = {s: open(out_dir / f"dataset_{s}.jsonl", "a") for s in ("train", "val")}
    failed_fh = open(out_dir / "failed_ids.jsonl", "a")
    stats = {"processed": 0, "skipped": len(done), "failed": 0, "train": 0, "val": 0}
    try:
        with ThreadPoolExecutor(max_workers=2) as ex:
            futures = {}
            def submit(i):
                if i < len(entries):
                    futures[i] = ex.submit(_fetch_entry, entries[i], retries, backoff_base)
            submit(0)
            for i, entry in enumerate(entries):
                submit(i + 1)  # 1-step lookahead: next downloads while this compiles
                try:
                    fetched = futures.pop(i).result()
                    chat = _compile_entry(entry, fetched, seed, dropout, guide)
                except Exception as exc:
                    store.mark_failed(entry["id"], f"{type(exc).__name__}: {exc}")
                    failed_fh.write(json.dumps({"id": entry["id"], "error": f"{type(exc).__name__}: {exc}"}) + "\n")
                    failed_fh.flush(); stats["failed"] += 1
                    continue
                split = split_for_id(entry["id"])
                if save_previews and chat.get("_preview_pil") is not None:
                    _write_preview(chat["_preview_pil"], out_dir / "previews" / f"{entry['id']}.jpg")
                chat.pop("_preview_pil", None)
                writers[split].write(json.dumps(chat) + "\n")
                store.mark_processed(entry["id"], split)
                stats["processed"] += 1; stats[split] += 1
                if stats["processed"] % flush_every == 0:
                    for fh in writers.values():
                        fh.flush(); os.fsync(fh.fileno())
    finally:
        for fh in writers.values():
            fh.flush(); os.fsync(fh.fileno()); fh.close()
        failed_fh.close(); store.close()
    stats["total_manifest"] = len(done) + len(entries)
    return stats


__all__ = ["run_stream", "load_manifest", "fetch_bytes", "FetchError", "CheckpointStore",
           "split_for_id", "PREVIEW_MAX"]


def main():
    ap = argparse.ArgumentParser(description="Streamed Photo-IR dataset compilation (resumable, zero raw-image retention)")
    ap.add_argument("--manifest", required=True, help="JSONL manifest path or URL")
    ap.add_argument("--out-dir", required=True, help="run dir (Drive: /content/drive/MyDrive/vyse_runs/<run>)")
    ap.add_argument("--limit", type=int, default=0, help="max NEW samples this run (0=all)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--no-save-grpo-previews", dest="save_previews", action="store_false")
    ap.add_argument("--save-grpo-previews", dest="save_previews", action="store_true", default=True)
    ap.add_argument("--flush-every", type=int, default=25)
    ap.add_argument("--retries", type=int, default=3)
    args = ap.parse_args()
    stats = run_stream(args.manifest, args.out_dir, limit=args.limit, seed=args.seed,
                       dropout=args.dropout, save_previews=args.save_previews,
                       flush_every=args.flush_every, retries=args.retries)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
