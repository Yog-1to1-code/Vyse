"""Preview storage on Google Drive: loose JPEGs OR one .tar per FiveK parquet shard.

Drive FUSE hates hundreds of tiny files (slow metadata ops, fragile writes).
The FiveK fitter therefore stages previews on fast local disk
(/tmp/vyse_out/previews/) and commits exactly two files per parquet shard to
Drive: ``fivek_shard_<parquet_idx>.jsonl`` + ``previews_<parquet_idx>.tar``
(uncompressed tar — JPEGs are already compressed). Legacy pilot runs kept
loose ``previews/<id>_in.jpg`` / ``<id>_tgt.jpg`` files; readers here accept
both layouts transparently so GRPO never needs to know which era a preview
came from.

Public API:
  pack_previews_tar(preview_paths, tar_path)      local staging dir -> .tar (atomic)
  tar_members(tar_path) -> [names]
  resolve_preview(root, name) -> ("loose", Path) | ("tar", tar_path, member) | None
  load_preview_bytes(root, name) -> bytes | None
  load_preview_linear(root, name) -> linear-sRGB float32 HxWx3 | None  (GRPO)
  preview_search_dirs(root, hint_path=None) -> [Path, ...]
"""
from __future__ import annotations

import io
import json
import os
import tarfile
from pathlib import Path

_TAR_INDEX_CACHE: dict[str, list[str]] = {}


def _atomic_replace(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".tmp{os.getpid()}")
    tmp.write_bytes(Path(src).read_bytes())
    os.replace(tmp, dst)


def pack_previews_tar(preview_paths, tar_path) -> Path:
    """Bundle preview JPEGs into a single uncompressed tar at ``tar_path``.

    Written to a sibling temp file then atomically replaced, so a killed
    process never leaves a half tar at the final path. Member names are the
    bare basenames (``<id>_in.jpg``) regardless of staging depth.
    """
    tar_path = Path(tar_path)
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tar_path.with_name(tar_path.name + f".tmp{os.getpid()}")
    seen: set[str] = set()
    with tarfile.open(tmp, "w") as tf:
        for p in sorted({str(x) for x in preview_paths}):
            pth = Path(p)
            if not pth.exists() or pth.name in seen:
                continue
            seen.add(pth.name)
            tf.add(str(pth), arcname=pth.name)
    os.replace(tmp, tar_path)
    _TAR_INDEX_CACHE.pop(str(tar_path), None)
    return tar_path


def tar_members(tar_path) -> list[str]:
    key = str(Path(tar_path))
    if key not in _TAR_INDEX_CACHE:
        with tarfile.open(key, "r") as tf:
            _TAR_INDEX_CACHE[key] = [m.name for m in tf.getmembers() if m.isfile()]
    return list(_TAR_INDEX_CACHE[key])


def preview_search_dirs(root=None, hint_path=None) -> list[Path]:
    """Directories that may hold loose previews or previews_*.tar archives."""
    dirs: list[Path] = []
    def _add(p):
        if p:
            pp = Path(p)
            if pp not in dirs:
                dirs.append(pp)
    if hint_path:
        hp = Path(hint_path)
        _add(hp if hp.is_dir() else hp.parent)
        _add(hp.parent / "previews")
    env_root = os.environ.get("VYSE_PREVIEW_ROOT")
    _add(env_root)
    if env_root:
        _add(Path(env_root) / "previews")
    _add(root)
    if root:
        _add(Path(root) / "previews")
    _add(Path.cwd() / "data" / "previews")
    _add(Path.cwd() / "data")
    return dirs


def _candidate_names(name) -> list[str]:
    base = Path(str(name)).name
    out = [base]
    if base.endswith("_in.jpg") or base.endswith("_tgt.jpg"):
        out.append(base)
    elif base.endswith(".jpg"):
        stem = base[:-4]
        out += [f"{stem}_in.jpg", base]
    else:
        out += [f"{base}_in.jpg", f"{base}.jpg"]
    # dedupe, order preserved
    seen, uniq = set(), []
    for n in out:
        if n not in seen:
            seen.add(n); uniq.append(n)
    return uniq


def resolve_preview(root=None, name=None, hint_path=None):
    """Find a preview by stem/name in loose dirs or tar archives.

    Returns ("loose", Path) or ("tar", tar_path, member_name) or None.
    ``name`` may be a bare id, ``<id>_in.jpg``, or a stale loose path whose
    file no longer exists (tar era) — the basename is what matters.
    """
    if name is None:
        return None
    # exact existing path wins
    p = Path(str(name))
    if p.exists() and p.is_file():
        return ("loose", p)
    names = _candidate_names(name)
    dirs = preview_search_dirs(root, hint_path=hint_path or name)
    for d in dirs:                      # pass 1: loose previews anywhere win
        for n in names:
            cand = d / n
            if cand.exists():
                return ("loose", cand)
    for d in dirs:                      # pass 2: tar members
        for tar in sorted(d.glob("previews_*.tar")) + sorted(d.glob("previews*.tar")):
            try:
                members = tar_members(tar)
            except Exception:
                continue
            for n in names:
                if n in members:
                    return ("tar", tar, n)
    return None


def load_preview_bytes(root=None, name=None, hint_path=None) -> bytes | None:
    hit = resolve_preview(root, name, hint_path=hint_path)
    if hit is None:
        return None
    if hit[0] == "loose":
        return Path(hit[1]).read_bytes()
    _, tar, member = hit
    with tarfile.open(tar, "r") as tf:
        f = tf.extractfile(member)
        return f.read() if f is not None else None


def load_preview_linear(root=None, name=None, hint_path=None):
    """Preview JPEG (loose or tarred) -> linear sRGB float32 HxWx3, or None."""
    raw = load_preview_bytes(root, name, hint_path=hint_path)
    if raw is None:
        return None
    from PIL import Image
    from vyse_eye.image_io import load_linear_float32
    with Image.open(io.BytesIO(raw)) as im:
        pil = im.convert("RGB").copy()
    return load_linear_float32(pil)


def commit_staged_shard(staging_dir, final_out, shard_pos: int, preview_paths,
                        rows: int | None = None) -> dict:
    """Atomically commit one staged parquet shard to Drive: exactly 2 files.

    staging_dir/fivek_shard_<pos>.jsonl  -> final_out/fivek_shard_<pos>.jsonl
    preview_paths (local JPEGs)          -> final_out/previews_<pos>.tar
    Also refreshes final_out/index.json (parquet row counts + record counts)
    so a later restart can skip fully-done parquet shards WITHOUT
    re-downloading them. Staged files are removed after a verified commit.
    """
    staging_dir, final_out = Path(staging_dir), Path(final_out)
    final_out.mkdir(parents=True, exist_ok=True)
    shard_name = f"fivek_shard_{shard_pos:03d}.jsonl"
    src_jsonl = staging_dir / shard_name
    if not src_jsonl.exists():
        raise FileNotFoundError(f"staged shard missing: {src_jsonl}")
    tar_name = f"previews_{shard_pos:03d}.tar"
    staged_tar = staging_dir / tar_name
    pack_previews_tar(preview_paths, staged_tar)
    # verify tar before touching Drive
    members = tar_members(staged_tar)
    _atomic_replace(src_jsonl, final_out / shard_name)
    _atomic_replace(staged_tar, final_out / tar_name)
    # refresh index (single small Drive write per parquet shard)
    staged_recs = []
    for line in open(src_jsonl):
        if line.strip():
            try:
                staged_recs.append(json.loads(line))
            except Exception:
                pass
    n_recs = len(staged_recs)
    idx_path = final_out / "index.json"
    index = {}
    if idx_path.exists():
        try:
            index = json.loads(idx_path.read_text())
        except Exception:
            index = {}
    done_idx = set(index.get("done_idx") or [])
    done_idx.update(r["idx"] for r in staged_recs if isinstance(r.get("idx"), int))
    index["done_idx"] = sorted(done_idx)
    prow = dict(index.get("parquet_rows") or {})
    if rows is not None:
        prow[str(shard_pos)] = int(rows)
    index["parquet_rows"] = prow
    index["commits"] = dict(index.get("commits") or {})
    index["commits"][str(shard_pos)] = {"shard": shard_name, "tar": tar_name,
                                        "members": len(members), "records": n_recs}
    tmp = idx_path.with_name(idx_path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(index, indent=1, sort_keys=True))
    os.replace(tmp, idx_path)
    # cleanup staging (local disk only — fast, unlike Drive deletes)
    for p in list(preview_paths):
        try:
            Path(p).unlink()
        except OSError:
            pass
    for p in (src_jsonl, staged_tar):
        try:
            p.unlink()
        except OSError:
            pass
    return {"shard_pos": shard_pos, "records": n_recs, "tar_members": len(members),
            "parquet_rows": prow}


def record_parquet_rows(final_out, shard_pos: int, rows: int) -> dict:
    """Persist a parquet shard's row count in index.json (single small
    write) so restarts can skip fully-done shards without re-downloading."""
    final_out = Path(final_out)
    final_out.mkdir(parents=True, exist_ok=True)
    idx_path = final_out / "index.json"
    index = {}
    if idx_path.exists():
        try:
            index = json.loads(idx_path.read_text())
        except Exception:
            index = {}
    prow = dict(index.get("parquet_rows") or {})
    prow[str(shard_pos)] = int(rows)
    index["parquet_rows"] = prow
    tmp = idx_path.with_name(idx_path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(index, indent=1, sort_keys=True))
    os.replace(tmp, idx_path)
    return index


__all__ = ["pack_previews_tar", "tar_members", "resolve_preview", "load_preview_bytes",
           "load_preview_linear", "preview_search_dirs", "commit_staged_shard",
           "record_parquet_rows"]
