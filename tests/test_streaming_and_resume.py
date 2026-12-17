"""Streamed compilation + checkpoint resume, tested against a LOCAL mock HTTP
server (no external network, no model downloads, no torch)."""
import io
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from training.stream_dataset import run_stream
from training.train_grpo_cuda import disk_preflight
from training.train_sft_cuda import find_latest_checkpoint, resolve_resume
from vyse_eye.grid_encoder import parse_token_grid
from vyse_mind.schema import parse_mind_response

ROOT = Path(__file__).resolve().parents[1]
OPS = [{"op": "exposure", "ev": 0.2}, {"op": "tone_curve", "shadows": 0.15}]
XMP = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
       '<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:Exposure2012="0.3"/>'
       '</rdf:RDF></x:xmpmeta>')


def _png_bytes(seed: int) -> bytes:
    # smooth gradient (deterministic per seed) — LL values must land mid-range,
    # which catches uint8-vs-float Photo-IR input bugs
    yy, xx = np.mgrid[0:96, 0:96]
    arr = np.stack([(xx * 2 + seed * 7) % 256, (yy * 2 + seed * 3) % 256,
                    ((xx + yy) + seed * 5) % 256], axis=-1).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


class _Server:
    def __init__(self, routes: dict):
        self.routes = routes
        self.hits: dict[str, int] = {}
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                outer.hits[self.path] = outer.hits.get(self.path, 0) + 1
                body = outer.routes.get(self.path)
                if body is None:
                    self.send_response(404); self.end_headers(); return
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start(); return self

    def __exit__(self, *a):
        self.httpd.shutdown()

    def url(self, path):
        return f"http://127.0.0.1:{self.port}{path}"


def _setup(tmp_path, n_ok=5):
    routes, entries = {}, []
    for i in range(n_ok):
        sid = f"img{i}"
        routes[f"/img/{sid}.png"] = _png_bytes(i)
        e = {"id": sid, "image_url": f"http://127.0.0.1:PORT/img/{sid}.png", "edit_ops": OPS}
        if i == 0:
            e = {"id": sid, "image_url": f"http://127.0.0.1:PORT/img/{sid}.png", "xmp": XMP}
        entries.append(e)
    entries.append({"id": "bad1", "image_url": "http://127.0.0.1:PORT/img/missing.png", "edit_ops": OPS})
    return routes, entries


def _write_manifest(tmp_path, entries, port):
    lines = []
    for e in entries:
        e2 = dict(e)
        e2["image_url"] = e2["image_url"].replace("PORT", str(port))
        lines.append(json.dumps(e2))
    mp = tmp_path / "manifest.jsonl"
    mp.write_text("\n".join(lines))
    return str(mp)


def _load_rows(out_dir):
    rows = []
    for name in ("dataset_train.jsonl", "dataset_val.jsonl"):
        p = Path(out_dir) / name
        if p.exists():
            rows += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return rows


def test_streamed_compilation_zero_raw_files(tmp_path):
    routes, entries = _setup(tmp_path, n_ok=5)
    with _Server(routes) as srv:
        manifest = _write_manifest(tmp_path, entries, srv.port)
        out = tmp_path / "run"
        stats = run_stream(manifest, out, save_previews=False, backoff_base=0.01)
    assert stats["processed"] == 5 and stats["failed"] == 1
    rows = _load_rows(out)
    assert len(rows) == 5
    for r in rows:
        plan = parse_mind_response(r["messages"][2]["content"])
        assert plan.edit_ops
        grid_text = "\n".join(r["messages"][1]["content"].splitlines()[-12:])
        grid = parse_token_grid(grid_text)
        assert grid.shape == (12, 12, 4)
        assert 5 < float(np.median(grid[..., 0])) < 95  # not saturated garbage
    # ZERO raw image bytes retained anywhere in the output tree
    leftovers = [p for p in out.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".dng", ".raw"}]
    assert leftovers == []
    failed = [json.loads(l) for l in (out / "failed_ids.jsonl").read_text().splitlines() if l.strip()]
    assert [f["id"] for f in failed] == ["bad1"]


def test_resume_skips_processed_zero_duplicates(tmp_path):
    routes, entries = _setup(tmp_path, n_ok=5)
    with _Server(routes) as srv:
        manifest = _write_manifest(tmp_path, entries, srv.port)
        out = tmp_path / "run"
        run_stream(manifest, out, limit=2, save_previews=True, backoff_base=0.01)
        first_ids = {r["image"] for r in _load_rows(out)}
        assert len(first_ids) == 2
        srv.hits.clear()
        stats2 = run_stream(manifest, out, save_previews=True, backoff_base=0.01)
        # already-processed ids were NOT re-fetched
        for sid in first_ids:
            assert f"/img/{sid}.png" not in srv.hits
    rows = _load_rows(out)
    ids = [r["image"] for r in rows]
    assert len(ids) == len(set(ids)) == 5  # zero duplicates, all completed
    assert stats2["skipped"] == 2
    previews = list((out / "previews").glob("*.jpg"))
    assert len(previews) == 5
    for p in previews:  # compact previews only, <=512px
        with Image.open(p) as im:
            assert max(im.size) <= 512


def test_checkpoint_detection_and_fresh(tmp_path):
    (tmp_path / "checkpoint-50").mkdir()
    (tmp_path / "checkpoint-200").mkdir()
    (tmp_path / "checkpoint-abc").mkdir()
    latest = find_latest_checkpoint(tmp_path)
    assert latest is not None and latest.name == "checkpoint-200"
    assert resolve_resume(tmp_path)["resume_from_checkpoint"] == str(latest)
    assert resolve_resume(tmp_path, fresh=True)["resume_from_checkpoint"] is None
    assert find_latest_checkpoint(tmp_path / "nope") is None


def test_grpo_disk_preflight(tmp_path):
    info = disk_preflight(tmp_path)
    assert info["free_gb"] > 0 and isinstance(info["warn_below_2gb"], bool)


@pytest.mark.parametrize("script,extra", [
    ("train_sft_cuda.py", ["--init-adapter", "/tmp/fake_adapter", "--fresh"]),
    ("train_grpo_cuda.py", ["--init-adapter", "/tmp/fake_adapter"]),
])
def test_smoke_cli_with_resume_flags(script, extra):
    r = subprocess.run([sys.executable, str(ROOT / "training" / script), "--smoke-test", *extra],
                       capture_output=True, text=True, timeout=180, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-800:]
    assert '"smoke": "PASS"' in r.stdout
    assert "fake_adapter" in r.stdout
