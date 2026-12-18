"""Run_05 pipeline overhaul (no torch needed): tar preview store + GRPO
reading, Drive compaction/indexing, bounded prefetch, 640px-before-ICC
decode order, batched-Eye equivalence (heuristic path), shard descriptors,
1-shard /tmp staging + commit cleanup, notebook launch env."""
import argparse
import inspect
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import training.fit_fivek_v2 as fit  # noqa: E402
from training import preview_store  # noqa: E402


def _jpeg_bytes(size=(320, 240), color=(180, 90, 60)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _write_preview(path, color=(200, 120, 80)):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48), color).save(str(path), format="JPEG", quality=92)
    return path


# ---------------------------------------------------------------- tar store + GRPO
def test_pack_and_load_tar_previews(tmp_path):
    staging = tmp_path / "staging" / "previews"
    p_in = _write_preview(staging / "img1_in.jpg")
    p_tg = _write_preview(staging / "img1_tgt.jpg", (40, 80, 200))
    tar = preview_store.pack_previews_tar([p_in, p_tg], tmp_path / "data" / "previews_000.tar")
    assert preview_store.tar_members(tar) == ["img1_in.jpg", "img1_tgt.jpg"]
    hit = preview_store.resolve_preview(tmp_path / "data", "img1")
    assert hit[0] == "tar" and hit[2] == "img1_in.jpg"
    lin = preview_store.load_preview_linear(tmp_path / "data", "img1_in.jpg")
    assert lin is not None and lin.shape == (48, 64, 3)
    with tarfile.open(tar) as tf:  # uncompressed mode "w"
        assert tf.members[0].type != tarfile.GNUTYPE_SPARSE


def test_loose_preview_still_resolves(tmp_path):
    loose = tmp_path / "data" / "previews"
    _write_preview(loose / "img2_in.jpg")
    # a tar also exists but loose must win / be found either way
    preview_store.pack_previews_tar([loose / "img2_in.jpg"], tmp_path / "data" / "previews_000.tar")
    hit = preview_store.resolve_preview(tmp_path / "data", "img2_in.jpg")
    assert hit is not None and hit[0] == "loose"


def test_grpo_loads_before_linear_from_tar(tmp_path):
    from training.train_grpo_cuda import _load_before_linear
    staging = tmp_path / "vyse_out" / "previews"
    _write_preview(staging / "img9_in.jpg")
    preview_store.pack_previews_tar([staging / "img9_in.jpg"],
                                    tmp_path / "data" / "previews_003.tar")
    lin = _load_before_linear("img9", preview_root=str(tmp_path / "data"))
    assert lin is not None and lin.shape[2] == 3
    assert _load_before_linear("does_not_exist", preview_root=str(tmp_path / "data")) is None


# ---------------------------------------------------------------- commit + cleanup
def test_commit_staged_shard_two_files_and_cleanup(tmp_path):
    staging, final = tmp_path / "vyse_out", tmp_path / "drive" / "data"
    staging.mkdir(parents=True)
    (staging / "fivek_shard_002.jsonl").write_text(
        json.dumps({"idx": 160, "id": "a", "keep": True}) + "\n"
        + json.dumps({"idx": 161, "id": "b", "dropped": "misaligned"}) + "\n")
    pv = [_write_preview(staging / "previews" / "a_in.jpg"),
          _write_preview(staging / "previews" / "a_tgt.jpg", (1, 2, 3))]
    out = preview_store.commit_staged_shard(staging, final, 2, pv, rows=80)
    assert (final / "fivek_shard_002.jsonl").exists()
    assert preview_store.tar_members(final / "previews_002.tar") == ["a_in.jpg", "a_tgt.jpg"]
    index = json.loads((final / "index.json").read_text())
    assert index["parquet_rows"] == {"2": 80}
    assert index["done_idx"] == [160, 161]
    assert out["records"] == 2
    # staging fully cleaned: zero loose files leak on local disk
    assert list(staging.rglob("*.jpg")) == []
    assert list(staging.glob("*.jsonl")) == [] and list(staging.glob("*.tar")) == []
    assert fit.done_ids(str(final)) == {160, 161}


# ---------------------------------------------------------------- compaction
def test_compaction_dedupes_and_indexes_legacy_shards(tmp_path):
    out = tmp_path / "data"
    out.mkdir()
    rec = lambda i, **kw: {"idx": i, "id": f"im{i}", **kw}  # noqa: E731
    (out / "shard_000000.jsonl").write_text("\n".join(json.dumps(r) for r in
        [rec(0, keep=True), rec(1), rec(1), rec(2, dropped="misaligned")]) + "\n")
    (out / "shard_000001.jsonl").write_text("\n".join(json.dumps(r) for r in
        [rec(2), rec(3, keep=True)]) + "\n")  # idx 2 dup across shards
    _write_preview(out / "previews" / "im0_in.jpg")
    index = fit.compact_existing_records(str(out))
    assert index["unique_idx"] == 4 and index["duplicates_removed"] == 2
    assert index["done_idx"] == [0, 1, 2, 3] and index["contiguous_next_idx"] == 4
    assert fit.done_ids(str(out)) == {0, 1, 2, 3}   # dropped idx 2 also done: never re-processed
    loaded = fit._load_shards(str(out))
    assert sorted(r["idx"] for r in loaded) == [0, 1, 2, 3]
    again = fit.compact_existing_records(str(out))  # idempotent
    assert again["duplicates_removed"] == 0 and again["unique_idx"] == 4


def test_load_shards_reads_fivek_shards(tmp_path):
    (tmp_path / "fivek_shard_007.jsonl").write_text(json.dumps({"idx": 5, "fit": {}}) + "\n")
    assert [r["idx"] for r in fit._load_shards(str(tmp_path))] == [5]


# ---------------------------------------------------------------- bounded prefetch
def test_prefetch_bounds_in_flight():
    pulled = []

    def src():
        for i in range(20):
            pulled.append(i)
            yield i

    gen = fit.prefetch(src(), lambda x: x * 2, max_in_flight=4, workers=2)
    assert next(gen) == 0
    assert len(pulled) <= 4          # never runs ahead of the consumer
    assert list(gen) == [x * 2 for x in range(1, 20)]


# ---------------------------------------------------------------- decode order
def test_decode_thumbnail_before_icc_and_float():
    big = Image.new("RGB", (1600, 1200), (120, 160, 200))
    buf = io.BytesIO(); big.save(buf, format="JPEG", quality=90)
    im = fit.decode_pil_thumbnail(buf.getvalue(), max_dim=640)
    assert max(im.size) <= 640 and im.mode == "RGB"
    src = inspect.getsource(fit.decode_pil_thumbnail)
    code = "\n".join(l for l in src.splitlines()
                    if l.strip().startswith(("im.thumbnail", "im = im.convert", "im = ImageCms.profileToProfile")))
    assert code.index("im.thumbnail") < code.index(".convert(") < code.index("profileToProfile")
    dec_src = inspect.getsource(fit.decode_srgb)
    assert "decode_pil_thumbnail" in dec_src and "asarray" in dec_src


# ---------------------------------------------------------------- early stop + batch defaults
def test_early_stop_and_batch_defaults():
    assert inspect.signature(fit.run_stage).parameters["early_stop_tol"].default == 0.001
    assert inspect.signature(fit.run_stage).parameters["min_steps"].default == 30
    assert inspect.signature(fit.fit_batch).parameters["early_stop_tol"].default == 0.001
    help_txt = fit.__dict__  # CLI defaults checked via parser source below
    main_src = (ROOT / "training" / "fit_fivek_v2.py").read_text()
    assert '"--batch", type=int, default=64' in main_src
    assert '"--eye_batch_size", type=int, default=16' in main_src


# ---------------------------------------------------------------- shard descriptors / staging
def test_fivek_spec_and_descriptors():
    descs = fit.parse_fivek_spec("c/train:0:3,c/test:0:2")
    assert [d["filename"] for d in descs] == [
        "c/train-00000-of-00003.parquet", "c/train-00001-of-00003.parquet",
        "c/train-00002-of-00003.parquet", "c/test-00000-of-00002.parquet",
        "c/test-00001-of-00002.parquet"]
    assert descs[0]["url"].endswith("/c/train-00000-of-00003.parquet")
    a = argparse.Namespace(shard_manifest=None, shard_url=["https://x/y/p.parquet,https://x/q.parquet"],
                           fivek_spec="", fivek_c_train=0, hf_repo="r",
                           parquet_path=None, row_counts="80,81")
    got = fit.shard_descriptors(a)
    assert [d["filename"] for d in got] == ["p.parquet", "q.parquet"]
    assert [d["rows"] for d in got] == [80, 81]


def test_staging_dir_for_drive_vs_local():
    drive = argparse.Namespace(staging_dir=None, out="/content/drive/MyDrive/vyse_runs/x/data")
    assert fit.staging_dir_for(drive) == "/tmp/vyse_out"
    local = argparse.Namespace(staging_dir=None, out="some/local/out")
    assert fit.staging_dir_for(local) == "some/local/out"
    explicit = argparse.Namespace(staging_dir="/tmp/custom", out="/content/drive/x")
    assert fit.staging_dir_for(explicit) == "/tmp/custom"


# ---------------------------------------------------------------- batched Eye equivalence (heuristic path)
@pytest.mark.skipif(fit._HAVE_TORCH, reason="heuristic equivalence; torch path is Colab-batched fp16")
def test_compile_batch_matches_single_heuristic():
    from vyse_eye.compiler import compile_photo_ir, compile_photo_ir_batch, encode_images_batch
    from vyse_eye.layers import neural_available
    if neural_available():
        pytest.skip("neural backends present: batch/single may differ by fp16/padding")
    rng = np.random.default_rng(0)
    imgs = [(rng.random((48, 64, 3)) * 0.8 + 0.1).astype(np.float32) for _ in range(3)]
    single = [compile_photo_ir(i).text for i in imgs]
    assert [p.text for p in compile_photo_ir_batch(imgs)] == single
    assert [p.text for p in encode_images_batch(imgs)] == single


# ---------------------------------------------------------------- parallel prefetch driver
def test_shard_driver_prefetches_ahead(tmp_path, monkeypatch):
    import threading
    import types
    started = {i: threading.Event() for i in range(4)}
    overlap = {}

    def fake_download(desc, dest_dir):
        i = int(desc["filename"].split("_")[1].split(".")[0])
        started[i].set()
        return desc["local_path"]

    def fake_process(path, pos, a, done, staging_dir, preview_dir, row_start):
        if pos == 0:  # while shard 0 "fits", shard 1 download must already run
            overlap["saw_next"] = started[1].wait(timeout=5)
        return dict(rows=2, complete=True, shortcut=True,
                    idxs=set(range(row_start, row_start + 2)), staged_path="")

    monkeypatch.setattr(fit, "download_shard_descriptor", fake_download)
    monkeypatch.setattr(fit, "process_parquet_file", fake_process)
    a = types.SimpleNamespace(out=str(tmp_path / "data"), tmp_parquet_dir=str(tmp_path / "pq"),
                              limit=0, export_sft=False, delete_downloaded_parquet=False,
                              prefetch_shards=2)
    descs = [{"filename": f"s_{i}.parquet", "local_path": f"/fake/s_{i}.parquet"} for i in range(4)]
    fit.run_shard_driver(a, descs, str(tmp_path / "data"))
    assert overlap.get("saw_next") is True
    index = json.loads((tmp_path / "data" / "index.json").read_text())
    assert index["parquet_rows"] == {str(i): 2 for i in range(4)}
    main_src = (ROOT / "training" / "fit_fivek_v2.py").read_text()
    assert '"--prefetch_shards", type=int, default=1' in main_src
    assert 'HF_HUB_DISABLE_XET' in main_src and 'ARROW_DEFAULT_MEMORY_POOL' in main_src
    assert 'release_unused' in main_src


# ---------------------------------------------------------------- launcher env order (run_05c)
def test_launcher_exports_env_before_python():
    txt = (ROOT / "training" / "launch_fit.sh").read_text()
    for var in ("MALLOC_ARENA_MAX=2", "ARROW_DEFAULT_MEMORY_POOL=system", "HF_HUB_DISABLE_XET=1"):
        assert f"export {var}" in txt
        assert txt.index(f"export {var}") < txt.index("exec python3")
    assert "hf_token" in txt  # token-file resolution before exec


# ---------------------------------------------------------------- subprocess downloader
def test_download_runs_curl_subprocess_with_token(tmp_path, monkeypatch):
    import subprocess as sp
    monkeypatch.setenv("HF_TOKEN", "tok-secret-123")
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        part = cmd[cmd.index("-o") + 1]
        Path(part).parent.mkdir(parents=True, exist_ok=True)
        Path(part).write_bytes(b"PARQUETBYTES")
        return sp.CompletedProcess(cmd, 0)

    monkeypatch.setattr(sp, "run", fake_run)
    dest = fit.download_shard_descriptor(
        {"filename": "c/train-00000-of-00044.parquet",
         "url": "https://huggingface.co/datasets/r/resolve/main/c/train-00000-of-00044.parquet",
         "repo_id": "r"}, str(tmp_path))
    assert Path(dest).read_bytes() == b"PARQUETBYTES"
    cmd = calls[0]
    assert cmd[0] == "curl" and "--retry" in cmd and "-C" in cmd
    assert any("Authorization: Bearer tok-secret-123" in c for c in cmd)


def test_download_fallback_is_isolated_subprocess(tmp_path, monkeypatch):
    import subprocess as sp
    monkeypatch.setenv("HF_TOKEN", "tok2")
    calls = []

    def fake_run(cmd, **kw):
        calls.append((cmd, kw.get("env") or {}))
        if cmd[0] == "curl":
            raise sp.CalledProcessError(22, cmd)
        # isolated python subprocess fallback: honour the env contract
        dest = Path(kw["env"]["VYSE_DL_DIR"]) / kw["env"]["VYSE_DL_FILE"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"FALLBACK")
        return sp.CompletedProcess(cmd, 0)

    monkeypatch.setattr(sp, "run", fake_run)
    dest = fit.download_shard_descriptor(
        {"filename": "c/train-00001-of-00044.parquet",
         "url": "https://huggingface.co/x", "repo_id": "r"}, str(tmp_path))
    assert Path(dest).read_bytes() == b"FALLBACK"
    assert calls[1][0][1] == "-c"  # isolated subprocess, never in-process hub
    assert calls[1][1].get("HF_HUB_DISABLE_XET") == "1"


# ---------------------------------------------------------------- preflight
def test_preflight_requires_token_for_remote(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    a = argparse.Namespace(out=str(tmp_path / "data"))
    with pytest.raises(SystemExit, match="PREFLIGHT FAIL.*HF_TOKEN"):
        fit.preflight(a, [{"filename": "c/train-00000-of-00044.parquet", "url": "https://x/y", "repo_id": "r"}], a.out)


def test_preflight_head_and_index(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "tok")
    a = argparse.Namespace(out=str(tmp_path / "data"))
    (tmp_path / "data").mkdir()
    descs = [{"filename": "c/train-00000-of-00044.parquet", "url": "https://h/first", "repo_id": "r"},
             {"filename": "c/train-00043-of-00044.parquet", "url": "https://h/last", "repo_id": "r"}]
    monkeypatch.setattr(fit, "_http_head_status", lambda url, timeout=10: 200)
    rep = fit.preflight(a, descs, a.out)
    assert rep["records"] == 0
    monkeypatch.setattr(fit, "_http_head_status", lambda url, timeout=10: 404)
    with pytest.raises(SystemExit, match="PREFLIGHT FAIL.*unreachable"):
        fit.preflight(a, descs, a.out)
    # corrupt index fails fast
    (tmp_path / "data" / "index.json").write_text("{not json")
    monkeypatch.setattr(fit, "_http_head_status", lambda url, timeout=10: 200)
    with pytest.raises(SystemExit, match="PREFLIGHT FAIL.*corrupt index"):
        fit.preflight(a, descs, a.out)
    # local-only shards need no token
    monkeypatch.delenv("HF_TOKEN")
    (tmp_path / "data" / "index.json").unlink()
    fit.preflight(a, [{"filename": "x.parquet", "local_path": "/tmp/x.parquet"}], a.out)


# ---------------------------------------------------------------- telemetry line
def test_telemetry_line_format(tmp_path, capsys):
    f1 = tmp_path / "a.parquet"; f1.write_bytes(b"x" * 2048)
    line = fit._telemetry_line(3, 80, 40.0, tmp_dirs=[str(tmp_path)])
    for frag in ("TELEMETRY shard=3", "records=80", "s/photo=0.50", "VmRSS_GB=", "arrow_MB=", "vram_GB=", "tmp_GB="):
        assert frag in line


# ---------------------------------------------------------------- full spec URL builder
def test_fivek_full_spec_first_last():
    descs = fit.parse_fivek_spec("c/train:0:44")
    assert descs[0]["filename"] == "c/train-00000-of-00044.parquet"
    assert descs[-1]["filename"] == "c/train-00043-of-00044.parquet"
    assert descs[-1]["url"].endswith("/c/train-00043-of-00044.parquet")
    small = fit.fivek_c_train_descriptors(2)
    assert [d["filename"] for d in small] == [
        "c/train-00000-of-00044.parquet", "c/train-00001-of-00044.parquet"]


# ---------------------------------------------------------------- scanner streaming (run_05c RSS root cause)
def test_parquet_rows_use_streaming_scanner_not_iter_batches():
    src = inspect.getsource(fit.iter_parquet_rows)
    assert "scanner.to_reader" in src and ".iter_batches(" not in src
    assert "use_threads=False" in src


# ---------------------------------------------------------------- bounded page reader primitives
def test_compact_reader_page_header():
    import io as _io
    # hand-encoded PageHeader: {1:type=2, 2:uncomp=100, 3:comp=50,
    #                           7:dict{1:num_values=3, 2:encoding=0}}
    data = bytes([0x15, 0x04,              # f1 type5, zigzag(2)
                  0x15, 0xC8, 0x01,        # f2 type5, zigzag(100)
                  0x15, 0x64,              # f3 type5, zigzag(50)
                  0x4C,                    # f7 struct (delta=4)
                  0x15, 0x06,              #   f1 type5, zigzag(3)
                  0x15, 0x00,              #   f2 type5, zigzag(0)
                  0x00,                    #   STOP
                  0x00])                   # STOP
    hdr = fit._read_page_header(_io.BytesIO(data))
    assert hdr == {1: 2, 2: 100, 3: 50, 7: {1: 3, 2: 0}}


def test_rle_decode_runs_and_bitpacked():
    # RLE run x3 of 1, then one bit-packed group [0,1,0,1,0,1,0,0]
    data = bytes([0x06, 0x01, 0x03, 0x0A])
    vals, _ = fit._rle_decode(data, 1, 5)
    assert vals == [1, 1, 1, 0, 1]
    # wider bit width (dict indices, bw=2): RLE run x2 of 3
    vals2, _ = fit._rle_decode(bytes([0x04, 0x03]), 2, 2)
    assert vals2 == [3, 3]


def test_decode_levels_length_prefixed():
    import struct as _st
    payload = bytes([0x04, 0x01, 0x02, 0x00, 0x02, 0x01])   # runs: 1,1,0,1
    body = _st.pack("<i", len(payload)) + payload
    levels, off = fit._decode_levels(body, 1, 4)
    assert levels == [1, 1, 0, 1] and off == 4 + len(payload)


# ---------------------------------------------------------------- V7 compaction + gate (run_05c)
def test_compact_photo_ir_text_transforms_and_idempotent():
    from vyse_eye.compiler import compact_photo_ir_text
    legacy = "\n".join([
        "Photo-IR v2 288x192 layers=heuristic",
        "Zones % (rounded) 0:1 I:2 II:3",
        "Clip shadow 1.2% highlight 0.3% (Zone X band starts L=0.91, not clipped)",
        "Oklab mean L0.500 a+0.010 b-0.020 ~5500K (a=tint, b=warmth)",
        "RegionWB skin 4500K | body - | sky 6500K | bg -",
        "Skin 3.0% (Lab on skin layer line)",
        "Key directional azimuth 90 elevation 40 confidence 0.80",
        "skin cov_placeholder",
        "subject_body cover 12.3% bbox12 (3,4)-(8,9) Lab 0.50,+0.01,-0.02 noise_x1000 12 depth 0.42",
        "Brightest B2 token 99123 | Darkest A1 token 00105 | depth separation 0.300",
        "Grid 12x12 cols A-L rows 1-12, cell LLABF: LL 00-99 lightness, A red-green 0-9 (5 neutral), B yellow-blue 0-9 (5 neutral), F texture 0-9",
        "r1 " + " ".join(["50123"] * 12),
        "r2 " + " ".join(["99123"] * 12),
    ])
    out = compact_photo_ir_text(legacy)
    lines = out.splitlines()
    assert lines[1].startswith("Zones 0:1")
    assert "Clip sh 1.2% hi 0.3%" in out and "Zone X band starts" not in out
    assert "Mean L0.500" in out and "(a=tint" not in out
    assert "Key az 90 el 40 cf 0.80" in out
    assert "cov 12.3% bb (3,4)-(8,9)" in out and "noise_x1000" not in out and "depth 0.42" not in out and " d 0.42" in out
    assert "Brightest" not in out and "cell LLABF: LL 00-99" not in out
    grid = lines[-2:]
    assert grid[0] == "50123" * 12 and " " not in grid[0]
    assert compact_photo_ir_text(out) == out  # idempotent on V7 text


def test_gate_stats_synthetic(tmp_path):
    recs = [
        {"idx": 0, "id": "a", "keep": True, "fit": {"explained": 0.9},
         "ops": [{"op": "exposure", "ev": 0.5}]},
        {"idx": 1, "id": "b", "keep": False, "fit": {"explained": 0.3},
         "ops": [{"op": "exposure", "ev": -0.1}]},
        {"idx": 2, "id": "c", "keep": True, "fit": {"explained": 0.6}, "ops": []},
    ]
    (tmp_path / "fivek_shard_000.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    g = fit.gate_stats(str(tmp_path))
    assert g["n"] == 3 and abs(g["keep_rate"] - 2 / 3) < 1e-9
    assert abs(g["explained_p50"] - 0.6) < 1e-9
    assert abs(g["mean_ev"] - 0.2) < 1e-9 and g["n_ev"] == 2
    assert fit.ev_attribution(str(tmp_path)) is None


def test_export_uses_stored_traces_and_compact_ir(tmp_path):
    legacy_ir = "Photo-IR v2 288x192 layers=heuristic\nZones % (rounded) 0:1\n" + "r1 " + " ".join(["50123"] * 12)
    rec = {"idx": 0, "id": "img1", "split": "train", "keep": True,
           "ops": [{"op": "exposure", "ev": 0.3}], "photo_ir": legacy_ir,
           "vision": "Stored vision sentence.", "critique": "Stored critique.",
           "fit": {"explained": 0.9}}
    (tmp_path / "fivek_shard_000.jsonl").write_text(json.dumps(rec) + "\n")
    counts = fit.export_sft(str(tmp_path))
    assert counts["train"] == 1
    row = json.loads((tmp_path / "dataset_train.jsonl").read_text().splitlines()[0])
    assert "Stored vision sentence." in row["messages"][2]["content"]
    assert "Stored critique." in row["messages"][2]["content"]
    assert "Zones % (rounded)" not in row["messages"][1]["content"]


# ---------------------------------------------------------------- telemetry phases (run_05d)
def test_telemetry_line_includes_phases_and_gpu(tmp_path):
    line = fit._telemetry_line(7, 80, 140.0, tmp_dirs=[str(tmp_path)],
                               phases={"dl_s": 3.0, "dec_s": 50.0, "eye_s": 5.0,
                                       "fit_s": 80.0, "commit_s": 2.0})
    for frag in ("dl_s=3.0", "dec_s=50.0", "eye_s=5.0", "fit_s=80.0", "commit_s=2.0",
                 "gpu_C=", "gpu_MHz="):
        assert frag in line
    assert fit._parse_gpu_csv("55, 1395") == (55, 1395)
    assert fit._parse_gpu_csv("garbage") == ("?", "?")


# ---------------------------------------------------------------- notebook launch env
def test_notebook_enforces_tmp_and_arena():
    txt = (ROOT / "notebooks" / "01_vyse_prepare_data.ipynb").read_text()
    assert "MALLOC_ARENA_MAX=2" in txt or 'MALLOC_ARENA_MAX"] = "2"' in txt
    assert "/tmp/vyse_parquet" in txt and "/tmp/vyse_out" in txt
    assert "--batch 64" in txt and "previews_" in txt and "fivek_shard_" in txt
