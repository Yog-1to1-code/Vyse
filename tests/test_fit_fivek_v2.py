"""fit_fivek_v2 integration (run_05): import-safety without torch, SFT export
from shards, summary diagnostics, ops_json Schema-v2 keys, torch parity CLI."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import training.fit_fivek_v2 as fit  # noqa: E402  (must import without torch)


def _write_shards(tmp_path):
    img = np.full((24, 24, 3), 0.3, np.float32)
    ir, tel = fit.photo_ir_and_telemetry(torch_placeholder(img))
    recs = [
        {"idx": 0, "id": "a/1", "split": "train", "keep": True,
         "ops": [{"op": "exposure", "ev": 0.3},
                 {"op": "tone_curve", "contrast": 0.2, "matte": 0.03}],
         "photo_ir": ir, "telemetry_in": tel, "fit": {"explained": 0.9}},
        {"idx": 1, "id": "b2", "split": "test", "keep": True,
         "ops": [{"op": "vignette", "ev": -0.4}], "photo_ir": ir,
         "telemetry_in": tel, "fit": {"explained": 0.8}},
        {"idx": 2, "id": "bad", "split": "train", "keep": False,
         "ops": [{"op": "exposure", "ev": 0.1}], "photo_ir": ir,
         "telemetry_in": tel, "fit": {"explained": 0.1}},
        {"idx": 3, "id": "invalid", "split": "train", "keep": True,
         "ops": [{"op": "local", "ev": 0.5, "shape": {"t": "cells", "cells": "D3"}}],
         "photo_ir": ir, "telemetry_in": tel, "fit": {"explained": 0.95}},
    ]
    (tmp_path / "shard_000000.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    return recs


class _FakeTensor:
    """Minimal stand-in so photo_ir_and_telemetry works without torch in this test."""
    def __init__(self, arr):
        self._arr = arr

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._arr


def torch_placeholder(arr):
    return _FakeTensor(np.asarray(arr, np.float32))


def test_module_importable_without_torch():
    assert fit._HAVE_TORCH in (True, False)  # import itself is the assertion
    assert fit.SCHEMA == "2.0"


def test_export_sft_from_shards(tmp_path):
    _write_shards(tmp_path)
    counts = fit.export_sft(str(tmp_path))
    assert counts == {"train": 1, "val": 1, "skipped_invalid": 1, "format": "v7"}
    train = [json.loads(l) for l in (tmp_path / "dataset_train.jsonl").read_text().splitlines()]
    val = [json.loads(l) for l in (tmp_path / "dataset_val.jsonl").read_text().splitlines()]
    assert len(train) == 1 and len(val) == 1
    msgs = train[0]["messages"]
    assert msgs[0]["role"] == "system" and "tone_curve" in msgs[0]["content"]
    assert "[AUTO]" in msgs[1]["content"] and "Photo-IR v2" in msgs[1]["content"]
    assert "<vision>" in msgs[2]["content"] and "<edit_ops>" in msgs[2]["content"]
    # every exported plan validates against Schema v2
    from vyse_mind.schema import parse_mind_response
    parse_mind_response(msgs[2]["content"])


def test_summary_diagnostics(tmp_path, capsys):
    _write_shards(tmp_path)
    fit.print_summary(str(tmp_path))
    out = capsys.readouterr().out
    assert "keep=" in out and "explained p10/p50/p90" in out and "mean fitted ev" in out


def test_critique_grounded_in_telemetry():
    img = np.full((32, 32, 3), 0.25, np.float32)
    tel = fit.telemetry_dict(img)
    class A(np.ndarray):
        def abs(self):
            return np.abs(self)
    z = lambda *s: np.zeros(s, np.float32).view(A)
    q = {"ev": z(1, 1), "tone": z(1, 4), "grade": z(1, 4)}
    text = fit.critique_text(tel, q, 0)
    assert f"shadow {tel['shadow_clip_pct']:.1f}%" in text
    assert f"L{tel['mean_lab'][0]:.3f}" in text
    assert "Zones %:" in text


@pytest.mark.skipif(not fit._HAVE_TORCH, reason="torch only on Colab (parity CLI)")
def test_ops_json_schema_keys():
    q = {"ev": np.array([[0.3]], np.float32), "wb": np.array([[0.01, -0.02]], np.float32),
         "tone": np.array([[0.2, 0.1, -0.1, 0.03]], np.float32),
         "sat": np.array([[0.15]], np.float32),
         "bands": np.zeros((1, 24), np.float32), "grade": np.array([[0.02, 0.01, -0.01, 0.02]], np.float32),
         "vig": np.array([[-0.4]], np.float32)}
    import torch as _t
    qt = {k: _t.tensor(v) for k, v in q.items()}
    qt["bands"][0, 15] = 10.0  # blue band h
    ops = fit.ops_json(qt, 0)
    from vyse_mind.schema import EditOp
    for o in ops:
        EditOp(**o)  # validates under Schema v2.0
    wb = next(o for o in ops if o["op"] == "oklab_wb")
    assert "delta_a" in wb and "delta_b" in wb and "da" not in wb


def test_cli_has_hf_config_default_c():
    # regression: logasja/mit-adobe-fivek requires a config name (a-e)
    r = subprocess.run([sys.executable, str(ROOT / "training" / "fit_fivek_v2.py"), "--help"],
                       capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-500:]
    assert "--hf_config" in r.stdout


@pytest.mark.skipif(not fit._HAVE_TORCH, reason="torch only on Colab (parity CLI)")
def test_parity_cli_subprocess():
    r = subprocess.run([sys.executable, str(ROOT / "training" / "fit_fivek_v2.py"), "--parity-check"],
                       capture_output=True, text=True, timeout=900, cwd=ROOT)
    assert r.returncode == 0, (r.stdout[-500:], r.stderr[-800:])
    assert "parity: PASS" in r.stdout
