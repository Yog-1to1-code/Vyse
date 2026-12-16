"""Training-pipeline integration: .xmp -> EditPlan JSONL -> Engine round-trip,
plus CPU smoke tests for the CUDA training scripts (no GPU/downloads)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from training.build_dataset import to_chat_record
from training.parse_xmp import parse_xmp_file
from vyse_engine.renderer import apply_ops
from vyse_eye.image_io import load_linear_float32
from vyse_mind.schema import EditPlan, parse_mind_response

ROOT = Path(__file__).resolve().parents[1]

XMP = '''<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
 crs:Exposure2012="0.45" crs:Highlights2012="-35" crs:Shadows2012="30" crs:Whites2012="-10" crs:Blacks2012="5"
 crs:Temperature="5800" crs:Tint="12" crs:VignetteAmount="-18"/></rdf:RDF></x:xmpmeta>'''


def test_xmp_to_engine_roundtrip(tmp_path):
    xmp = tmp_path / "IMG_0001.xmp"; xmp.write_text(XMP)
    ops = parse_xmp_file(xmp)
    plan = EditPlan(vision="v", critique="c", edit_ops=ops)
    assert plan.edit_ops and plan.edit_ops[0].op == "exposure"
    # chat record round-trip
    rec = {"image": "IMG_0001.jpg", "intent": "[AUTO]", "edit_ops": ops, "photo_ir": "IR2 test"}
    chat = to_chat_record(rec, {}, "GUIDE")
    reparsed = parse_mind_response(chat["messages"][2]["content"])
    assert [o.op for o in reparsed.edit_ops] == [o["op"] for o in ops]
    # engine round-trip on a real array
    img = np.tile(np.linspace(0.1, 0.9, 64, np.float32)[None, :, None], (64, 1, 3))
    lin = load_linear_float32((img * 255).astype(np.uint8))
    out = apply_ops(lin, reparsed.edit_ops)
    assert np.isfinite(out).all() and out.shape == lin.shape


def test_grpo_reward_smoke_logic():
    from training.train_grpo_cuda import smoke_test
    info = smoke_test()
    assert info["smoke"] == "PASS" and info["rewards"][0] > info["rewards"][1]


def test_sft_smoke_cli():
    r = subprocess.run([sys.executable, str(ROOT / "training" / "train_sft_cuda.py"), "--smoke-test"],
                       capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-500:]
    assert '"smoke": "PASS"' in r.stdout


def test_grpo_smoke_cli():
    r = subprocess.run([sys.executable, str(ROOT / "training" / "train_grpo_cuda.py"), "--smoke-test"],
                       capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-500:]
    assert '"smoke": "PASS"' in r.stdout
