"""Schema-v2 (run_04) verification renders -> phase2_test_runs/run_04_schema_v2/.

Exercises all 8 v2 ops (exposure, oklab_wb, tone_curve+matte, hsl_shift,
grade, local grad+range, clarity_grain, vignette) on every photo in
~/Downloads/Vyse-testing at native res; Critic (banding + smudge) on the
stress render and on `vyse auto`. Inputs sha256-verified untouched.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SRC = Path("/Users/yogesh/Downloads/Vyse-testing")
RUN = ROOT / "phase2_test_runs" / "run_04_schema_v2"
RENDERS = RUN / "renders"; RENDERS.mkdir(parents=True, exist_ok=True)

from vyse_critic.physics import analyze_images  # noqa: E402
from vyse_engine.renderer import apply_ops  # noqa: E402
from vyse_eye.image_io import load_linear_float32, save_srgb_float32  # noqa: E402
from vyse_eye.oklab import linear_to_srgb  # noqa: E402
from vyse_mind.schema import EditOp  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rep_dict(rep):
    return {"penalty": round(rep.penalty, 4), "clean": rep.clean,
            "smudge": round(rep.smudge, 4), "smudge_r": round(rep.smudge_r, 4),
            "banding_count": rep.banding_count, "banding_frac": round(rep.banding_frac, 5),
            "halo_count": rep.halo_count, "skin_drift_deg": round(rep.skin_drift, 2),
            "issues": [{"kind": i.kind, "severity": round(i.severity, 3)} for i in rep.issues]}


STRESS_V2 = [
    EditOp(op="exposure", ev=0.3),
    EditOp(op="oklab_wb", delta_a=0.01, delta_b=0.02),
    EditOp(op="tone_curve", highlights=-0.2, shadows=0.2, whites=-0.1, blacks=0.05, matte=0.03),
    EditOp(op="hsl_shift", hue_center=210, delta_h=5, delta_s=0.1, delta_l=0.05),
    EditOp(op="grade", sh={"h": 205, "c": 0.03}, mid={"h": 0, "c": 0.0},
           hi={"h": 55, "c": 0.025}, bal=0.0),
    EditOp(op="local", ev=-0.7, shape={"t": "grad", "from": [0.5, 0.0], "to": [0.5, 0.45]},
           range={"lo": 0.6, "hi": 1.0}),
    EditOp(op="clarity_grain", micro_contrast=0.3, grain_sigma=0.015, grain_seed=42),
    EditOp(op="vignette", amount=-0.18, midpoint=0.65),
]

results, hashes_before = {}, {}
for path in sorted(p for p in SRC.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}):
    hashes_before[path.name] = sha(path)
    t0 = time.time()
    base = load_linear_float32(str(path))
    stress = apply_ops(base, STRESS_V2)
    stress_out = RENDERS / f"{path.stem}__stress_v2.jpg"
    save_srgb_float32(linear_to_srgb(stress), str(stress_out))
    auto_out = RENDERS / f"{path.stem}__auto.jpg"
    cli = subprocess.run([sys.executable, str(ROOT / "vyse_cli.py"), "auto", str(path), str(auto_out)],
                         capture_output=True, text=True, cwd=ROOT, timeout=600)
    auto_lin = load_linear_float32(str(auto_out)) if auto_out.exists() else None
    rec = {"secs": round(time.time() - t0, 1), "auto_rc": cli.returncode,
           "finite": bool(np.isfinite(stress).all()),
           "critic_stress_v2": rep_dict(analyze_images(base, stress)),
           "critic_auto": rep_dict(analyze_images(base, auto_lin)) if auto_lin is not None else None}
    results[path.name] = rec
    cs = rec["critic_stress_v2"]
    print(f"{path.name}: stress pen={cs['penalty']} smudge={cs['smudge']} banding={cs['banding_count']} "
          f"| auto pen={(rec['critic_auto'] or {}).get('penalty')} smudge={(rec['critic_auto'] or {}).get('smudge')}")

hashes_after = {p.name: sha(p) for p in SRC.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
out = {"inputs_sha256_unchanged": hashes_before == hashes_after, "photos": results}
(RUN / "results.json").write_text(json.dumps(out, indent=2))
print("inputs unchanged:", out["inputs_sha256_unchanged"])
