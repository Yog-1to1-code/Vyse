"""Phase-3 fix verification renders -> phase2_test_runs/run_03_fixes/.

For every photo in ~/Downloads/Vyse-testing: `vyse auto` + all-7 stress at
native res with the fixed engine, Critic (incl. smooth-region banding) on
both. Portrait additionally gets old-defect simulations (hard rect box,
posterised banding) scored by the new Critic for before/after comparison.
Inputs are sha256-verified untouched. run_01/run_02 are never written.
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
RUN = ROOT / "phase2_test_runs" / "run_03_fixes"
RENDERS = RUN / "renders"; RENDERS.mkdir(parents=True, exist_ok=True)

from vyse_critic.physics import analyze_images  # noqa: E402
from vyse_engine.masks import cell_rect_mask  # noqa: E402
from vyse_engine.renderer import apply_ops  # noqa: E402
from vyse_eye.grid_encoder import cell_ref  # noqa: E402
from vyse_eye.image_io import downscale_area, load_linear_float32, save_srgb_float32  # noqa: E402
from vyse_eye.oklab import linear_srgb_to_oklab, linear_to_srgb  # noqa: E402
from vyse_mind.schema import EditOp  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def brightest_cell_ref(lin) -> str:
    small = linear_srgb_to_oklab(downscale_area(lin, 512))
    h, w = small.shape[:2]
    L = small[..., 0].reshape(12, h // 12, 12, w // 12).mean(axis=(1, 3)) if h % 12 == 0 and w % 12 == 0 else None
    if L is None:  # generic cell means
        L = np.zeros((12, 12))
        for r in range(12):
            for c in range(12):
                L[r, c] = small[int(r * h / 12):int((r + 1) * h / 12), int(c * w / 12):int((c + 1) * w / 12), 0].mean()
    r, c = np.unravel_index(int(np.argmax(L)), L.shape)
    return cell_ref(int(r), int(c))


def rep_dict(rep):
    return {"penalty": round(rep.penalty, 4), "clean": rep.clean,
            "banding_count": rep.banding_count, "banding_frac": round(rep.banding_frac, 5),
            "smooth_grad_before": round(rep.banding_grad_before, 5),
            "smooth_grad_after": round(rep.banding_grad_after, 5),
            "halo_count": rep.halo_count, "skin_drift_deg": round(rep.skin_drift, 2),
            "clip_hi_pct": round(rep.highlight_clip_delta_pct, 3),
            "clip_sh_pct": round(rep.shadow_clip_delta_pct, 3),
            "issues": [{"kind": i.kind, "severity": round(i.severity, 3), "detail": i.detail} for i in rep.issues]}


results = {}
hashes_before = {}
for path in sorted(p for p in SRC.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}):
    hashes_before[path.name] = sha(path)
    stem = path.stem
    t0 = time.time()
    base = load_linear_float32(str(path))
    cell = brightest_cell_ref(base)
    stress_ops = [
        EditOp(op="exposure", ev=0.3),
        EditOp(op="tone_curve", highlights=-0.2, shadows=0.2, whites=-0.1, blacks=0.05),
        EditOp(op="oklab_wb", delta_a=0.01, delta_b=0.02),
        EditOp(op="hsl_shift", hue_center=210, delta_h=5, delta_s=0.1, delta_l=0.05),
        EditOp(op="local_dodge_burn", scope=f"cell_{cell}", ev=-0.8, feather_px=45),
        EditOp(op="clarity_grain", micro_contrast=0.3, grain_sigma=0.015, grain_seed=42),
        EditOp(op="vignette", amount=-0.18, midpoint=0.65),
    ]
    stress = apply_ops(base, stress_ops)
    stress_out = RENDERS / f"{stem}__stress.jpg"
    save_srgb_float32(linear_to_srgb(stress), str(stress_out))
    auto_out = RENDERS / f"{stem}__auto.jpg"
    cli = subprocess.run([sys.executable, str(ROOT / "vyse_cli.py"), "auto", str(path), str(auto_out)],
                         capture_output=True, text=True, cwd=ROOT, timeout=600)
    auto_lin = load_linear_float32(str(auto_out)) if auto_out.exists() else None
    rec = {"brightest_cell": cell, "secs": round(time.time() - t0, 1),
           "auto_cli_rc": cli.returncode, "auto_stdout_tail": cli.stdout.strip().splitlines()[-4:],
           "critic_stress": rep_dict(analyze_images(base, stress)),
           "critic_auto": rep_dict(analyze_images(base, auto_lin)) if auto_lin is not None else None,
           "stress_linear_outside_01_frac": round(float(((stress < 0) | (stress > 1)).any(-1).mean()), 5)}
    results[path.name] = rec
    print(f"{path.name}: cell={cell} stress_penalty={rec['critic_stress']['penalty']} "
          f"auto_penalty={(rec['critic_auto'] or {}).get('penalty')} banding_stress={rec['critic_stress']['banding_count']}")

# --- portrait old-defect simulations (preview res, for Critic before/after) --
p_path = next(p for p in SRC.iterdir() if "120359121" in p.name)
base_p = downscale_area(load_linear_float32(str(p_path)), 1024)
box_mask = cell_rect_mask(base_p.shape, 2, 3, 4, 6)
old_box = (base_p * (1.0 + box_mask[..., None] * (2.0 ** -0.8 - 1.0))).astype(np.float32)
gam = linear_to_srgb(base_p * np.float32(2.0 ** 0.3))
banded_gam = (np.round(np.clip(gam, 0, 1) * 12) / 12).astype(np.float32)
from vyse_eye.oklab import srgb_to_linear  # noqa: E402
sim = {"old_hard_box": rep_dict(analyze_images(base_p, old_box)),
       "old_banding_step": rep_dict(analyze_images(base_p, srgb_to_linear(banded_gam)))}
results["_portrait_old_defect_simulations_preview1024"] = sim

hashes_after = {p.name: sha(p) for p in SRC.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
out = {"inputs_sha256_unchanged": hashes_before == hashes_after, "photos": results}
(RUN / "results.json").write_text(json.dumps(out, indent=2))
print("inputs unchanged:", out["inputs_sha256_unchanged"])
print("wrote", RUN / "results.json")
