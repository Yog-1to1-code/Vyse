"""Vyse-Mind v9 prep diagnostic (CPU-only, zero GPU).

1. Bound pile-up histogram over 3,747 train rows (flag >10% pinned at a bound)
2. Unified rescore: Identity / Vyse-Prior(HistGB) / LoRA-1 / Oracle on BOTH
   dE vs Expert-C _tgt preview and dE vs oracle-ops render; harm rate
   (% worse than identity) overall + by identity-dE buckets.
3. lambda-shrinkage sweep over LoRA-1 preds_val425.json (re-rendered).
4. 5-fold OOF HistGB predictions on train (+ full-fit on val) ->
   <data_dir>/prior_oof.jsonl (zero in-fold leakage for v9 residual training).
5. Qwen3-VL-2B-Instruct AutoProcessor probe (patch/merge, visual tokens).

Usage (Colab CPU):
  python scripts/audit_v9_prep.py --data-dir <.../vyse_base_v2/data> \
      --adapter-dir <.../vyse_base_v2/lora1_1p7b_v8>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

PARAM_BOUNDS = {
    "exposure.ev": (-3.0, 3.0),
    "oklab_wb.delta_a": (-0.3, 0.3),
    "oklab_wb.delta_b": (-0.3, 0.3),
    "tone_curve.contrast": (-0.6, 0.6),
    "tone_curve.shadows": (-0.3, 0.3),
    "tone_curve.highlights": (-0.3, 0.3),
    "tone_curve.matte": (0.0, 0.08),
    "hsl_shift.all.s": (-1.0, 1.0),
    "grade.sh.c": (0.0, 0.08),
    "grade.hi.c": (0.0, 0.08),
    "vignette.ev": (-3.0, 1.0),
}
BUCKETS = [(0, 6), (6, 9), (9, 12), (12, float("inf"))]
PREVIEW_PX = 256


def _get_param(op_dict, dotted):
    op, field = dotted.split(".", 1)
    if field == "all.s":
        o = next((o for o in op_dict if o.get("op") == "hsl_shift"), None)
        b = next((b for b in (o or {}).get("bands") or [] if b.get("band") == "all"), None)
        return float(b.get("s", 0.0)) if b else 0.0
    if field in ("sh.c", "hi.c"):
        part, _ = field.split(".")
        o = next((o for o in op_dict if o.get("op") == "grade"), None)
        p = (o or {}).get(part) or {}
        return float(p.get("c", 0.0))
    o = next((o for o in op_dict if o.get("op") == op), None)
    return float(o.get(field, 0.0)) if o else 0.0


def bound_histogram(records) -> dict:
    """Per-param percentiles over NON-ZERO rows + % pinned at each bound."""
    out = {}
    for dotted, (lo, hi) in PARAM_BOUNDS.items():
        vals = np.array([_get_param(r.get("edit_ops") or [], dotted) for r in records], float)
        nz = vals[vals != 0.0]
        if len(nz) == 0:
            out[dotted] = {"n_nonzero": 0}
            continue
        out[dotted] = {
            "n_nonzero": int(len(nz)),
            "min": round(float(nz.min()), 4), "p5": round(float(np.percentile(nz, 5)), 4),
            "p50": round(float(np.percentile(nz, 50)), 4), "p95": round(float(np.percentile(nz, 95)), 4),
            "max": round(float(nz.max()), 4),
            "pct_at_lower": round(100.0 * float(np.mean(np.abs(nz - lo) < 1e-9)), 2),
            "pct_at_upper": round(100.0 * float(np.mean(np.abs(nz - hi) < 1e-9)), 2),
            "lo": lo, "hi": hi,
            "flag_gt10pct": bool(np.mean(np.abs(nz - lo) < 1e-9) > 0.10 or np.mean(np.abs(nz - hi) < 1e-9) > 0.10),
        }
    return out


def scale_ops(ops, lam: float) -> list[dict]:
    """Shrink continuous edit params toward identity by lambda (spatial
    shape/range coords and grain_seed untouched; hues untouched)."""
    from vyse_mind.schema import EditOp, ops_to_v8
    scaled = []
    for o in ops or []:
        d = dict(o)
        op = d.get("op")
        if op in ("exposure", "vignette", "local"):
            d["ev"] = float(d.get("ev", 0.0)) * lam
        elif op == "oklab_wb":
            for k in ("delta_a", "delta_b"):
                d[k] = float(d.get(k, 0.0)) * lam
        elif op == "tone_curve":
            for k in ("contrast", "shadows", "highlights", "matte"):
                if k in d:
                    d[k] = float(d[k]) * lam
        elif op == "hsl_shift":
            d["bands"] = [{"band": b.get("band"), "h": float(b.get("h", 0.0)) * lam,
                           "s": float(b.get("s", 0.0)) * lam, "l": float(b.get("l", 0.0)) * lam}
                          for b in (d.get("bands") or [])]
        elif op == "grade":
            d["bal"] = float(d.get("bal", 0.0)) * lam
            for k in ("sh", "mid", "hi"):
                if d.get(k):
                    p = dict(d[k]); p["c"] = float(p.get("c", 0.0)) * lam; d[k] = p
        elif op == "clarity_grain":
            for k in ("micro_contrast", "grain_sigma"):
                if k in d:
                    d[k] = float(d[k]) * lam
        scaled.append(d)
    valid = []
    for d in scaled:
        try:
            valid.append(EditOp(**d).model_dump(by_alias=True, exclude_none=True))
        except Exception:
            pass
    return ops_to_v8(valid)


def harm_stats(cand_dists, identity_dists) -> dict:
    cand = np.asarray(cand_dists, float); base = np.asarray(identity_dists, float)
    out = {"pct_worse_than_identity": round(100.0 * float(np.mean(cand > base)), 2)}
    for lo, hi in BUCKETS:
        m = (base >= lo) & (base < hi)
        label = f"{lo:g}-{hi:g}" if hi != float("inf") else f"{lo:g}+"
        out[label] = {"n": int(m.sum()),
                      "pct_worse": round(100.0 * float(np.mean(cand[m] > base[m])), 2) if m.sum() else None}
    return out


def kfold_indices(n: int, k: int = 5, seed: int = 42):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, k)
    for i in range(k):
        test = folds[i]
        train = np.concatenate([folds[j] for j in range(k) if j != i])
        yield train, test


def vl_processor_probe() -> dict:
    """Qwen3-VL-2B processor: patch size, merge factor, visual tokens for
    384x256 and 256x384 dummy previews (CPU only, no weights download paths
    beyond the processor config/tokenizer files)."""
    from transformers import AutoProcessor
    from PIL import Image
    proc = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-2B-Instruct")
    ip = proc.image_processor
    patch = int(getattr(ip, "patch_size", 0) or 0)
    merge = int(getattr(ip, "merge_size", 0) or 0)
    out = {"patch_size": patch, "merge_size": merge,
           "transformers_version": __import__("transformers").__version__}
    for w, h in [(384, 256), (256, 384)]:
        img = Image.new("RGB", (w, h), (128, 128, 128))
        res = proc.image_processor(images=img, return_tensors="pt")
        thw = res.get("image_grid_thw")
        if thw is not None:
            t, gh, gw = [int(x) for x in thw[0].tolist()]
            tokens = t * gh * gw // (merge * merge) if merge else t * gh * gw
            out[f"{w}x{h}"] = {"grid_thw": [t, gh, gw], "visual_tokens": int(tokens)}
        else:
            pv = res.get("pixel_values")
            out[f"{w}x{h}"] = {"pixel_values_shape": list(pv.shape) if pv is not None else None}
    return out


def run(data_dir: str, adapter_dir: str) -> dict:
    from training.eval_baselines import (
        fit_regressor, numeric_features, regressor_ops, regressor_predict, targets_matrix,
    )
    from training.eval_gate import load_target_linear, mean_oklab_dist
    from training.preview_store import load_preview_linear
    from vyse_engine.renderer import apply_ops
    from vyse_eye.image_io import downscale_area
    from vyse_mind.schema import EditOp

    data_dir = Path(data_dir); adapter_dir = Path(adapter_dir)
    train = [json.loads(l) for l in (data_dir / "dataset_train_v8.jsonl").read_text().splitlines() if l.strip()]
    val = [json.loads(l) for l in (data_dir / "dataset_val_v8.jsonl").read_text().splitlines() if l.strip()]
    report = {"bound_histogram_train": bound_histogram(train)}

    # --- 4. OOF HistGB (before rescore so val uses full-fit model) ---
    Xtr = np.array([numeric_features(r["messages"][1]["content"]) for r in train])
    Ytr = targets_matrix(train)
    oof = np.zeros_like(Ytr)
    for tr_idx, te_idx in kfold_indices(len(train)):
        fitted = fit_regressor(Xtr[tr_idx], Ytr[tr_idx])
        oof[te_idx] = regressor_predict(fitted, Xtr[te_idx])
    full = fit_regressor(Xtr, Ytr)
    Xv = np.array([numeric_features(r["messages"][1]["content"]) for r in val])
    val_pred = regressor_predict(full, Xv)
    oof_path = data_dir / "prior_oof.jsonl"
    with open(oof_path, "w") as fh:
        for r, p in zip(train, oof):
            fh.write(json.dumps({"image": r.get("image"), "split": "train",
                                 "ops": regressor_ops(p)}) + "\n")
        for r, p in zip(val, val_pred):
            fh.write(json.dumps({"image": r.get("image"), "split": "val",
                                 "ops": regressor_ops(p)}) + "\n")
    report["prior_oof"] = {"path": str(oof_path), "regressor": full[0], "n_train": len(train), "n_val": len(val)}
    hist_by_image = {r.get("image"): regressor_ops(p) for r, p in zip(val, val_pred)}

    # --- 2/3. unified rescore + lambda sweep (vs _tgt and vs oracle render) ---
    preds = {p["image"]: p["ops"] for p in json.loads((adapter_dir / "preds_val425.json").read_text())}
    cands = ["identity", "histgb_prior", "lora1", "oracle"]
    dists_tgt = {c: [] for c in cands}
    dists_orc = {c: [] for c in cands}
    lam_dists = {lam: [] for lam in (0.5, 0.7, 0.85, 1.0)}
    ident_tgt = []
    for r in val:
        before = load_preview_linear(str(data_dir), r.get("image"))
        if before is None:
            continue
        before = downscale_area(np.asarray(before, np.float32), PREVIEW_PX)
        tgt = load_target_linear(str(data_dir), r.get("image"))
        oracle_ops = r.get("edit_ops") or []
        oracle_render = apply_ops(before, oracle_ops)
        if tgt is None:
            tgt = oracle_render
        else:
            tgt = downscale_area(np.asarray(tgt, np.float32), PREVIEW_PX)
        renders = {
            "identity": before,
            "histgb_prior": apply_ops(before, hist_by_image.get(r.get("image")) or []),
            "lora1": apply_ops(before, preds.get(r.get("image")) or []),
            "oracle": oracle_render,
        }
        for c, img in renders.items():
            dists_tgt[c].append(mean_oklab_dist(img, tgt) * 100.0)
            dists_orc[c].append(mean_oklab_dist(img, oracle_render) * 100.0)
        ident_tgt.append(dists_tgt["identity"][-1])
        for lam in lam_dists:
            img = apply_ops(before, scale_ops(preds.get(r.get("image")) or [], lam))
            lam_dists[lam].append(mean_oklab_dist(img, tgt) * 100.0)
    def _stats(vals):
        v = np.asarray(vals, float)
        return {"mean_dE": round(float(v.mean()), 4), "median_dE": round(float(np.median(v)), 4),
                "n": len(v)}
    report["n_val_rendered"] = len(ident_tgt)
    report["rescore_vs_tgt"] = {c: {**_stats(dists_tgt[c]),
                                    **harm_stats(dists_tgt[c], dists_tgt["identity"])} for c in cands}
    report["rescore_vs_oracle_render"] = {c: {**_stats(dists_orc[c]),
                                              **harm_stats(dists_orc[c], dists_orc["identity"])} for c in cands}
    report["lambda_sweep_vs_tgt"] = {
        str(lam): {**_stats(v), **harm_stats(v, ident_tgt)} for lam, v in lam_dists.items()}
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--skip-vl", action="store_true", help="skip Qwen3-VL processor probe")
    args = ap.parse_args()
    report = run(args.data_dir, args.adapter_dir)
    if not args.skip_vl:
        try:
            report["vl_processor"] = vl_processor_probe()
        except Exception as exc:
            report["vl_processor"] = {"error": f"{type(exc).__name__}: {exc}"}
    out = Path(args.data_dir) / "audit_v9_prep.json"
    out.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
