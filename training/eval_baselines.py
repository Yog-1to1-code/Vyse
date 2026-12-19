"""Baseline ladder + op-frequency audit for LoRA-1 (token-surgery planning).

Renders candidate plans through vyse_engine on val previews and compares
against the Expert C target preview (<id>_tgt.jpg in previews_*.tar):
  identity          no ops
  median            constant per-field median of train fitted ops
  ridge             numeric Photo-IR features -> global scalar op params
                    (closed-form ridge, no sklearn dependency)
  oracle            ground-truth fitted ops (ceiling)
% oracle gain captured = (d_id - d_cand) / (d_id - d_oracle), d = mean
Oklab distance x100 vs the Expert C preview. Falls back to the
target-ops render when no _tgt preview exists.

Usage (Colab CPU):
  python training/eval_baselines.py --data-dir <data/> [--limit 425]
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

OP_TYPES = ["exposure", "oklab_wb", "tone_curve", "hsl_shift", "grade", "local",
            "clarity_grain", "vignette"]
SCALAR_FIELDS = {
    "exposure": ["ev"], "oklab_wb": ["delta_a", "delta_b"],
    "tone_curve": ["contrast", "shadows", "highlights", "matte"],
    "clarity_grain": ["micro_contrast", "grain_sigma"], "vignette": ["ev"],
}
# regressor outputs: (op, field) flattened
REG_TARGETS = [(op, f) for op, fs in SCALAR_FIELDS.items() for f in fs]
FEATURE_NAMES = (["mean_L", "mean_a", "mean_b", "kelvin", "clip_sh", "clip_hi", "skin_pct"]
                 + [f"zone{i}" for i in range(10)]
                 + ["grid_LL_mean", "grid_LL_std", "grid_A_mean", "grid_B_mean", "grid_F_mean",
                    "frac_LL_lt40", "frac_LL_gt82", "frac_F_ge8", "mean_L_x_ev_proxy"])


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def op_frequency(records) -> dict:
    """Exact non-zero activation rate per op across records."""
    out = {}
    for op in OP_TYPES:
        rows = 0
        for r in records:
            for o in r.get("edit_ops") or []:
                if o.get("op") == op:
                    rows += 1
                    break
        out[op] = {"rows": rows, "rate": round(rows / len(records), 4) if records else 0.0}
    out["_n"] = len(records)
    return out


def _median_plan(train_records) -> list[dict]:
    """Constant plan: per-field median over ALL train rows (absent = 0),
    identity ops dropped, each op schema-validated (invalid -> dropped)."""
    from vyse_mind.schema import EditOp, ops_to_v8
    plan = []
    for op, fields in SCALAR_FIELDS.items():
        vals = {f: [] for f in fields}
        for r in train_records:
            found = next((o for o in r.get("edit_ops") or [] if o.get("op") == op), None)
            for f in fields:
                vals[f].append(float(found.get(f, 0.0)) if found else 0.0)
        med = {f: float(np.median(v)) for f, v in vals.items()}
        if any(abs(x) > 1e-9 for x in med.values()):
            plan.append({"op": op, **med})
    # hsl bands: median per band over all rows
    bands = []
    for band in ("all", "red", "orange", "yellow", "green", "cyan", "blue", "purple", "magenta"):
        per = {"h": [], "s": [], "l": []}
        for r in train_records:
            hit = {}
            for o in r.get("edit_ops") or []:
                if o.get("op") == "hsl_shift":
                    for b in o.get("bands") or []:
                        if b.get("band") == band:
                            hit = b
            for k in per:
                per[k].append(float(hit.get(k, 0.0)))
        med = {k: float(np.median(v)) for k, v in per.items()}
        if any(abs(x) > 1e-9 for x in med.values()):
            bands.append({"band": band, **med})
    if bands:
        plan.append({"op": "hsl_shift", "bands": bands})
    # grade: median bal + points over all rows
    gvals = {"bal": []}
    for r in train_records:
        g = next((o for o in r.get("edit_ops") or [] if o.get("op") == "grade"), {})
        gvals["bal"].append(float(g.get("bal", 0.0)))
    if abs(float(np.median(gvals["bal"]))) > 1e-9:
        plan.append({"op": "grade", "bal": float(np.median(gvals["bal"]))})
    # local: modal shape from active rows + median ev (only if >50% active)
    locals_ = [o for r in train_records for o in (r.get("edit_ops") or []) if o.get("op") == "local"]
    if locals_ and len(locals_) > 0.5 * len(train_records):
        shape = Counter(json.dumps(o.get("shape") or {}, sort_keys=True) for o in locals_).most_common(1)[0][0]
        plan.append({"op": "local", "ev": float(np.median([float(o.get("ev", 0.0)) for o in locals_])),
                     "shape": json.loads(shape)})
    valid = []
    for d in plan:
        try:
            valid.append(EditOp(**d).model_dump(by_alias=True, exclude_none=True))
        except Exception:
            pass
    return ops_to_v8(valid)


def _num(pattern, text, default=0.0):
    m = re.search(pattern, text)
    return float(m.group(1)) if m else default


def numeric_features(photo_ir: str) -> np.ndarray:
    """Fixed-length numeric feature vector parsed from a Photo-IR v2 text."""
    t = photo_ir or ""
    feats = [_num(r"Mean L([-\d.]+) a([-\d.+]+) b([-\d.+]+) ~([\d.]+)K", t)]  # placeholder replaced below
    feats = []
    m = re.search(r"Mean L([-\d.]+) a([-\d.+]+) b([-\d.+]+) ~([\d.]+)K", t)
    if m:
        feats += [float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))]
    else:
        feats += [0.5, 0.0, 0.0, 5500.0]
    feats.append(_num(r"Clip sh ([\d.]+)%", t))
    feats.append(_num(r"hi ([\d.]+)%", t))
    feats.append(_num(r"Skin ([\d.]+)%", t))
    zm = re.search(r"Zones (.+)", t)
    zones = [0.0] * 10
    if zm:
        for tok in zm.group(1).split():
            if ":" in tok:
                k, v = tok.split(":", 1)
                names = ["0", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "X"]
                if k in names:
                    try:
                        zones[names.index(k)] = float(v)
                    except ValueError:
                        pass
    feats += zones
    grid = [l.strip() for l in t.splitlines() if len(l.strip()) in (20, 60) and l.strip().isalnum()
            and all(c.isdigit() or c.isupper() for c in l.strip())]
    if grid:
        cell = 5
        toks = [row[i:i + cell] for row in grid for i in range(0, len(row), cell)]
        ll = np.array([int(x[:2]) for x in toks], float)
        aa = np.array([int(x[2]) for x in toks], float)
        bb = np.array([int(x[3]) for x in toks], float)
        ff = np.array([int(x[4]) for x in toks], float)
        feats += [ll.mean(), ll.std(), aa.mean(), bb.mean(), ff.mean(),
                  float((ll < 40).mean()), float((ll > 82).mean()), float((ff >= 8).mean()),
                  ll.mean() * (feats[0] if feats else 0.5)]
    else:
        feats += [50.0, 0.0, 5.0, 5.0, 5.0, 0.0, 0.0, 0.0, 25.0]
    return np.asarray(feats[:len(FEATURE_NAMES) + 8], dtype=np.float64)  # len guard


def ridge_fit(X, Y, alpha: float = 10.0):
    """Closed-form ridge with bias column; returns (W, x_mean, x_std)."""
    X = np.asarray(X, float); Y = np.asarray(Y, float)
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-9
    Xn = (X - mu) / sd
    A = np.column_stack([Xn, np.ones(len(Xn))])
    W = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ Y)
    return W, mu, sd


def ridge_predict(model, X):
    W, mu, sd = model
    Xn = (np.asarray(X, float) - mu) / sd
    return np.column_stack([Xn, np.ones(len(Xn))]) @ W


RANGES = {("exposure", "ev"): (-3, 3), ("oklab_wb", "delta_a"): (-0.3, 0.3),
          ("oklab_wb", "delta_b"): (-0.3, 0.3), ("tone_curve", "contrast"): (-0.6, 0.6),
          ("tone_curve", "shadows"): (-0.3, 0.3), ("tone_curve", "highlights"): (-0.3, 0.3),
          ("tone_curve", "matte"): (0.0, 0.08), ("clarity_grain", "micro_contrast"): (-1, 1),
          ("clarity_grain", "grain_sigma"): (0.0, 0.5), ("vignette", "ev"): (-3, 1)}


def targets_matrix(records) -> np.ndarray:
    Y = np.zeros((len(records), len(REG_TARGETS)))
    for i, r in enumerate(records):
        by_op = {}
        for o in r.get("edit_ops") or []:
            by_op.setdefault(o.get("op"), o)
        for j, (op, f) in enumerate(REG_TARGETS):
            o = by_op.get(op)
            Y[i, j] = float(o.get(f, 0.0)) if o else 0.0
    return Y


def fit_regressor(X, Y):
    """Vyse-Prior: HistGradientBoosting per target when sklearn is present
    (Colab CPU), else closed-form Ridge. Returns (kind, models, aux)."""
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor
        models = []
        for j in range(Y.shape[1]):
            m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06,
                                              max_depth=3, random_state=42)
            m.fit(X, Y[:, j])
            models.append(m)
        return ("histgb", models, None)
    except Exception:
        return ("ridge", ridge_fit(X, Y), None)


def regressor_predict(fitted, X):
    kind, models, aux = fitted
    X = np.asarray(X, float)
    if kind == "ridge":
        return ridge_predict(models, X)
    return np.column_stack([m.predict(X) for m in models])


def candidate_stats(dists, identity_dists, cleans) -> dict:
    if not dists:
        return None
    d = np.asarray(dists, float); d0 = np.asarray(identity_dists, float)
    explained = 1.0 - d / np.maximum(d0, 1e-9)
    return {"mean_dE": round(float(d.mean()), 4), "median_dE": round(float(np.median(d)), 4),
            "explained_p50": round(float(np.median(explained)), 4),
            "critic_clean_pct": round(100.0 * float(np.mean(cleans)), 2) if cleans else None,
            "n": len(d)}


def regressor_ops(pred_row: np.ndarray) -> list[dict]:
    from vyse_mind.schema import EditOp, ops_to_v8
    grouped: dict[str, dict] = {}
    for (op, f), v in zip(REG_TARGETS, pred_row):
        lo, hi = RANGES[(op, f)]
        grouped.setdefault(op, {})[f] = float(np.clip(v, lo, hi))
    plan = [{"op": op, **fs} for op, fs in grouped.items() if any(abs(x) > 0.02 for x in fs.values())]
    valid = []
    for d in plan:
        try:
            valid.append(EditOp(**d).model_dump(by_alias=True, exclude_none=True))
        except Exception:
            pass
    return ops_to_v8(valid)


def _target_linear(data_dir, image_id, before_linear):
    """Expert C preview if present, else render of fitted ops (handled by caller fallback)."""
    from training.preview_store import load_preview_bytes
    from PIL import Image
    import io
    raw = load_preview_bytes(data_dir, f"{image_id}_tgt.jpg")
    if raw is None:
        return None
    from vyse_eye.image_io import load_linear_float32
    with Image.open(io.BytesIO(raw)) as im:
        pil = im.convert("RGB").copy()
    return load_linear_float32(pil)


def run_ladder(data_dir, limit: int = 0) -> dict:
    from training.preview_store import load_preview_linear
    from vyse_engine.renderer import apply_ops
    from vyse_eye.image_io import downscale_area
    from vyse_eye.oklab import linear_srgb_to_oklab
    from training.eval_gate import mean_oklab_dist

    train_recs = load_jsonl(Path(data_dir) / "dataset_train.jsonl")
    val_recs = load_jsonl(Path(data_dir) / "dataset_val.jsonl")
    if limit:
        val_recs = val_recs[:limit]
    Xtr = np.array([numeric_features(r["messages"][1]["content"]) for r in train_recs])
    Ytr = targets_matrix(train_recs)
    model = fit_regressor(Xtr, Ytr)
    median = _median_plan(train_recs)
    from vyse_critic.physics import analyze_images as _critic

    def dist(a, b):
        return mean_oklab_dist(a, b) * 100.0

    cands = {"identity": [], "median": [], "ridge": [], "oracle": []}
    cleans = {"identity": [], "median": [], "ridge": [], "oracle": []}
    skipped = 0
    for r in val_recs:
        before = load_preview_linear(data_dir, r.get("image"))
        if before is None:
            skipped += 1
            continue
        before = downscale_area(before, 256)
        tgt = _target_linear(data_dir, r.get("image"), before)
        if tgt is None:
            from vyse_mind.schema import EditOp
            tgt = apply_ops(before, [EditOp(**o) for o in (r.get("edit_ops") or [])])
        else:
            tgt = downscale_area(np.asarray(tgt, np.float32), 256)
        photo_ir = r["messages"][1]["content"]
        pred = regressor_predict(model, numeric_features(photo_ir)[None, :])[0]
        renders = {
            "identity": before,
            "median": apply_ops(before, median),
            "ridge": apply_ops(before, regressor_ops(pred)),
            "oracle": apply_ops(before, r.get("edit_ops") or []),
        }
        for k, img in renders.items():
            cands[k].append(dist(img, tgt))
            try:
                cleans[k].append(bool(_critic(before, img).clean))
            except Exception:
                cleans[k].append(False)
    out = {"n": len(cands["identity"]), "skipped_no_preview": skipped,
           "regressor": model[0]}
    d_id = float(np.mean(cands["identity"])) if cands["identity"] else 0.0
    d_or = float(np.mean(cands["oracle"])) if cands["oracle"] else 0.0
    for k, vals in cands.items():
        st = candidate_stats(vals, cands["identity"], cleans[k])
        if st is None:
            out[k] = None
            continue
        gain = ((d_id - float(np.mean(vals))) / (d_id - d_or)) if (d_id - d_or) > 1e-9 else 0.0
        st["pct_oracle_gain_captured"] = round(100.0 * gain, 2) if k != "oracle" else 100.0
        out[k] = st
    out["median_ops"] = median
    out["op_frequency_train"] = op_frequency(train_recs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--audit-only", action="store_true")
    args = ap.parse_args()
    if args.audit_only:
        train = load_jsonl(Path(args.data_dir) / "dataset_train.jsonl")
        print(json.dumps(op_frequency(train), indent=2))
        return
    report = run_ladder(args.data_dir, limit=args.limit)
    print(json.dumps(report, indent=2, default=str))
    out_path = Path(args.data_dir) / "baseline_ladder.json"
    out_path.write_text(json.dumps(report, indent=2, default=str))
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
