"""v9 prep audit helpers: bound histogram, lambda scaling, harm buckets, folds."""
import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "audit_v9_prep", Path(__file__).resolve().parents[1] / "scripts" / "audit_v9_prep.py")
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_bound_histogram_flags_pileup():
    recs = [{"edit_ops": [{"op": "tone_curve", "shadows": -0.3, "contrast": 0.1}]}] * 8 \
        + [{"edit_ops": [{"op": "tone_curve", "shadows": 0.1, "contrast": 0.2}]}] * 2 \
        + [{"edit_ops": []}] * 5
    h = mod.bound_histogram(recs)
    sh = h["tone_curve.shadows"]
    assert sh["n_nonzero"] == 10 and sh["pct_at_lower"] == 80.0 and sh["flag_gt10pct"] is True
    assert sh["p50"] == -0.3 and sh["min"] == -0.3 and sh["max"] == 0.1
    assert h["tone_curve.contrast"]["flag_gt10pct"] is False
    assert h["vignette.ev"]["n_nonzero"] == 0


def test_scale_ops_shrinks_params_not_geometry():
    ops = [{"op": "exposure", "ev": 1.0},
           {"op": "tone_curve", "contrast": 0.4, "shadows": -0.2},
           {"op": "local", "ev": 0.6, "shape": {"t": "rad", "c": [0.5, 0.5], "r": 0.4}},
           {"op": "hsl_shift", "bands": [{"band": "all", "h": 10, "s": 0.2, "l": 0.1}]},
           {"op": "grade", "bal": 0.5, "sh": {"h": 200, "c": 0.04}}]
    out = mod.scale_ops(ops, 0.5)
    by = {o["op"]: o for o in out}
    assert by["exposure"]["ev"] == 0.5
    assert by["tone_curve"]["contrast"] == 0.2 and by["tone_curve"]["shadows"] == -0.1
    assert by["local"]["ev"] == 0.3 and by["local"]["shape"]["r"] == 0.4  # geometry intact
    assert by["hsl_shift"]["bands"][0]["s"] == 0.1
    assert by["grade"]["bal"] == 0.25 and by["grade"]["sh"]["c"] == 0.02 and by["grade"]["sh"]["h"] == 200
    zero = mod.scale_ops(ops, 0.0)
    assert [o["op"] for o in zero] == ["local"] and zero[0]["ev"] == 0.0  # globals all identity-dropped


def test_harm_stats_buckets():
    cand = [3.0, 8.0, 13.0, 5.0]
    base = [5.0, 7.0, 12.0, 10.0]  # buckets: <6, 6-9, >=12, 9-12
    st = mod.harm_stats(cand, base)
    assert st["pct_worse_than_identity"] == 50.0  # 8>7 and 13>12
    assert st["0-6"]["pct_worse"] == 0.0 and st["0-6"]["n"] == 1
    assert st["6-9"]["pct_worse"] == 100.0
    assert st["12+"]["pct_worse"] == 100.0
    assert st["9-12"]["pct_worse"] == 0.0


def test_kfold_partitions_cover_all_once():
    folds = list(mod.kfold_indices(100, k=5, seed=42))
    seen = []
    for tr, te in folds:
        assert len(set(tr) & set(te)) == 0 and len(tr) + len(te) == 100
        seen += list(te)
    assert sorted(seen) == list(range(100))
    again = list(mod.kfold_indices(100, k=5, seed=42))
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(folds, again))  # deterministic
