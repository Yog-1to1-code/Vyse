"""Eval-gate pure helpers: parse levels, rendered deltaE/explained, summary."""
import numpy as np

from training.eval_gate import evenly_spaced, mean_oklab_dist, parse_levels, score_render, summarize
from vyse_mind.inference import _extract_input_ids

GOOD = ('<vision>v</vision><critique>c</critique>'
        '<edit_ops>[{"op":"exposure","ev":0.5}]</edit_ops>')


def test_extract_input_ids_shapes():
    assert _extract_input_ids([1, 2]) == [1, 2]
    assert _extract_input_ids({"input_ids": [3]}) == [3]
    class _BE:
        input_ids = [4, 5]
    assert _extract_input_ids(_BE()) == [4, 5]


def test_parse_levels():
    assert parse_levels(GOOD)[:2] == (True, True)
    assert parse_levels('<vision>v</vision>')[:2] == (False, False)
    assert parse_levels('<vision>v</vision><critique>c</critique><edit_ops>not json</edit_ops>')[:2] == (False, False)
    bad_schema = '<vision>v</vision><critique>c</critique><edit_ops>[{"op":"exposure","ev":99}]</edit_ops>'
    assert parse_levels(bad_schema)[:2] == (True, False)
    bad_op = '<vision>v</vision><critique>c</critique><edit_ops>[{"op":"nope"}]</edit_ops>'
    assert parse_levels(bad_op)[:2] == (True, False)


def test_mean_oklab_dist_identical_is_zero():
    img = np.full((8, 8, 3), 0.4, np.float32)
    assert mean_oklab_dist(img, img.copy()) == 0.0
    assert mean_oklab_dist(img, np.full_like(img, 0.9)) > 0.0


def _img():
    img = np.tile(np.linspace(0.1, 0.6, 32, np.float32)[None, :, None], (32, 1, 3))
    return img


def test_score_render_perfect_prediction():
    target = [{"op": "exposure", "ev": 0.5}]
    out = score_render(_img(), target, target)
    assert out["deltaE_x100"] == 0.0 and out["explained"] == 1.0


def test_score_render_noop_explains_nothing():
    target = [{"op": "exposure", "ev": 0.5}]
    out = score_render(_img(), [], target)
    assert out["deltaE_x100"] > 0 and abs(out["explained"]) < 1e-6


def test_evenly_spaced_and_summarize():
    rows = list(range(425))
    sel = evenly_spaced(rows, 40)
    assert len(sel) == 40 and sel[0] == 0 and sel[-1] == 424
    s = summarize([{"xml_ok": True, "schema_ok": True, "critic_clean": True,
                    "deltaE_x100": 1.0, "deltaE_base_x100": 5.0, "explained": 0.8},
                   {"xml_ok": False, "schema_ok": False}])
    assert s["xml_parse_rate"] == 0.5 and s["schema_valid_rate"] == 0.5
    assert s["critic_clean_rate"] == 0.5 and s["deltaE_p50"] == 1.0 and s["explained_p50"] == 0.8
