"""v8 token surgery + baseline ladder + length sampler + span lm_head loss."""
import numpy as np
import pytest

from training.build_dataset import to_chat_record_v8
from training.eval_baselines import (
    FEATURE_NAMES, _median_plan, candidate_stats, fit_regressor, numeric_features, op_frequency,
    regressor_ops, regressor_predict, ridge_fit, ridge_predict, targets_matrix,
)
from training.train_sft_cuda import LengthGroupedBatchSampler, span_cross_entropy, validate_records
from vyse_eye.compiler import downsample_photo_ir_grid
from vyse_mind.inference import build_prompt, v8_header
from vyse_mind.schema import ops_from_v8, ops_to_v8, ops_to_v8_text, parse_v8_response

OPS = [{"op": "exposure", "ev": 0.44},
       {"op": "tone_curve", "contrast": 0.1, "shadows": 0.0, "highlights": 0.0, "matte": 0.0},
       {"op": "vignette", "ev": 0.0},
       {"op": "hsl_shift", "bands": [{"band": "all", "h": 0, "s": 0.1, "l": 0},
                                     {"band": "red", "h": 0, "s": 0, "l": 0}]}]
GRID12 = "\n".join(["50" + "5555"] * 0)  # placeholder replaced below


def _grid12():
    rows = []
    for r in range(12):
        row = ""
        for c in range(12):
            row += f"{(r * 12 + c) % 100:02d}555"
        rows.append(row)
    return "Photo-IR v2 100x100 layers=heuristic\n" + "\n".join(rows)


def test_v8_roundtrip_drops_identity_and_zero_bands():
    v8 = ops_to_v8(OPS)
    kinds = [o["op"] for o in v8]
    assert kinds == ["exposure", "tone_curve", "hsl_shift"]  # vignette ev=0 dropped
    assert v8[-1]["bands"] == [{"band": "all", "h": 0.0, "s": 0.1, "l": 0.0}]  # zero red band dropped
    back = ops_from_v8(ops_to_v8_text(OPS))
    assert [o.model_dump(by_alias=True, exclude_none=True) for o in back] == v8 or \
           ops_to_v8([o.model_dump(by_alias=True, exclude_none=True) for o in back]) == v8
    assert list(v8[0].keys()) == ["op", "ev"]  # canonical, scope global omitted


def test_parse_v8_response_and_wrapped_forms():
    plan = parse_v8_response('[{"op":"exposure","ev":0.5}]')
    assert plan.edit_ops[0].ev == 0.5 and plan.vision.startswith("Apply")
    assert ops_from_v8('<edit_ops>[{"op":"vignette","ev":-0.5}]</edit_ops>')[0].op == "vignette"
    assert ops_from_v8('{"edit_ops":[{"op":"vignette","ev":-0.5}]}')[0].ev == -0.5


def test_downsample_grid_12_to_4():
    out = downsample_photo_ir_grid(_grid12(), 4, 4)
    rows = [l for l in out.splitlines() if len(l) == 20]
    assert len(rows) == 4 and all(len(r) == 20 for r in rows)
    # top-left 3x3 block LLs are 0,1,2,12,13,14,24,25,26 -> mean 13
    assert rows[0][:5] == "13555"
    assert downsample_photo_ir_grid(out, 4, 4) == out  # idempotent


def test_v8_header_parity_export_vs_inference():
    rec = {"image": "a.jpg", "intent": "[AUTO]", "edit_ops": OPS, "photo_ir": _grid12()}
    chat = to_chat_record_v8(rec, v8_header(4), grid="4x4")
    msgs = build_prompt(rec["photo_ir"], "[AUTO]", format="v8")
    assert chat["messages"][0] == msgs[0]  # identical system header
    assert chat["messages"][1] == msgs[1]  # identical user (downsampled IR)
    assert chat["messages"][2]["content"] == ops_to_v8_text(OPS)  # bare JSON, no prose
    assert "<vision>" not in chat["messages"][2]["content"]


def test_op_frequency_and_median_plan():
    recs = [{"edit_ops": [{"op": "exposure", "ev": 0.4}, {"op": "local", "ev": 0.3,
                           "shape": {"t": "sem", "target": "sky"}}]},
            {"edit_ops": [{"op": "exposure", "ev": 0.6}]},
            {"edit_ops": []}]
    freq = op_frequency(recs)
    assert freq["exposure"] == {"rows": 2, "rate": round(2 / 3, 4)}
    assert freq["local"]["rate"] == round(1 / 3, 4)
    plan = _median_plan(recs)
    assert plan[0]["op"] == "exposure" and abs(plan[0]["ev"] - 0.4) < 1e-9


def test_numeric_features_and_ridge_regressor():
    ir = ("Photo-IR v2 100x100 layers=heuristic\nZones 0:1 I:2 II:3 III:4 IV:5 V:6 VI:7 VII:8 VIII:9 X:0\n"
          "Clip sh 1.5% hi 2.5%\nMean L0.450 a+0.010 b-0.020 ~5500K\nSkin 12.0%\n"
          + "\n".join(["505055"] * 12))
    x = numeric_features(ir)
    assert len(x) == len(FEATURE_NAMES)
    recs = [{"edit_ops": [{"op": "exposure", "ev": 0.5}]}, {"edit_ops": [{"op": "exposure", "ev": -0.5}]}]
    X = np.array([numeric_features(ir), numeric_features(ir.replace("0.450", "0.200"))])
    Y = targets_matrix(recs)
    model = ridge_fit(X, Y, alpha=1.0)
    pred = ridge_predict(model, X)
    assert pred.shape == (2, Y.shape[1])
    ops = regressor_ops(pred[0])
    assert all(0 <= abs(float(o.get("ev", 0))) <= 3 for o in ops if o["op"] == "exposure")


def test_candidate_stats_and_regressor_fallback():
    st = candidate_stats([10.0, 0.0, 5.0], [10.0, 10.0, 10.0], [True, False, True])
    assert st["mean_dE"] == 5.0 and st["median_dE"] == 5.0
    assert st["explained_p50"] == 0.5 and st["critic_clean_pct"] == round(200 / 3, 2)
    X = np.random.default_rng(0).normal(size=(30, 26))
    Y = np.random.default_rng(1).normal(size=(30, 10)) * 0.1
    fitted = fit_regressor(X, Y)  # histgb on Colab, ridge locally without sklearn
    assert regressor_predict(fitted, X).shape == (30, 10)


def test_validate_records_accepts_v8():
    rec = {"image": "a.jpg", "intent": "[AUTO]", "edit_ops": OPS, "photo_ir": _grid12()}
    chat = to_chat_record_v8(rec, v8_header(4), grid="4x4")
    validate_records([chat], "v8test")  # must not raise (bare JSON assistant)


def test_length_grouped_sampler():
    lengths = [100, 2900, 200, 2800, 150, 2700, 120, 2600]
    s = LengthGroupedBatchSampler(lengths, batch_size=2, seed=7)
    batches = list(s)
    flat = [i for b in batches for i in b]
    assert sorted(flat) == list(range(8)) and len(batches) == 4
    for b in batches:  # neighbors are length-close (sorted halves)
        assert abs(lengths[b[0]] - lengths[b[1]]) <= 300
    s2 = LengthGroupedBatchSampler(lengths, batch_size=2, seed=7)
    assert list(s2) == batches  # deterministic at same epoch
    s2.set_epoch(1)
    assert set(map(tuple, s2)) == set(map(tuple, batches))  # same groups, shuffled order ok


def test_span_cross_entropy_equivalence():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    B, T, H, V = 2, 6, 8, 11
    g = torch.Generator().manual_seed(0)
    hidden = torch.randn(B, T, H, generator=g)
    labels = torch.tensor([[100, -100, 3, 4, -100, 5], [100, 2, -100, -100, 6, 7]])
    labels = torch.where(labels == 100, torch.tensor(-100), labels)
    W = torch.randn(V, H, generator=g)
    full = F.cross_entropy((hidden[:, :-1] @ W.t()).reshape(-1, V).float(),
                           labels[:, 1:].reshape(-1), ignore_index=-100)
    span = span_cross_entropy(hidden, labels, W)
    assert abs(float(full) - float(span)) < 1e-5
    n_tok = int((labels[:, 1:] != -100).sum())
    total = span_cross_entropy(hidden, labels, W, reduction="sum")
    assert abs(float(total) - float(full) * n_tok) < 1e-3
    assert abs(float(total / 16) * 16 / n_tok - float(span)) < 1e-5  # num_items contract
