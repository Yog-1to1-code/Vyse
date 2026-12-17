"""Schema v2.0 freeze tests (run_04): local shapes, guided-filter hair safety,
quantization, canonical order, GRPO multiplicative gating, XMP grade mapping."""
import numpy as np
import pytest
from pydantic import ValidationError

from training.parse_xmp import parse_xmp_file
from vyse_mind.schema import SCHEMA_VERSION, EditOp, EditPlan, quantize_ops

XMP_SPLIT = ('<x:xmpmeta xmlns:x="adobe:ns:meta/">'
             '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
             '<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" '
             'crs:Exposure2012="0.2" crs:SplitToningShadowHue="215" crs:SplitToningShadowSaturation="30" '
             'crs:SplitToningHighlightHue="50" crs:SplitToningHighlightSaturation="25" '
             'crs:SplitToningBalance="10"/></rdf:RDF></x:xmpmeta>')


def test_schema_version_frozen():
    assert SCHEMA_VERSION == "2.0"
    assert EditPlan(edit_ops=[]).schema_version == "2.0"
    with pytest.raises(ValidationError):
        EditPlan(schema_version="1.0", edit_ops=[])


def test_standalone_cells_rejected():
    with pytest.raises(ValidationError):
        EditOp(op="local", ev=0.5, shape={"t": "cells", "cells": "D3"})
    # paired with range -> OK; paired with sem intersect -> OK
    EditOp(op="local", ev=0.5, shape={"t": "cells", "cells": "D3"},
           range={"lo": 0.5, "hi": 0.9})
    EditOp(op="local", ev=0.5, shape={"t": "cells", "cells": "D3", "intersect": "sky"})


def test_rad_floor_and_ev_caps():
    with pytest.raises(ValidationError):  # r < 0.12 floor
        EditOp(op="local", ev=0.5, shape={"t": "rad", "c": [0.5, 0.5], "r": 0.08})
    with pytest.raises(ValidationError):  # |ev| > 1.0 for rad
        EditOp(op="local", ev=1.4, shape={"t": "rad", "c": [0.5, 0.5], "r": 0.4})
    with pytest.raises(ValidationError):  # |ev| > 1.5 for grad
        EditOp(op="local", ev=1.8, shape={"t": "grad", "from": [0.5, 0.0], "to": [0.5, 0.5]})
    EditOp(op="local", ev=1.4, shape={"t": "grad", "from": [0.5, 0.0], "to": [0.5, 0.5]})


def test_quantization():
    ops = quantize_ops([
        {"op": "exposure", "ev": 0.37},
        {"op": "hsl_shift", "bands": [{"band": "blue", "h": 12, "s": 0.234, "l": 0.031},
                                    {"band": "all", "s": 0.1234}]},
        {"op": "grade", "sh": {"h": 207, "c": 0.034}, "hi": {"h": 55, "c": 0.025}},
        {"op": "local", "ev": -0.73, "shape": {"t": "grad", "from": [0.501, 0.0], "to": [0.5, 0.454]},
         "range": {"lo": 0.601, "hi": 1.0}},
    ])
    assert ops[0]["ev"] == 0.4
    assert ops[1]["bands"][0] == {"band": "blue", "h": 10.0, "s": 0.23, "l": 0.03}
    assert ops[1]["bands"][1] == {"band": "all", "h": 0.0, "s": 0.12, "l": 0.0}
    assert ops[2]["sh"] == {"h": 205.0, "c": 0.03}
    assert ops[3]["ev"] == -0.7
    assert ops[3]["shape"]["from"] == [0.5, 0.0] and ops[3]["range"]["lo"] == 0.6


def test_canonical_order_in_renderer():
    from vyse_engine.renderer import apply_ops, canonical_sort
    plan = [EditOp(op="vignette", ev=-0.3), EditOp(op="exposure", ev=0.3),
            EditOp(op="tone_curve", shadows=0.2), EditOp(op="local", ev=0.3,
            shape={"t": "grad", "from": [0.5, 0.0], "to": [0.5, 0.5]})]
    names = [o.op for o in canonical_sort(plan)]
    assert names == ["exposure", "tone_curve", "local", "vignette"]
    img = np.full((32, 32, 3), 0.3, np.float32)
    a = apply_ops(img, plan)
    b = apply_ops(img, list(reversed(plan)))
    assert np.allclose(a, b)  # emission order cannot change the render


def test_grad_zero_ramp_clamped_no_div_zero():
    from vyse_engine.masks import grad_mask
    m = grad_mask((64, 64), [0.5, 0.5], [0.5, 0.5])  # from == to
    assert np.isfinite(m).all() and m.max() <= 1.0
    assert m[0, 32] > m[-1, 32]  # extends downward with >=0.15 ramp


def test_guided_filter_hair_halo_safety():
    # sky sem mask must not bleed onto the "person" side of a hair boundary:
    # guided refinement hugs the guide edge, so mask value just inside the
    # person side stays ~0 while a plain blurred sky mask would bleed.
    from vyse_engine.masks import gaussian_blur, sem_mask
    h, w = 128, 128
    img = np.zeros((h, w, 3), np.float32)
    img[:, :64] = [0.75, 0.82, 0.95]      # bright sky (left)
    img[:, 64:] = [0.30, 0.22, 0.18]      # dark "hair/person" (right)
    # synthetic hair strands: thin dark lines into the sky near the boundary
    img[::7, 58:64] = [0.10, 0.08, 0.07]
    m = sem_mask("sky", img)
    naive = gaussian_blur((img.mean(-1) > 0.6).astype(np.float32), 6.0)
    just_inside = m[64, 66:70].mean()
    assert just_inside < 0.25
    assert just_inside <= naive[64, 66:70].mean() + 0.05  # guided <= naive bleed
    assert m[64, 10] > 0.9  # deep sky fully selected


def test_grpo_multiplicative_veto():
    from training.train_grpo_cuda import reward_for_ops
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    base = np.stack([np.full_like(xx, 0.45), np.full_like(xx, 0.5),
                     np.full_like(xx, 0.6)], -1).astype(np.float32)
    # 1EV Gaussian blob smudge -> hard veto
    s = 0.05 * 128
    blob = np.exp(-0.5 * (((xx - 64) / s) ** 2 + ((yy - 64) / s) ** 2))
    smudged = {"op": "local", "ev": 1.0,
               "shape": {"t": "rad", "c": [0.5, 0.5], "r": 0.12}}
    assert reward_for_ops([smudged], base) == -1.0 or reward_for_ops([smudged], base) < 0.2
    # gentle global edit -> positive, un-gated reward
    assert reward_for_ops([{"op": "exposure", "ev": 0.2}], base) > 0.3


def test_xmp_split_toning_maps_to_grade():
    ops = parse_xmp_file(XMP_SPLIT)
    grade = next(o for o in ops if o["op"] == "grade")
    assert grade["sh"]["h"] == 215.0 and grade["hi"]["h"] == 50.0
    assert 0.0 < grade["sh"]["c"] <= 0.08
    for o in ops:  # every emitted op validates under Schema v2
        EditOp(**o)
