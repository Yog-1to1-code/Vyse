import numpy as np

from vyse_critic.loop import select_best_branch
from vyse_critic.physics import analyze_images
from vyse_engine.renderer import apply_ops
from vyse_eye.image_io import load_linear_float32
from vyse_mind.schema import EditOp, EditPlan


def synthetic_gamma():
    img = np.full((128, 128, 3), [0.3, 0.4, 0.65], np.float32)  # cool bg
    img[44:84, 44:84] = [0.8, 0.5, 0.3]  # warm subject centre
    return img


def test_end_to_end_eye_engine_critic():
    lin = load_linear_float32(synthetic_gamma())
    rendered = apply_ops(lin, [EditOp(op="exposure", ev=0.3),
                               EditOp(op="oklab_wb", delta_b=0.02)])
    rep = analyze_images(lin, rendered)
    assert rep.separation_after > 0
    # gentle edit should not blow out highlights
    assert rep.highlight_clip_delta_pct < 2.0


def test_best_of_three_picks_sane_branch():
    plans = [
        EditPlan(vision="blowout", edit_ops=[EditOp(op="exposure", ev=3.0)]),
        EditPlan(vision="gentle", edit_ops=[EditOp(op="exposure", ev=0.2),
                                            EditOp(op="tone_curve", shadows=0.2)]),
        EditPlan(vision="dark", edit_ops=[EditOp(op="exposure", ev=-2.0)]),
    ]
    res = select_best_branch(synthetic_gamma(), plans)
    assert res.winner.index == 1
    assert len(res.branches) == 3
    assert res.winner.rendered_linear.shape == (128, 128, 3)


def test_renderer_roundtrip_save(tmp_path):
    from vyse_engine.renderer import render_image
    img = synthetic_gamma()
    out = tmp_path / "out.png"
    rendered = render_image(img, [EditOp(op="vignette", amount=-0.2)], str(out))
    assert out.exists() and rendered.shape == img.shape
