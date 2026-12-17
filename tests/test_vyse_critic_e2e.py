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


def test_halo_detector_triggers_on_unfeathered_mask():
    # Phase-2/3: a hard-edged local dodge must trip the mask-edge halo
    # detector; the current engine's elliptical-Gaussian cell mask must not.
    # (Simulate the pre-fix hard rectangle manually — feather_px=0 no longer
    # produces a hard cell edge.)
    from vyse_engine.masks import cell_rect_mask, resolve_mask
    from vyse_engine.ops import apply_op
    img = np.full((128, 128, 3), 0.18, np.float32)
    hard_mask = cell_rect_mask(img.shape, 2, 2, 5, 5)
    hard_after = (img * (1.0 + hard_mask[..., None] * (2.0 ** 1.5 - 1.0))).astype(np.float32)
    rep_hard = analyze_images(img, hard_after, mask=hard_mask)
    assert any(i.kind == "mask_halo" for i in rep_hard.issues), rep_hard.to_text()
    soft = EditOp(op="local_dodge_burn", scope="cell_C3-F6", ev=1.5, feather_px=48)
    rep_soft = analyze_images(img, apply_op(img, soft),
                                mask=resolve_mask(soft.scope, img, feather_px=48))
    assert not any(i.kind == "mask_halo" for i in rep_soft.issues), rep_soft.to_text()
    assert not any(i.kind == "smooth_region_banding" for i in rep_soft.issues), rep_soft.to_text()


def test_renderer_roundtrip_save(tmp_path):
    from vyse_engine.renderer import render_image
    img = synthetic_gamma()
    out = tmp_path / "out.png"
    rendered = render_image(img, [EditOp(op="vignette", amount=-0.2)], str(out))
    assert out.exists() and rendered.shape == img.shape
