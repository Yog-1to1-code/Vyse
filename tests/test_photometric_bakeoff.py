"""Photometric bake-off pure helpers: residual param, prior mapping, loss shape."""
import numpy as np
import pytest

from training.photometric_bakeoff import (
    PARAM15, SCALES15, apply_residual_np, param15_to_ops, prior15_from_ops,
)


def test_zero_init_is_exact_prior():
    prior = np.array([0.5, 0.01, -0.02, 0.2, -0.3, -0.05, 0.03, 0.1,
                      0.01, 0.0, 0.0, 0.02, 0.0, 0.0, -0.4])
    out = apply_residual_np(prior, np.zeros(15))
    assert np.allclose(out, prior)


def test_residual_bounded_and_rail_alive():
    prior = np.zeros(15); prior[4] = -0.3  # shadows at the fitter rail
    up = apply_residual_np(prior, np.array([0, 0, 0, 0, 2.0] + [0] * 10))
    assert up[4] > -0.3  # gradient direction alive: can move OFF the rail
    big = apply_residual_np(prior, np.full(15, 50.0))
    assert np.all(np.abs(big - prior) <= SCALES15 + 1e-9)  # tanh-bounded delta


def test_prior15_roundtrip_through_ops():
    ops = [{"op": "exposure", "ev": 0.5},
           {"op": "oklab_wb", "delta_a": 0.02, "delta_b": -0.03},
           {"op": "tone_curve", "contrast": 0.2, "shadows": -0.1, "highlights": 0.05, "matte": 0.02},
           {"op": "hsl_shift", "bands": [{"band": "all", "s": 0.15}]},
           {"op": "grade", "sh": {"h": 205, "c": 0.03}, "hi": {"h": 55, "c": 0.025}},
           {"op": "vignette", "ev": -0.8}]
    v = prior15_from_ops(ops)
    assert len(v) == 15
    back = prior15_from_ops(param15_to_ops(v))
    assert np.allclose(v, back, atol=6e-3)  # schema quantization (hue 5deg, chroma 2dp) noise


def test_loss_shape_mocked_torch():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    B, H, W = 2, 8, 8
    hidden = torch.randn(B, H * W, 15)
    phys = apply_residual_np(np.zeros(15), np.zeros(15))
    assert phys.shape == (15,)
    # zero-init head reproduces prior exactly through the residual path
    raw = torch.zeros(B, 15, requires_grad=True)
    delta = torch.tensor(SCALES15, dtype=torch.float32) * torch.tanh(raw)
    loss = F.l1_loss(delta, torch.zeros_like(delta))
    loss.backward()
    assert raw.grad is not None and torch.isfinite(raw.grad).all()
    assert float(loss.detach()) == 0.0
