import numpy as np

from vyse_eye.oklab import (
    linear_srgb_to_oklab,
    linear_to_srgb,
    oklab_to_linear_srgb,
    srgb_to_linear,
)


def test_srgb_linear_roundtrip():
    rng = np.random.default_rng(0)
    x = rng.random((64, 64, 3)).astype(np.float32)
    back = linear_to_srgb(srgb_to_linear(x))
    assert float(np.abs(back - x).max()) < 1e-5


def test_oklab_roundtrip():
    rng = np.random.default_rng(1)
    lin = rng.random((64, 64, 3)).astype(np.float32)
    lab = linear_srgb_to_oklab(lin)
    back = oklab_to_linear_srgb(lab)
    assert float(np.abs(back - lin).max()) < 1e-5


def test_known_values():
    # sRGB white -> Oklab L~1, neutral; mid-grey 0.5 gamma -> L ~0.6 (perceptual)
    white = linear_srgb_to_oklab(np.ones((1, 1, 3), dtype=np.float32))[0, 0]
    assert abs(float(white[0]) - 1.0) < 1e-4
    assert abs(float(white[1])) < 1e-3 and abs(float(white[2])) < 1e-3
    grey = linear_srgb_to_oklab(srgb_to_linear(np.full((1, 1, 3), 0.5, np.float32)))[0, 0]
    assert 0.55 < float(grey[0]) < 0.65
    black = linear_srgb_to_oklab(np.zeros((1, 1, 3), np.float32))[0, 0]
    assert float(np.abs(black).max()) < 1e-6
