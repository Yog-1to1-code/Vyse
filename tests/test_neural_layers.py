import numpy as np
import pytest

from vyse_eye.layers import analyze_layers
from vyse_eye.oklab import linear_srgb_to_oklab, srgb_to_linear


def test_analyze_layers_skin_subset_of_person():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    img = np.zeros((256, 256, 3), np.float32)
    img[:, :] = [0.4, 0.55, 0.8]
    img[90:166, 90:166] = [0.85, 0.55, 0.35]
    oklab = linear_srgb_to_oklab(srgb_to_linear(img))
    a = analyze_layers(img, oklab)
    assert set(a.masks) == {"subject_skin", "subject_body", "sky", "background", "bright_distractions"}
    if a.method != "heuristic_fallback":
        # Phase-2 invariant: skin strictly inside person mask
        assert not (a.masks["subject_skin"] & ~a.masks["subject_body"]).any()
        assert a.depth_rank_map is None or a.depth_rank_map.shape == (256, 256)
