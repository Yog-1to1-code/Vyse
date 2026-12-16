"""Photo-IR v2 must stay under 650 REAL Qwen3 BPE tokens (skips if the
tokenizer is not in the local HF cache — we never download weights in tests)."""
import numpy as np
import pytest

from vyse_eye.compiler import encode_image_ir
from vyse_eye.grid_encoder import pack_values, unpack_values


def test_pack_values_roundtrip():
    vals = [0, 1, 999, 6614, 8000, 16383]
    assert unpack_values(pack_values(*vals)) == vals


def test_real_tokenizer_count_under_650():
    pytest.importorskip("tokenizers")
    pytest.importorskip("huggingface_hub")
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    try:
        path = hf_hub_download("Qwen/Qwen3-4B", "tokenizer.json", local_files_only=True)
    except Exception:
        pytest.skip("Qwen3 tokenizer not in local cache (no-download policy)")
    tok = Tokenizer.from_file(path)
    img = np.zeros((256, 256, 3), np.float32)
    img[:, :] = [0.25, 0.35, 0.6]
    img[90:166, 90:166] = [0.85, 0.55, 0.35]
    ir = encode_image_ir(img)
    n = len(tok.encode(ir.text).ids)
    assert n <= 650, f"Photo-IR v2 = {n} real Qwen tokens (>650 budget)"
