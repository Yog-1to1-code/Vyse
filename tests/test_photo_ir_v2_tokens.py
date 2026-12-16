"""Photo-IR v2 (LLABF digits): token budget ~950-1150 REAL Qwen3 tokens.

The real-tokenizer assertion runs only if the tokenizer is already in the
local HF cache (no-download policy — weights live on Colab/Kaggle)."""
import numpy as np
import pytest

from vyse_eye.compiler import encode_image_ir


def _synthetic():
    img = np.zeros((256, 256, 3), np.float32)
    img[:, :] = [0.25, 0.35, 0.6]
    img[90:166, 90:166] = [0.85, 0.55, 0.35]
    return img


def test_digit_token_estimate_in_budget():
    # Qwen BPE: each ASCII digit ~1 token, space merges with following digit.
    # 12x12x5 digits = 720 digit tokens for the grid alone (lower bound check).
    ir = encode_image_ir(_synthetic())
    grid_text = "\n".join(ir.text.splitlines()[-12:])
    digit_count = sum(ch.isdigit() for ln in grid_text.splitlines() for ch in ln.split(" ", 1)[-1])
    assert digit_count == 12 * 12 * 5
    assert 900 <= ir.approx_tokens() * 4 <= 4500  # chars sanity band (approx_tokens = chars/4)


def test_real_tokenizer_count_in_budget():
    pytest.importorskip("tokenizers")
    pytest.importorskip("huggingface_hub")
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    try:
        path = hf_hub_download("Qwen/Qwen3-4B", "tokenizer.json", local_files_only=True)
    except Exception:
        pytest.skip("Qwen3 tokenizer not in local cache (no-download policy)")
    tok = Tokenizer.from_file(path)
    n = len(tok.encode(encode_image_ir(_synthetic()).text).ids)
    assert 900 <= n <= 1200, f"Photo-IR v2 = {n} real Qwen tokens (target ~950-1100)"
