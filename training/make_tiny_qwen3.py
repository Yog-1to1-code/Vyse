"""Factory for a tiny random-init Qwen3ForCausalLM (CPU smoke only).

Builds a 2-layer Qwen3 with the REAL Qwen3 tokenizer vocab/config shape so
the full SFT codepath (tokenize -> LoRA -> Trainer -> checkpoint/eval/
resume -> PEFT inference) can be exercised on CPU without CUDA or the 4B
weights. Usage: python training/make_tiny_qwen3.py --out /tmp/tiny_qwen3
"""
from __future__ import annotations

import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/tiny_qwen3")
    ap.add_argument("--base", default="Qwen/Qwen3-4B-Instruct-2507")
    args = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config

    tok = AutoTokenizer.from_pretrained(args.base)
    cfg = Qwen3Config(
        vocab_size=len(tok), hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
        head_dim=32, max_position_embeddings=4096, tie_word_embeddings=True,
    )
    model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float32)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"tiny Qwen3 saved -> {args.out} (vocab={len(tok)}, params="
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M)")


if __name__ == "__main__":
    main()
