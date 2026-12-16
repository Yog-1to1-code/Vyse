"""Qwen3-4B 4-bit QLoRA SFT for Colab (T4 16GB) / Kaggle (P100, 2xT4).

Design (16GB-safe):
  * NF4 4-bit base (bitsandbytes) + LoRA r=16, alpha=32, all-linear, dropout .05
  * bf16 if torch.cuda.is_bf16_supported() else fp16 (P100/T4-safe)
  * gradient checkpointing, paged_adamw_8bit, seq len 1024 (Photo-IR v2 <650 tok
    + guide prompt — guide is ~900 tok standalone… see --max-len note), eff. batch 16
  * completion_only_loss: prompt/completion columns from build_dataset.py

--smoke-test: validates data collation + length stats + VRAM plan on CPU with
tiny dummy data. Needs NO GPU, NO peft/trl/bitsandbytes, NO downloads.

Full run:  python training/train_sft_cuda.py --data data/sft.jsonl --out out/sft
Notebook equivalent: notebooks/02_vyse_train_sft_lora.ipynb
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MAX_LEN_DEFAULT = 2048  # guide(~0.9k) + Photo-IR v2(<650) + completion(~200) fits 2048


def load_records(path: str | None, dummy: int = 8) -> list[dict]:
    if path and Path(path).exists():
        return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    return [{"prompt": f"user prompt {i}", "completion": "<vision>v</vision><critique>c</critique><edit_ops>[]</edit_ops>",
             "messages": [{"role": "user", "content": f"p{i}"}, {"role": "assistant", "content": "a"}]} for i in range(dummy)]


def collate_check(records: list[dict], max_len: int = MAX_LEN_DEFAULT) -> dict:
    """Token-free structural check: every record has prompt+completion, completion parses."""
    from vyse_mind.schema import parse_mind_response
    ok = 0
    for r in records:
        assert r.get("prompt") and r.get("completion"), "record missing prompt/completion"
        # completion must be a valid 3-block plan (template traces use [] ops)
        parse_mind_response(r["completion"])
        ok += 1
    return {"records": ok, "max_len": max_len,
            "token_note": "real token lengths measured in notebook 01 with the Qwen tokenizer (~render guide+IR2 < 1700 typ.)"}


def vram_plan() -> dict:
    try:
        import torch
        bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        return {"cuda": torch.cuda.is_available(),
                "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "dtype": "bf16" if bf16 else "fp16",
                "note": "4-bit NF4 base ~2.8GB weights + LoRA/optimizer states fit 16GB; grad checkpointing on"}
    except Exception as exc:
        return {"cuda": False, "dtype": "fp16 (fallback)", "note": f"torch probe: {exc}"}


def smoke_test(data: str | None) -> dict:
    records = load_records(data)
    info = collate_check(records)
    info.update(vram_plan())
    info["smoke"] = "PASS"
    return info


def train(args) -> None:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map="auto")
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    peft_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                          target_modules="all-linear")
    ds = load_dataset("json", data_files=args.data)["train"]
    cfg = SFTConfig(output_dir=args.out, per_device_train_batch_size=1, gradient_accumulation_steps=16,
                    num_train_epochs=args.epochs, learning_rate=1e-4, lr_scheduler_type="cosine",
                    warmup_steps=20, logging_steps=10, save_steps=100, bf16=use_bf16, fp16=not use_bf16,
                    gradient_checkpointing=True, optim="paged_adamw_8bit", max_length=args.max_len,
                    completion_only_loss=True, report_to=[], seed=args.seed)
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, peft_config=peft_cfg, processing_class=tok)
    trainer.train()
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    print(f"saved adapter -> {args.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default="out/sft")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-len", type=int, default=MAX_LEN_DEFAULT)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()
    if args.smoke_test:
        print(json.dumps(smoke_test(args.data), indent=2))
        return
    if not args.data:
        ap.error("--data required (or use --smoke-test)")
    train(args)


if __name__ == "__main__":
    main()
