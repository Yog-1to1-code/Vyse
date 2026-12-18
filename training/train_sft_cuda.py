"""Qwen3-4B 4-bit QLoRA SFT for Colab (T4 16GB) / Kaggle (P100, 2xT4).

Design (16GB-safe):
  * NF4 4-bit base (bitsandbytes) + LoRA r=16, alpha=32, all-linear, dropout .05
  * bf16 if torch.cuda.is_bf16_supported() else fp16 (P100/T4-safe)
  * gradient checkpointing, paged_adamw_8bit, seq len 3072 (measured V7 format:
    guide ~0.74k + Photo-IR ~1.1k + completion; pilot p95 2618 / max 2837), eff. batch 16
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
MAX_LEN_DEFAULT = 3072  # locked run_05c from exact BPE on regenerated pilot train: p50=2309 p95=2618 max=2837 (V7 compact format)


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


def find_latest_checkpoint(out_dir) -> Path | None:
    """Latest HF Trainer checkpoint-<step> dir under out_dir (numeric max), or None."""
    from pathlib import Path as _P
    base = _P(out_dir)
    if not base.exists():
        return None
    cands = []
    for d in base.glob("checkpoint-*"):
        try:
            cands.append((int(d.name.split("-", 1)[1]), d))
        except (ValueError, IndexError):
            continue
    return max(cands)[1] if cands else None


def resolve_resume(out_dir, fresh: bool = False) -> dict:
    """Pure resume decision (unit-testable without torch):
    fresh -> start clean; latest checkpoint -> resume it; else None."""
    if fresh:
        return {"resume_from_checkpoint": None, "latest_checkpoint": None, "reason": "fresh"}
    latest = find_latest_checkpoint(out_dir)
    return {"resume_from_checkpoint": str(latest) if latest else None,
            "latest_checkpoint": str(latest) if latest else None,
            "reason": "latest-checkpoint" if latest else "no-checkpoint"}


def make_metrics_callback(out_dir):
    """TrainerCallback appending {step, loss, lr, grad_norm} to <out>/metrics.jsonl.
    Returns None if transformers is unavailable (smoke/CPU paths)."""
    try:
        from transformers import TrainerCallback
    except Exception:
        return None
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)

    class _Metrics(TrainerCallback):
        def on_log(self, args_, state, control, logs=None, **kw):
            if logs:
                row = {"step": state.global_step, **{k: float(v) for k, v in logs.items()
                                                    if isinstance(v, (int, float))}}
                with open(out / "metrics.jsonl", "a") as fh:
                    fh.write(json.dumps(row) + "\n")
        def _clear(self, *a, **kw):
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        on_save = _clear
        on_evaluate = _clear
    return _Metrics()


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


def smoke_test(data: str | None, out_dir: str = "out/sft", fresh: bool = False,
               init_adapter: str | None = None) -> dict:
    records = load_records(data)
    info = collate_check(records)
    info.update(vram_plan())
    info["resume"] = resolve_resume(out_dir, fresh=fresh)
    info["init_adapter"] = init_adapter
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
    resume = resolve_resume(args.out, fresh=args.fresh)
    peft_cfg = None
    if resume["resume_from_checkpoint"]:
        print(f"auto-resuming from {resume['resume_from_checkpoint']}")
    elif args.init_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        print(f"initialising from adapter {args.init_adapter}")
    else:
        peft_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                              target_modules="all-linear")
    ds = load_dataset("json", data_files=args.data)["train"]
    cfg = SFTConfig(output_dir=args.out, per_device_train_batch_size=1, gradient_accumulation_steps=16,
                    num_train_epochs=args.epochs, learning_rate=1e-4, lr_scheduler_type="cosine",
                    warmup_steps=20, logging_steps=10, save_strategy="steps", save_steps=args.save_steps,
                    save_total_limit=args.save_total_limit, bf16=use_bf16, fp16=not use_bf16,
                    gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
                    optim="paged_adamw_8bit", max_length=args.max_len,
                    completion_only_loss=True, report_to=[], seed=args.seed, data_seed=args.seed)
    callbacks = [c for c in [make_metrics_callback(args.out)] if c is not None]
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, peft_config=peft_cfg,
                         processing_class=tok, callbacks=callbacks)
    trainer.train(resume_from_checkpoint=resume["resume_from_checkpoint"] or False)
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
    ap.add_argument("--fresh", action="store_true", help="ignore existing checkpoints in --out")
    ap.add_argument("--init-adapter", default=None, help="initialise LoRA from this adapter dir (e.g. vyse-base for vyse-vision)")
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--save-total-limit", type=int, default=2)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()
    if args.smoke_test:
        print(json.dumps(smoke_test(args.data, out_dir=args.out, fresh=args.fresh,
                                    init_adapter=args.init_adapter), indent=2))
        return
    if not args.data:
        ap.error("--data required (or use --smoke-test)")
    train(args)


if __name__ == "__main__":
    main()
