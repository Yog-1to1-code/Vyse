"""GRPO closed-loop RL: Vyse-Engine + Vyse-Critic as the verifiable reward.

Reward per completion (deterministic, no learned RM) — Schema v2
multiplicative gating:
  invalid plan            -> -1.0
  P_smudge >= 0.9         -> -1.0  (hard veto, immediate)
  otherwise               -> R = R_quality * (1 - P_smudge) * (1 - P_band) * (1 - P_clip)
  with R_quality = 0.4 * physics_score (1 - min(penalty,1))
                 + 0.3 * separation_score     (critic sep_after, capped /0.5;
                                               computed only after the smudge gate)
                 + 0.3 * target_alignment     (1 - L1(mean Lab render, target render)/2,
                                               or sep-based fallback when no target ops)
Rendering/scoring at 512px preview for speed. TRL GRPOTrainer calls
`reward_function(prompts, completions, completion_ids/…, **extra)`; ours also
accepts plain completion strings for the smoke test.

--smoke-test: tiny synthetic photo + dummy completions (one valid, one broken
JSON) -> rewards must be finite with valid > invalid. No GPU/downloads needed
(trl/peft imported lazily only for the real run).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
PREVIEW = 512


def _render_preview(linear_img: np.ndarray, ops) -> np.ndarray:
    from vyse_engine.renderer import apply_ops
    return apply_ops(linear_img, ops)


def reward_for_ops(ops, before_linear: np.ndarray, target_ops=None) -> float:
    from vyse_critic.physics import analyze_images
    from vyse_mind.schema import EditOp
    try:
        parsed = [o if isinstance(o, EditOp) else EditOp(**o) for o in (ops or [])]
    except Exception:
        return -1.0
    rendered = _render_preview(before_linear, parsed)
    if not np.isfinite(rendered).all():
        return -1.0
    rep = analyze_images(before_linear, rendered)
    # Schema-v2 hard veto: a strong smudge zeroes the reward outright.
    if rep.smudge >= 0.9:
        return -1.0
    gated = ("smudge", "smooth_region_banding", "highlight_clipping", "shadow_clipping")
    physics = 1.0 - min(sum(i.severity for i in rep.issues if i.kind not in gated), 1.0)
    # separation bonus is computed only after the smudge gate (above)
    separation = float(np.clip(rep.separation_after / 0.5, 0.0, 1.0))
    if target_ops:
        from vyse_eye.oklab import linear_srgb_to_oklab
        target = _render_preview(before_linear, [o if hasattr(o, "op") else EditOp(**o) for o in target_ops])
        a = linear_srgb_to_oklab(np.clip(rendered, 0, None)).reshape(-1, 3).mean(axis=0)
        b = linear_srgb_to_oklab(np.clip(target, 0, None)).reshape(-1, 3).mean(axis=0)
        align = float(np.clip(1.0 - np.abs(a - b).sum() / 2.0, 0.0, 1.0))
    else:
        align = separation
    r_quality = 0.4 * physics + 0.3 * separation + 0.3 * align
    p_band = min(sum(i.severity for i in rep.issues if i.kind == "smooth_region_banding"), 1.0)
    p_clip = min(sum(i.severity for i in rep.issues
                     if i.kind in ("highlight_clipping", "shadow_clipping")), 1.0)
    return float(r_quality * (1.0 - rep.smudge) * (1.0 - p_band) * (1.0 - p_clip))


def _load_before_linear(image_path, preview_root=None):
    """Preview (loose previews/<id>_in.jpg OR tarred previews_*.tar member)
    -> linear float32 at PREVIEW px, or None. ``image_path`` may be an exact
    file, a bare sample id/stem, or a stale loose-era path (basename wins,
    searched in loose dirs + tar archives via training.preview_store)."""
    from vyse_eye.image_io import downscale_area, load_linear_float32
    from training.preview_store import load_preview_linear
    p = str(image_path)
    from pathlib import Path as _P
    if _P(p).exists():
        return downscale_area(load_linear_float32(p), PREVIEW)
    lin = load_preview_linear(preview_root, p, hint_path=p)
    return downscale_area(lin, PREVIEW) if lin is not None else None


def compute_rewards(completions, image_paths=None, before_linears=None, target_ops_list=None,
                    preview_root=None, **_kw) -> list[float]:
    """TRL-compatible reward entry point. Resolves preview images per sample
    from loose preview dirs or previews_*.tar archives (preview_store);
    ``preview_root``/env VYSE_PREVIEW_ROOT optionally pin the search root."""
    import os
    from vyse_mind.schema import parse_mind_response
    preview_root = preview_root or os.environ.get("VYSE_PREVIEW_ROOT")
    out = []
    for i, comp in enumerate(completions):
        try:
            plan = parse_mind_response(comp if isinstance(comp, str) else str(comp))
        except Exception:
            out.append(-1.0)
            continue
        if before_linears is not None:
            before = before_linears[i]
        elif image_paths is not None and image_paths[i]:
            before = _load_before_linear(image_paths[i], preview_root=preview_root)
            if before is None:
                out.append(-1.0)
                continue
        else:
            out.append(-1.0)
            continue
        target = target_ops_list[i] if target_ops_list else None
        out.append(reward_for_ops(plan.edit_ops, before, target))
    return out


def disk_preflight(path: str | Path = ".") -> dict:
    """Free-space check on the (Drive) mount; warns loudly below 2GB."""
    import shutil
    from pathlib import Path as _P
    probe = _P(path)
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(str(probe))
    free_gb = usage.free / (1024 ** 3)
    warn = free_gb < 2.0
    msg = (f"WARNING: only {free_gb:.2f}GB free at {path} (<2GB) — checkpoints "
           f"(save_total_limit=2) may still fill Drive; free space or change --out") if warn else \
          f"disk ok: {free_gb:.1f}GB free at {path}"
    print(msg)
    return {"path": str(path), "free_gb": round(free_gb, 3), "warn_below_2gb": warn}


def smoke_test(out_dir: str = "out/grpo", fresh: bool = False, init_adapter: str | None = None) -> dict:
    from vyse_eye.image_io import downscale_area
    img = np.zeros((64, 64, 3), np.float32)
    img[:, :] = [0.30, 0.40, 0.62]
    img[20:44, 20:44] = [0.80, 0.52, 0.32]
    from vyse_eye.oklab import srgb_to_linear
    before = downscale_area(srgb_to_linear(img), PREVIEW)
    good = ('<vision>lift shadows</vision><critique>dark</critique>'
            '<edit_ops>[{"op":"exposure","ev":0.2},{"op":"tone_curve","shadows":0.2}]</edit_ops>')
    bad = '<vision>x</vision><critique>y</critique><edit_ops>not json</edit_ops>'
    rewards = compute_rewards([good, bad], before_linears=[before, before])
    assert all(np.isfinite(rewards)) and rewards[0] > rewards[1], rewards
    from training.train_sft_cuda import resolve_resume
    return {"rewards": [round(r, 4) for r in rewards], "smoke": "PASS",
            "disk": disk_preflight("."), "resume": resolve_resume(out_dir, fresh=fresh),
            "init_adapter": init_adapter}


def train(args) -> None:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import GRPOConfig, GRPOTrainer

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
                             bnb_4bit_use_double_quant=True)
    disk_preflight(args.out)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map="auto")
    from training.train_sft_cuda import make_metrics_callback, resolve_resume
    resume = resolve_resume(args.out, fresh=args.fresh)
    init_adapter = args.init_adapter or args.adapter
    peft_cfg = None
    if resume["resume_from_checkpoint"]:
        print(f"auto-resuming from {resume['resume_from_checkpoint']}")
    elif init_adapter:
        model = PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
        print(f"initialising from adapter {init_adapter}")
    else:
        peft_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                              task_type="CAUSAL_LM", target_modules="all-linear")
    ds = load_dataset("json", data_files=args.data)["train"]
    cfg = GRPOConfig(output_dir=args.out, per_device_train_batch_size=4, gradient_accumulation_steps=8,
                     num_generations=args.num_generations, max_completion_length=384,
                     learning_rate=1e-5, bf16=use_bf16, fp16=not use_bf16,
                     gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
                     optim="paged_adamw_8bit", report_to=[], seed=args.seed, data_seed=args.seed,
                     save_strategy="steps", save_steps=args.save_steps,
                     save_total_limit=args.save_total_limit, logging_steps=5)
    callbacks = [c for c in [make_metrics_callback(args.out)] if c is not None]
    trainer = GRPOTrainer(model=model, args=cfg, train_dataset=ds, reward_funcs=[compute_rewards],
                          peft_config=peft_cfg, processing_class=tok, callbacks=callbacks)
    trainer.train(resume_from_checkpoint=resume["resume_from_checkpoint"] or False)
    trainer.save_model(args.out)
    print(f"saved GRPO adapter -> {args.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--adapter", default=None, help="SFT adapter dir (alias of --init-adapter)")
    ap.add_argument("--init-adapter", default=None, help="initialise LoRA from this adapter dir")
    ap.add_argument("--fresh", action="store_true", help="ignore existing checkpoints in --out")
    ap.add_argument("--out", default="out/grpo")
    ap.add_argument("--num-generations", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--save-total-limit", type=int, default=2)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()
    if args.smoke_test:
        print(json.dumps(smoke_test(out_dir=args.out, fresh=args.fresh,
                                    init_adapter=args.init_adapter or args.adapter), indent=2, default=str))
        return
    if not args.data:
        ap.error("--data required (or use --smoke-test)")
    train(args)


if __name__ == "__main__":
    main()
