# Training pipeline (Phase 2–3)

1. **Dataset** — `parse_fivek.py` converts FiveK/PlayRaw `.xmp` sidecars to
   Vyse `edit_ops` JSONL with 50/50 `[AUTO]` intent dropout (seeded).
2. **Critique distillation** — run a teacher model over
   `(Photo-IR_before, edit_ops, Photo-IR_after)` to synthesise grounded
   `<vision>`/`<critique>` text citing grid cells (offline, one pass).
   Output joins the JSONL as the SFT completion.
3. **SFT** — `mlx_lm lora` with `mlx_lora_config.yaml` (Qwen3-4B 4-bit,
   rank 16, alpha 32 ⇒ scale 2.0, `mask_prompt: true`, all-linear).
   Prepare chat data: system = `vyse_mind/read_guide.md`, user =
   `Intent: …\n\n<Photo-IR>`, assistant = `<vision>…<edit_ops>`.
4. **GRPO/DAPO** — sample N plans/photo, render with Vyse-Engine,
   recompile Photo-IR_after, reward
   `R = 0.4·physics + 0.3·separation + 0.3·aesthetic`
   (physics/separation are the Critic's deterministic terms).
   Not runnable until step 3 produces an adapter — by design, no fake loop.
