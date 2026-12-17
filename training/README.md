# Training pipeline — Colab / Kaggle first (no Mac training)

All LoRA training runs on **Google Colab (T4 16GB)** or **Kaggle (P100 / 2×T4)**.
Nothing heavy is downloaded on the development Mac: neural perception weights,
the Qwen tokenizer, torch training stacks and adapters are fetched/created in
the notebook environment only.

## Notebooks (start here)

| Notebook | Purpose |
|---|---|
| `notebooks/01_vyse_prepare_data.ipynb` | Drive/Kaggle setup, build chat JSONL, inspect real Qwen token lengths |
| `notebooks/02_vyse_train_sft_lora.ipynb` | 4-bit QLoRA SFT (NF4, r16/α32, completion-only loss), adapter zip + inference check |
| `notebooks/03_vyse_train_grpo_rl.ipynb` | GRPO with Vyse-Engine+Critic verifiable rewards, final adapter + GGUF merge notes |

## Streamed, resumable workflow (all stages)

One Drive workspace root per run: `/content/drive/MyDrive/vyse_runs/<run_name>/`
(Colab) or `/kaggle/working/vyse_runs/<run_name>/` (Kaggle).

1. **Stream-compile** (`stream_dataset.py`, or `build_dataset.py --manifest`):
   manifest (small metadata) upfront → per-image HTTP fetch (3 retries,
   exponential backoff) → Photo-IR v2 in memory → bytes discarded. 1-step
   prefetch queue (2 workers) overlaps download with GPU Eye. Outputs are
   append-only `dataset_train.jsonl`/`dataset_val.jsonl` + `checkpoint_state.sqlite`
   (flush+fsync every 25) + optional 512px JPEG previews for GRPO. Hash split
   95/5 by image ID; failures → `failed_ids.jsonl`. Re-runs skip processed IDs.
2. **Distill** (`distill_critiques.py`): same resume-by-ID sqlite checkpointing.
3. **SFT/GRPO**: Trainer checkpoints in `<run>/sft_checkpoints|grpo_checkpoints`
   (`save_steps=50`, `save_total_limit=2`, auto-resume latest unless `--fresh`),
   `--init-adapter` for LoRA-2-from-LoRA-1, disk preflight (<2GB warning),
   `metrics.jsonl` on Drive. See notebook cells.

## Scripts (notebooks are thin wrappers around these)

1. **Parse** — `parse_xmp.py` (Lightroom/Darktable sidecars → ops),
   `parse_fivek.py` (FiveK/PlayRaw stacks → JSONL, seeded 50/50 `[AUTO]` dropout).
2. **Optional teacher distillation** — `distill_critiques.py`
   (`--dry-run` needs no key/network; resume-on-interrupt JSONL cache;
   OpenAI-compatible endpoints incl. Gemini-compatible gateways).
3. **Build SFT data** — `build_dataset.py`: chat JSONL
   (`messages=[system=Read Guide, user=Intent+Photo-IR v2, assistant=<vision>/<critique>/<edit_ops>]`
   plus `prompt`/`completion` text fields), train/val split.
4. **SFT** — `train_sft_cuda.py`: transformers+peft+bitsandbytes NF4 QLoRA via
   TRL `SFTTrainer`, bf16/fp16 auto-detect (`torch.cuda.is_bf16_supported()`),
   gradient checkpointing, `paged_adamw_8bit`, `completion_only_loss=True`.
   `--smoke-test` validates collation on CPU with no GPU/downloads/deps.
5. **GRPO** — `train_grpo_cuda.py`: TRL `GRPOTrainer`, reward =
   `0.4·physics + 0.3·separation + 0.3·target-alignment − penalties`
   computed by rendering candidate plans through Vyse-Engine (512px preview)
   and scoring with Vyse-Critic. `--smoke-test` checks the reward fn on CPU.

## Hardware envelope (16GB VRAM)

Qwen3-4B NF4 ≈ 2.8GB weights; LoRA r16 optimizer states + activations with
grad-checkpointing and effective batch 16 (1×16 accumulation) fit comfortably.
Seq len 2048 covers Read Guide + Photo-IR v2 (<650 tok) + completion.

## Local inference with a trained adapter

Download the adapter zip from Drive/Kaggle, then on the Mac:

```python
from vyse_mind.inference import generate_peft   # transformers+peft, MPS/CPU
plan = generate_peft(photo_ir, "[AUTO]", adapter_path="path/to/adapter")
```

Or merge to GGUF (notebook 03, last cell) and use `backend="llama.cpp"`.

`mlx_lora_config.yaml` is retained for reference only — MLX training is no
longer the supported path.
