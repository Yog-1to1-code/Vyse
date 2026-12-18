#!/usr/bin/env bash
# Vyse LoRA-1 SFT launcher — environment exported BEFORE python starts
# (malloc arena / HF hub behaviour are process-init settings). Usage:
#   bash training/launch_sft.sh --data <dataset_train.jsonl> \
#       --val-data <dataset_val.jsonl> --out <lora1 dir> \
#       --expect-train 3747 --expect-val 425 [--preflight-only | --max-steps 15]
set -euo pipefail

export MALLOC_ARENA_MAX=2
export HF_HUB_DISABLE_XET=1

# HF_TOKEN resolution: existing env vars win, else token file. Never echoed.
if [ -z "${HF_TOKEN:-}" ] && [ -z "${HUGGINGFACE_HUB_TOKEN:-}" ]; then
  for f in "${HF_TOKEN_FILE:-}" "$HOME/.config/colab-cli/hf_token" "/content/hf_token"; do
    if [ -n "$f" ] && [ -f "$f" ]; then
      HF_TOKEN="$(cat "$f")"
      export HF_TOKEN
      break
    fi
  done
fi

cd "$(dirname "$0")/.."   # repo root (this script lives in training/)
exec python3 -u training/train_sft_cuda.py "$@"
