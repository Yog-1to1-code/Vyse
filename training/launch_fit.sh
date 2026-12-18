#!/usr/bin/env bash
# Vyse FiveK fit launcher — ALL environment must be exported BEFORE python
# starts (glibc reads MALLOC_ARENA_MAX and Arrow reads its pool env at
# process init; setting them from inside Python is too late for the main
# process). Usage:  bash training/launch_fit.sh --out ... --limit 500 ...
set -euo pipefail

export MALLOC_ARENA_MAX=2
export ARROW_DEFAULT_MEMORY_POOL=system
export HF_HUB_DISABLE_XET=1

# HF_TOKEN resolution: existing env vars win, else token file (Mac-style
# ~/.config/colab-cli/hf_token, or $HF_TOKEN_FILE override). Never echoed.
if [ -z "${HF_TOKEN:-}" ]; then
  for f in "${HF_TOKEN_FILE:-}" "$HOME/.config/colab-cli/hf_token" "/content/hf_token"; do
    if [ -n "$f" ] && [ -f "$f" ]; then
      HF_TOKEN="$(cat "$f")"
      export HF_TOKEN
      break
    fi
  done
fi

cd "$(dirname "$0")/.."   # repo root (this script lives in training/)
exec python3 -u training/fit_fivek_v2.py "$@"
