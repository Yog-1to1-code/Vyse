"""Local Qwen3-4B runner (MLX on Apple Silicon / llama.cpp / vLLM) - Phase 3+.

Phase 1 has no trained LoRA yet, so this module provides:
  * ``build_prompt(photo_ir, intent)`` - the exact production prompt assembly.
  * ``generate(...)`` - dispatches to whichever local backend is installed,
    and raises a clear error (never fake output) when none is configured.
A stub *model* is never returned: callers must wire a real backend or use
the MCP tools / CLI directly with hand-written plans.
"""
from __future__ import annotations

from pathlib import Path

from vyse_mind.schema import EditPlan, parse_mind_response

_GUIDE = Path(__file__).with_name("read_guide.md")
MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"  # 4-bit MLX/GGUF builds are picked at load time


def read_guide() -> str:
    return _GUIDE.read_text()


def build_prompt(photo_ir: str, intent: str = "[AUTO]") -> list[dict]:
    return [
        {"role": "system", "content": read_guide()},
        {"role": "user", "content": f"Intent: {intent}\n\n{photo_ir}"},
    ]


def generate(photo_ir: str, intent: str = "[AUTO]", *, backend: str = "auto",
             adapter_path: str | None = None, max_tokens: int = 1024) -> EditPlan:
    """Generate + parse a plan via a locally installed backend.

    backend='auto' tries MLX-LM, then llama-cpp-python. Neither installed ->
    RuntimeError with install instructions (training is Phase 3; see training/)."""
    messages = build_prompt(photo_ir, intent)
    text = _run_backend(messages, backend, adapter_path, max_tokens)
    return parse_mind_response(text)


def _run_backend(messages, backend, adapter_path, max_tokens) -> str:
    errors = []
    if backend in ("auto", "mlx"):
        try:
            from mlx_lm import load, generate as mlx_generate

            tok_model, model = load(MODEL_ID, adapter_path=adapter_path) if adapter_path else load(MODEL_ID)
            prompt = tok_model.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            return mlx_generate(model, tok_model, prompt=prompt, max_tokens=max_tokens)
        except Exception as exc:
            errors.append(f"mlx-lm: {exc}")
            if backend == "mlx":
                raise
    if backend in ("auto", "llama.cpp"):
        try:
            from llama_cpp import Llama

            llm = Llama.from_pretrained(repo_id="Qwen/Qwen3-4B-Instruct-2507-GGUF",
                                        filename="*Q4_K_M.gguf", verbose=False)
            out = llm.create_chat_completion(messages=messages, max_tokens=max_tokens, temperature=0.2)
            return out["choices"][0]["message"]["content"]
        except Exception as exc:
            errors.append(f"llama.cpp: {exc}")
            if backend == "llama.cpp":
                raise
    raise RuntimeError(
        "No local Vyse-Mind backend available (" + "; ".join(errors) + "). "
        "Install one: pip install 'vyse[mlx]' (Apple Silicon) or llama-cpp-python, "
        "or drive the brain externally via the MCP inspect_photo/zoom_cell tools."
    )


__all__ = ["MODEL_ID", "read_guide", "build_prompt", "generate"]
