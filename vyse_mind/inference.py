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

    backend='auto' tries PEFT adapter (if adapter_path given), MLX-LM, then
    llama.cpp GGUF. PEFT path loads our Colab/Kaggle-trained HF LoRA adapter
    (transformers+peft; CUDA/MPS/CPU). GGUF path expects a merged conversion
    (see notebooks/03). No backend -> RuntimeError (never fake output)."""
    messages = build_prompt(photo_ir, intent)
    text = _run_backend(messages, backend, adapter_path, max_tokens)
    return parse_mind_response(text)


def _extract_input_ids(enc):
    """apply_chat_template(return_tensors='pt') returns a tensor on older
    transformers but a BatchEncoding on 5.x — generate() needs the tensor."""
    if hasattr(enc, "input_ids"):
        return enc.input_ids
    if isinstance(enc, dict):
        return enc["input_ids"]
    return enc


def chat_template_kwargs(tok) -> dict:
    """enable_thinking=False — ONLY when the tokenizer's chat template exposes
    that variable (Qwen3 thinking templates); 2507-instruct has no <think>
    block and must not receive it. Shared with training so train/inference
    rendering can never diverge."""
    tmpl = getattr(tok, "chat_template", "") or ""
    return {"enable_thinking": False} if "enable_thinking" in tmpl else {}


def generate_peft(photo_ir: str, intent: str = "[AUTO]", *, adapter_path: str,
                  base_model: str = MODEL_ID, max_tokens: int = 1024) -> EditPlan:
    """Load a trained HF PEFT LoRA adapter (from Colab/Kaggle) and generate a plan."""
    messages = build_prompt(photo_ir, intent)
    return parse_mind_response(_run_peft(messages, adapter_path, base_model, max_tokens))


def _run_peft(messages, adapter_path, base_model, max_tokens) -> str:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base_model)
    if torch.backends.mps.is_available():
        dtype, device = torch.float16, "mps"
    elif torch.cuda.is_available():
        major = torch.cuda.get_device_capability(0)[0]
        dtype = torch.bfloat16 if major >= 8 else torch.float16  # T4 (sm7.5): no native bf16
        device = "cuda"
    else:
        dtype, device = torch.float32, "cpu"
    base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=dtype)
    model = PeftModel.from_pretrained(base, adapter_path).to(device).eval()
    try:
        enc = tok.apply_chat_template(messages, return_tensors="pt", add_generation_prompt=True,
                                      **chat_template_kwargs(tok))
    except TypeError:
        enc = tok.apply_chat_template(messages, return_tensors="pt",
                                      add_generation_prompt=True)
    ids = _extract_input_ids(enc)
    if not torch.is_tensor(ids):
        ids = torch.tensor(ids, dtype=torch.long)
    ids = ids.to(device)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=max_tokens, do_sample=True, temperature=0.2,
                             pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)


def _run_backend(messages, backend, adapter_path, max_tokens) -> str:
    errors = []
    if backend in ("auto", "peft") and adapter_path:
        try:
            return _run_peft(messages, adapter_path, MODEL_ID, max_tokens)
        except Exception as exc:
            errors.append(f"peft: {exc}")
            if backend == "peft":
                raise
    if backend in ("auto", "mlx"):
        try:
            from mlx_lm import load, generate as mlx_generate

            tok_model, model = load(MODEL_ID, adapter_path=adapter_path) if adapter_path else load(MODEL_ID)
            try:
                prompt = tok_model.apply_chat_template(messages, tokenize=False,
                                                       add_generation_prompt=True,
                                                       **chat_template_kwargs(tok_model))
            except TypeError:
                prompt = tok_model.apply_chat_template(messages, tokenize=False,
                                                       add_generation_prompt=True)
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


__all__ = ["MODEL_ID", "read_guide", "build_prompt", "chat_template_kwargs",
           "generate", "generate_peft"]
