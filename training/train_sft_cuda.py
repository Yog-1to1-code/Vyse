"""Qwen3-4B 4-bit QLoRA SFT for Colab (T4 16GB) / Kaggle (P100, 2xT4).

Design (16GB-safe, T4-first):
  * NF4 4-bit base (bitsandbytes, double quant) + explicit-target LoRA
    r=16, alpha=32, dropout .05 (q/k/v/o/gate/up/down projections)
  * precision by CUDA capability: sm<8 (Turing T4/P100) -> fp16 only
    (bf16=False, fp16=True, bnb compute fp16); sm>=8 -> bf16.
    SDPA attention (no FlashAttention-2 dependency), fallback eager.
  * gradient checkpointing (use_reentrant=False), paged_adamw_8bit,
    per_device_train_batch_size=1 x grad_accum 16 (effective batch 16),
    seq len 3072 (locked: exact V7 BPE train p50=2306 p95=2632 max=2921)

Tokenization (completion-only loss):
  Examples are built from the records' `messages` using the tokenizer's own
  chat template — the SAME rendering path as vyse_mind.inference at runtime
  (``apply_chat_template(messages[:-1], add_generation_prompt=True)`` for the
  prompt, full conversation for the target). Prompt tokens (system
  READ_GUIDE + user Photo-IR + generation header) get label -100; only the
  assistant completion (<vision>/<critique>/<edit_ops> + <|im_end|>) trains.
  Over-long examples (>max_len) FAIL LOUDLY — never truncated.

Pre-flight (--preflight-only, or automatically at train start, BEFORE any
model weights load): Drive free >=5GB at --out, HF_TOKEN present in env
(never printed), train/val JSONL readable + rows parse as valid plans,
first + longest samples tokenize <=3072 with non-zero completion tokens.

--smoke-test: token-free structural check on CPU (no GPU, no
peft/trl/bitsandbytes, no downloads).
Full run:  bash training/launch_sft.sh --data ... --val-data ... --out ...
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MAX_LEN_DEFAULT = 3072  # locked from exact Qwen3 BPE on final V7 train: p50=2306 p95=2632 max=2921; val max=2879
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.0  # 0 required for Unsloth fast LoRA kernels; also used on liger bench path
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
GRAD_CLIP = 1.0
# Hard-abort ceilings (Phase-2 GPU run rules)
ABORT_VMRSS_GB = 10.5
ABORT_VRAM_GB = 14.8
ABORT_GRAD_NORM = 50.0
ABORT_STALL_S = 300.0
MIN_FREE_GB = 5.0


# --------------------------------------------------------------------------- #
# Pure helpers (no torch/transformers imports — unit-testable on the Mac)
# --------------------------------------------------------------------------- #
def lora_config_dict() -> dict:
    return {"r": LORA_R, "lora_alpha": LORA_ALPHA, "lora_dropout": LORA_DROPOUT,
            "bias": "none", "task_type": "CAUSAL_LM", "target_modules": list(TARGET_MODULES)}


def select_precision(cuda_major: int | None) -> str:
    """'bf16' only where the silicon has native bf16 (sm>=8); else 'fp16'.
    T4/P100 are sm7.5 -> fp16 (bf16=False). None (unknown/CPU) -> fp16."""
    return "bf16" if (cuda_major is not None and cuda_major >= 8) else "fp16"


UNSLOTH_MODEL = "unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit"


def resolve_backend(backend: str, cuda_available: bool, no_quant: bool) -> str:
    """auto -> unsloth on CUDA (2-3x T4 speedup), plain on CPU/tiny path.
    Explicit unsloth/plain honored (except no_quant tiny-CPU always plain)."""
    if no_quant:
        return "plain"
    if backend == "unsloth":
        return "unsloth"
    if backend == "plain":
        return "plain"
    return "unsloth" if cuda_available else "plain"


class LengthGroupedBatchSampler:
    """Length-sorted micro-batches with batch-level shuffle (zero padding
    waste without transformers' group_by_length): sort indices by token
    length desc, chunk into batches of batch_size, shuffle batch order
    per epoch (set_epoch). Pure python — unit-testable without torch."""

    def __init__(self, lengths, batch_size: int = 4, seed: int = 42):
        self.lengths = list(lengths)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self):
        return -(-len(self.lengths) // self.batch_size)

    def __iter__(self):
        import random
        order = sorted(range(len(self.lengths)), key=lambda i: -self.lengths[i])
        batches = [order[i:i + self.batch_size] for i in range(0, len(order), self.batch_size)]
        random.Random(self.seed + self.epoch).shuffle(batches)
        return iter(batches)


def span_cross_entropy(hidden, labels, weight, bias=None, reduction: str = "mean"):
    """Completion-span lm_head loss: shift hidden/labels, select only
    positions whose label != -100, apply lm_head ONLY there (never
    materializes full-sequence 151k-vocab logits for prompt tokens).
    Numerically equal to full CE masked to the same positions."""
    import torch
    import torch.nn.functional as F
    shift_hidden = hidden[:, :-1]
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    sel = shift_hidden[mask]
    logits = sel @ weight.t()
    if bias is not None:
        logits = logits + bias
    return F.cross_entropy(logits.float(), shift_labels[mask], reduction=reduction)


def training_kwargs(out_dir, epochs: float = 2.0, max_steps: int = 0,
                    precision: str = "fp16", save_steps: int = 50,
                    save_total_limit: int = 3, seed: int = 42,
                    learning_rate: float = 1e-4, per_device_bs: int = 1,
                    grad_accum: int = 16, use_liger: bool = False,
                    grad_ckpt: bool = True, optim: str = "paged_adamw_8bit") -> dict:
    """TrainingArguments kwargs (pure dict; applied in train())."""
    kw = dict(
        output_dir=str(out_dir),
        per_device_train_batch_size=int(per_device_bs),
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=int(grad_accum),
        group_by_length=True,
        num_train_epochs=float(epochs),
        learning_rate=float(learning_rate),
        lr_scheduler_type="cosine",
        warmup_steps=20,
        max_grad_norm=GRAD_CLIP,
        logging_steps=10,
        save_strategy="steps",
        save_steps=int(save_steps),
        save_total_limit=int(save_total_limit),
        eval_strategy="steps",
        eval_steps=int(save_steps),
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_best=False,
        bf16=(precision == "bf16"),
        fp16=(precision == "fp16"),
        gradient_checkpointing=bool(grad_ckpt),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim=optim,
        report_to=[],
        seed=int(seed),
        data_seed=int(seed),
        remove_unused_columns=False,
        dataloader_num_workers=0,
        prediction_loss_only=True,  # eval never materializes full-vocab logits (VRAM)
        use_liger_kernel=bool(use_liger),
    )
    if max_steps and int(max_steps) > 0:
        kw["max_steps"] = int(max_steps)
    return kw


def adapt_training_kwargs(kw: dict, param_names) -> dict:
    """Rename/drop TrainingArguments keys across transformers versions
    (verified on 5.24.1: greater_is_best -> greater_is_better; older:
    eval_strategy -> evaluation_strategy). Unknown-to-this-version keys
    among the renamed set are dropped; everything else passes through."""
    kw = dict(kw)
    renames = {"greater_is_best": "greater_is_better", "eval_strategy": "evaluation_strategy"}
    for old, new in renames.items():
        if old in kw:
            if new in param_names:
                kw[new] = kw.pop(old)
            elif old not in param_names:
                kw.pop(old)
    if "prediction_loss_only" in kw and "prediction_loss_only" not in param_names:
        kw.pop("prediction_loss_only")  # older transformers: eval logits risk noted, accept
    if "use_liger_kernel" in kw and "use_liger_kernel" not in param_names:
        kw.pop("use_liger_kernel")
    if "group_by_length" in kw and "group_by_length" not in param_names:
        kw.pop("group_by_length")  # removed in transformers 5.x (length grouping gone)
    return kw


def chat_template_kwargs(tokenizer) -> dict:
    """Delegate to vyse_mind.inference (single source of truth, shared with
    runtime generation so train/inference rendering cannot diverge)."""
    from vyse_mind.inference import chat_template_kwargs as _shared
    return _shared(tokenizer)


def _as_id_list(ids) -> list[int]:
    """Normalize apply_chat_template returns across transformers versions:
    plain list, BatchEncoding {'input_ids': [...]}, batched [[...]], tensor."""
    if hasattr(ids, "input_ids"):  # transformers BatchEncoding (Mapping, not dict)
        ids = ids.input_ids
    elif isinstance(ids, dict):
        ids = ids.get("input_ids", [])
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    ids = list(ids)
    if ids and isinstance(ids[0], (list, tuple)):
        ids = list(ids[0])
    return [int(x) for x in ids]


def _render_ids(tokenizer, messages, add_generation_prompt: bool) -> list[int]:
    kw = chat_template_kwargs(tokenizer)
    try:
        ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=add_generation_prompt, **kw)
    except TypeError:
        ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=add_generation_prompt)
    return _as_id_list(ids)


def build_example(record: dict, tokenizer, max_len: int = MAX_LEN_DEFAULT) -> dict:
    """Tokenize one chat record into input_ids/labels with completion-only loss.

    Prompt = chat-template(messages[:-1], add_generation_prompt=True) — exactly
    what inference sees. Target = chat-template(full messages) — the prompt ids
    must be an exact prefix; the remainder (completion + <|im_end|>) is unmasked.
    """
    messages = record.get("messages")
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError("record needs messages ending with an assistant turn "
                         "(prompt/completion text fields are legacy and unused)")
    completion = messages[-1].get("content") or ""
    if not completion.strip():
        raise ValueError("empty assistant completion")
    if record.get("completion") and record["completion"] != completion:
        raise ValueError("record['completion'] disagrees with messages[-1] content")
    prompt_ids = _render_ids(tokenizer, messages[:-1], add_generation_prompt=True)
    full_ids = _render_ids(tokenizer, messages, add_generation_prompt=False)
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("chat-template boundary mismatch: prompt ids are not a "
                         "prefix of full ids (cannot mask safely)")
    if len(full_ids) > max_len:
        raise ValueError(f"example token length {len(full_ids)} > max_len {max_len} "
                         "(refusing to truncate completion)")
    n_completion = len(full_ids) - len(prompt_ids)
    if n_completion <= 0:
        raise ValueError("zero completion tokens after masking")
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids, "labels": labels,
            "n_prompt": len(prompt_ids), "n_completion": n_completion}


class SFTTokenDataset:
    """Pre-tokenized list dataset (torch-free container of token dicts)."""

    def __init__(self, records, tokenizer, max_len: int = MAX_LEN_DEFAULT):
        self.examples = [build_example(r, tokenizer, max_len) for r in records]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        return self.examples[i]


def collate_fn(batch, pad_id: int) -> dict:
    """Right-pad a batch of tokenized examples; pads never train (label -100).
    Returns torch tensors when torch is available (transformers 5.x Trainer's
    custom-collator path does not convert lists), else plain lists."""
    maxlen = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, attn = [], [], []
    for b in batch:
        n = len(b["input_ids"])
        input_ids.append(list(b["input_ids"]) + [pad_id] * (maxlen - n))
        labels.append(list(b["labels"]) + [-100] * (maxlen - n))
        attn.append([1] * n + [0] * (maxlen - n))
    try:
        import torch
        return {"input_ids": torch.tensor(input_ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
                "attention_mask": torch.tensor(attn, dtype=torch.long)}
    except Exception:
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attn}


def telemetry_violations(*, loss=None, grad_norm=None, vmrss_gb=None, vram_gb=None,
                         stall_s=None) -> list[str]:
    """Pure hard-abort check; empty list = healthy."""
    out = []
    if loss is not None and (not math.isfinite(float(loss))):
        out.append(f"non-finite loss {loss}")
    if grad_norm is not None and math.isfinite(grad_norm) and float(grad_norm) > ABORT_GRAD_NORM:
        out.append(f"grad_norm explosion {float(grad_norm):.1f} > {ABORT_GRAD_NORM}")
    if vmrss_gb is not None and float(vmrss_gb) > ABORT_VMRSS_GB:
        out.append(f"VmRSS {float(vmrss_gb):.2f}GB > {ABORT_VMRSS_GB}GB")
    if vram_gb is not None and float(vram_gb) > ABORT_VRAM_GB:
        out.append(f"VRAM {float(vram_gb):.2f}GB > {ABORT_VRAM_GB}GB")
    if stall_s is not None and float(stall_s) > ABORT_STALL_S:
        out.append(f"stall {float(stall_s):.0f}s > {ABORT_STALL_S:.0f}s")
    return out


def _vmrss_gb() -> float | None:
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / (1024 * 1024)
    except Exception:
        return None
    return None


def _free_gb(path) -> float:
    probe = Path(path)
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return shutil.disk_usage(str(probe)).free / (1024 ** 3)


class PreflightError(RuntimeError):
    pass


def load_records(path: str | None, dummy: int = 8) -> list[dict]:
    if path and Path(path).exists():
        return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    return [{"prompt": f"user prompt {i}", "completion": "<vision>v</vision><critique>c</critique><edit_ops>[]</edit_ops>",
             "messages": [{"role": "system", "content": "GUIDE"},
                          {"role": "user", "content": f"p{i}"},
                          {"role": "assistant", "content": "<vision>v</vision><critique>c</critique><edit_ops>[]</edit_ops>"}]} for i in range(dummy)]


def _record_chars(r: dict) -> int:
    return sum(len(m.get("content") or "") for m in (r.get("messages") or []))


def select_records(records, limit: int = 0, include_longest: bool = True) -> list:
    """Deterministic subset for smoke/eval-cost control: evenly spaced rows,
    always including the longest (worst-case seq len -> VRAM bound) record.
    limit<=0 or >=len returns the records unchanged."""
    n = len(records)
    if not limit or limit <= 0 or limit >= n:
        return list(records)
    idx = {round(i * (n - 1) / max(1, limit - 1)) if limit > 1 else 0 for i in range(limit)}
    if include_longest:
        idx.add(max(range(n), key=lambda i: _record_chars(records[i])))
    return [records[i] for i in sorted(idx)]


def validate_completion(record: dict, text: str) -> None:
    """Validate an assistant completion in v7 (3-block) or v8 (bare ops JSON)
    form, dispatched by record['format'] with content sniffing fallback."""
    from vyse_mind.schema import parse_mind_response, parse_v8_response
    fmt = record.get("format")
    if fmt == "v8" or (fmt is None and str(text).lstrip().startswith(("[", "{"))):
        parse_v8_response(text)
    else:
        parse_mind_response(text)


def validate_records(records, name: str) -> None:
    """Structural + schema validation of every record (token-free)."""
    for i, r in enumerate(records):
        msgs = r.get("messages") or []
        roles = [m.get("role") for m in msgs]
        if roles != ["system", "user", "assistant"]:
            raise PreflightError(f"{name}[{i}] bad message roles {roles} (want system/user/assistant)")
        validate_completion(r, msgs[-1]["content"])  # raises ValueError on invalid plan


def preflight(data_path, val_path, out_dir, tokenizer=None, max_len: int = MAX_LEN_DEFAULT,
              expect_train: int | None = None, expect_val: int | None = None,
              min_free_gb: float = MIN_FREE_GB, env=None) -> dict:
    """Fail-fast gate BEFORE any model weights load (<5s target). Raises
    PreflightError listing the first failure; never prints secrets."""
    env = os.environ if env is None else env
    problems = []
    free = _free_gb(out_dir)
    if free < min_free_gb:
        problems.append(f"only {free:.1f}GB free at {out_dir} (<{min_free_gb}GB)")
    if not (env.get("HF_TOKEN") or env.get("HUGGINGFACE_HUB_TOKEN")):
        problems.append("HF_TOKEN missing from worker env")
    loaded = {}
    for name, path, expect in (("train", data_path, expect_train), ("val", val_path, expect_val)):
        if not path:
            if name == "train":
                problems.append("no --data path given")
            continue
        p = Path(path)
        if not p.exists():
            problems.append(f"{name} dataset not found: {path}")
            continue
        try:
            recs = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        except Exception as exc:
            problems.append(f"{name} dataset unreadable: {exc}")
            continue
        if expect is not None and len(recs) != expect:
            problems.append(f"{name} rows {len(recs)} != expected {expect}")
        try:
            validate_records(recs, name)
        except Exception as exc:
            problems.append(f"{name} validation failed: {exc}")
            continue
        loaded[name] = recs
    token_info = {}
    if tokenizer is not None and loaded:
        for name, recs in loaded.items():
            order = sorted(recs, key=_record_chars, reverse=True)
            candidates = [recs[0]] + [r for r in order[:3] if r is not recs[0]]
            for j, rec in enumerate(candidates):
                try:
                    ex = build_example(rec, tokenizer, max_len)
                except Exception as exc:
                    problems.append(f"{name} tokenization[{j}] failed: {exc}")
                    continue
                token_info.setdefault(name, []).append(
                    {"total": len(ex["input_ids"]), "completion": ex["n_completion"]})
                if ex["n_completion"] <= 0:
                    problems.append(f"{name} tokenization[{j}]: zero completion tokens")
    if problems:
        raise PreflightError("PREFLIGHT FAIL: " + "; ".join(problems))
    return {"free_gb": round(free, 2), "hf_token_present": True,
            "rows": {k: len(v) for k, v in loaded.items()}, "token_samples": token_info,
            "max_len": max_len, "preflight": "PASS"}


def full_token_audit(split_records: dict, tokenizer, max_len: int = MAX_LEN_DEFAULT) -> dict:
    """Tokenize EVERY row of every split (CPU, ~15s for 4,172 rows):
    max length, rows over max_len, zero-completion rows, EOS (<|im_end|>)
    attached at every completion end, and prompt-id parity with
    vyse_mind.inference.build_prompt on the first row of the first split."""
    eos_id = None
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        try:
            eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        except Exception:
            eos_id = None
    if eos_id is None:
        eos_id = getattr(tokenizer, "eos_token_id", None)
    out = {}
    bad = []
    for name, records in split_records.items():
        lens, over, zero_comp, eos_bad = [], 0, 0, 0
        for i, r in enumerate(records):
            ex = build_example(r, tokenizer, max_len=10 ** 9)  # measure, don't raise yet
            lens.append(len(ex["input_ids"]))
            if len(ex["input_ids"]) > max_len:
                over += 1; bad.append(f"{name}[{i}] len {len(ex['input_ids'])} > {max_len}")
            if ex["n_completion"] <= 0:
                zero_comp += 1; bad.append(f"{name}[{i}] zero completion tokens")
            # chat template ends "<|im_end|>\n": EOS must be in the final 2 tokens
            if eos_id is not None and eos_id not in ex["input_ids"][-2:]:
                eos_bad += 1; bad.append(f"{name}[{i}] completion does not end with <|im_end|>")
        out[name] = {"rows": len(records), "max_len": max(lens) if lens else 0,
                     "over_max": over, "zero_completion": zero_comp, "eos_bad": eos_bad}
    # prompt parity vs runtime inference on first row
    prompt_match = None
    first = next((r for recs in split_records.values() if recs for r in recs[:1]), None)
    if first is not None:
        from vyse_mind.inference import build_prompt
        user = first["messages"][1]["content"]
        ir = user.split("\n\n", 1)[1] if "\n\n" in user else user
        inf_msgs = build_prompt(ir, first.get("intent") or "[AUTO]")
        inf_ids = _render_ids(tokenizer, inf_msgs, add_generation_prompt=True)
        ex_ids = _render_ids(tokenizer, first["messages"][:-1], add_generation_prompt=True)
        prompt_match = (inf_ids == ex_ids)
        if not prompt_match:
            bad.append("prompt ids != vyse_mind.inference.build_prompt rendering on sample row")
    out["prompt_matches_inference"] = prompt_match
    out["audit"] = "FAIL" if bad else "PASS"
    out["problems"] = bad[:20]
    return out


def collate_check(records: list[dict], max_len: int = MAX_LEN_DEFAULT) -> dict:
    """Token-free structural check: every record has system/user/assistant
    messages ending in a valid plan (v7 3-block or v8 bare ops JSON)."""
    ok = 0
    for r in records:
        msgs = r.get("messages") or []
        assert [m.get("role") for m in msgs] == ["system", "user", "assistant"], \
            "record messages must be [system, user, assistant]"
        validate_completion(r, msgs[-1]["content"])
        if r.get("completion") and r["completion"] != msgs[-1]["content"]:
            raise AssertionError("record['completion'] disagrees with messages[-1]")
        ok += 1
    return {"records": ok, "max_len": max_len,
            "token_note": "real token lengths via --preflight-only (tokenizer) or measured V7 BPE train max=2921"}


def find_latest_checkpoint(out_dir) -> Path | None:
    """Latest HF Trainer checkpoint-<step> dir under out_dir (numeric max), or None."""
    base = Path(out_dir)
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


def make_telemetry_callback(out_dir):
    """One TELEMETRY line every logging step (10) + metrics.jsonl + hard aborts.
    Returns None if transformers is unavailable."""
    try:
        from transformers import TrainerCallback
    except Exception:
        return None
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)

    class _Telemetry(TrainerCallback):
        def __init__(self):
            self.t0 = time.time()
            self.last_step_t = time.time()
            self.last_log_step = 0
            self.last_log_t = time.time()

        def on_step_end(self, args_, state, control, **kw):
            now = time.time()
            stall = now - self.last_step_t
            self.last_step_t = now
            if state.global_step > 1:
                bad = telemetry_violations(stall_s=stall)
                if bad:
                    raise RuntimeError(f"HARD ABORT: {'; '.join(bad)} at step {state.global_step}")

        def on_log(self, args_, state, control, logs=None, **kw):
            if not logs:
                return
            now = time.time()
            step = int(state.global_step)
            loss = logs.get("loss", logs.get("eval_loss"))  # eval logs carry eval_loss only
            grad_norm = logs.get("grad_norm")
            vram_gb = None
            try:
                import torch
                if torch.cuda.is_available():
                    vram_gb = torch.cuda.max_memory_allocated() / 1e9
            except Exception:
                pass
            vmrss = _vmrss_gb()
            bad = telemetry_violations(loss=loss, grad_norm=grad_norm,
                                       vmrss_gb=vmrss, vram_gb=vram_gb)
            if bad:
                raise RuntimeError(f"HARD ABORT: {'; '.join(bad)} at step {step}")
            dsteps = step - self.last_log_step
            s_per_step = (now - self.last_log_t) / dsteps if dsteps > 0 else 0.0
            self.last_log_step, self.last_log_t = step, now
            total = int(getattr(state, "max_steps", 0) or 0)
            eta_min = ((total - step) * s_per_step / 60.0) if total > step and s_per_step > 0 else -1.0
            epoch = float(getattr(state, "epoch", 0.0) or 0.0)
            print(f"TELEMETRY step={step} epoch={epoch:.3f} loss={float(loss or 0.0):.4f} "
                  f"lr={float(logs.get('lr', logs.get('learning_rate', 0.0)) or 0.0):.2e} grad_norm={float(grad_norm or 0.0):.3f} "
                  f"vram_GB={(vram_gb or 0.0):.2f} VmRSS_GB={(vmrss or 0.0):.2f} "
                  f"s/step={s_per_step:.2f} eta_min={eta_min:.1f}", flush=True)
            with open(out / "metrics.jsonl", "a") as fh:
                fh.write(json.dumps({"step": step, "epoch": epoch, "loss": loss,
                                     "lr": logs.get("lr", logs.get("learning_rate")), "grad_norm": grad_norm,
                                     "vram_GB": vram_gb, "VmRSS_GB": vmrss,
                                     "s_per_step": s_per_step, "eta_min": eta_min}) + "\n")

        def _clear(self, *a, **kw):
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        on_save = _clear
        on_evaluate = _clear
    return _Telemetry()


def vram_plan() -> dict:
    try:
        import torch
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            precision = select_precision(major)
            return {"cuda": True, "device": torch.cuda.get_device_name(0),
                    "capability": f"sm{major}{minor}", "dtype": precision,
                    "bf16": precision == "bf16", "fp16": precision == "fp16",
                    "attn": "sdpa (fallback eager)",
                    "note": "4-bit NF4 base ~2.8GB weights + LoRA/optimizer states fit 16GB; grad checkpointing on"}
        return {"cuda": False, "dtype": "fp16", "bf16": False, "fp16": True,
                "note": "no CUDA here; T4 run resolves fp16 (sm7.5)"}
    except Exception as exc:
        return {"cuda": False, "dtype": "fp16 (fallback)", "bf16": False, "fp16": True,
                "note": f"torch probe: {exc}"}


def smoke_test(data: str | None, out_dir: str = "out/sft", fresh: bool = False,
               init_adapter: str | None = None) -> dict:
    records = load_records(data)
    info = collate_check(records)
    info.update(vram_plan())
    info["resume"] = resolve_resume(out_dir, fresh=fresh)
    info["init_adapter"] = init_adapter
    info["lora"] = lora_config_dict()
    info["training"] = {k: training_kwargs(out_dir)[k] for k in
                        ("per_device_train_batch_size", "gradient_accumulation_steps",
                         "optim", "gradient_checkpointing", "save_strategy", "save_total_limit",
                         "load_best_model_at_end", "eval_strategy", "logging_steps")}
    info["smoke"] = "PASS"
    return info


def _load_tokenizer(base_model: str = BASE_MODEL):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base_model)
    if tok.pad_token is None:
        try:
            tok.pad_token = "<|endoftext|>"
        except Exception:
            tok.pad_token = tok.eos_token
    return tok


def train(args) -> None:
    import torch
    from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig, TrainingArguments, Trainer

    cuda_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else None
    precision = select_precision(cuda_major) if args.precision == "auto" else args.precision
    use_bf16 = precision == "bf16"
    base_model = args.base_model or BASE_MODEL

    # --- pre-flight BEFORE any weights load (tokenizer files only) ---
    tok = _load_tokenizer(base_model)
    print(json.dumps(preflight(args.data, args.val_data, args.out, tokenizer=tok,
                               max_len=args.max_len, expect_train=args.expect_train,
                               expect_val=args.expect_val), indent=2), flush=True)

    def _load(attn):
        if args.no_quant:  # plain path (CPU tiny fp32, or Qwen3-1.7B fp16): no bitsandbytes
            dt = torch.float16 if getattr(args, "dtype", "auto") == "fp16" else torch.float32
            return AutoModelForCausalLM.from_pretrained(
                base_model, torch_dtype=dt, attn_implementation=attn)
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
                                 bnb_4bit_use_double_quant=True)
        return AutoModelForCausalLM.from_pretrained(
            base_model, quantization_config=bnb, device_map="auto",
            attn_implementation=attn)
    resume = resolve_resume(args.out, fresh=args.fresh)
    backend = resolve_backend(args.backend, torch.cuda.is_available(), args.no_quant)
    use_liger = bool(getattr(args, "liger", False))
    peft_cfg = None
    model = None
    if backend == "unsloth":
        try:
            from unsloth import FastLanguageModel
            unsloth_id = UNSLOTH_MODEL if base_model == BASE_MODEL else base_model
            model, _utok = FastLanguageModel.from_pretrained(
                unsloth_id, max_seq_length=args.max_len, load_in_4bit=True, dtype=None)
            model.config.use_cache = False
            if resume["resume_from_checkpoint"]:
                print(f"auto-resuming from {resume['resume_from_checkpoint']}", flush=True)
            if args.init_adapter and not resume["resume_from_checkpoint"]:
                model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
                print(f"initialising from adapter {args.init_adapter}", flush=True)
            else:
                # lora_dropout=0 + bias="none" are REQUIRED for Unsloth fast LoRA kernels
                model = FastLanguageModel.get_peft_model(
                    model, r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0, bias="none",
                    target_modules=list(TARGET_MODULES),
                    use_gradient_checkpointing="unsloth", random_state=args.seed)
            print(f"backend=unsloth model={unsloth_id}", flush=True)
        except Exception as exc:
            print(f"UNSLOTH FAILED ({type(exc).__name__}: {exc}); falling back plain+liger", flush=True)
            model = None
            backend = "plain"
            use_liger = True
    if model is None:  # plain (or liger fallback) path — verified CPU/GPU codepath
        try:
            model = _load("sdpa")
        except (TypeError, ValueError) as exc:  # older torch without SDPA path
            print(f"sdpa unavailable ({exc}); falling back to eager attention", flush=True)
            model = _load("eager")
        model.config.use_cache = False
        if args.no_quant:
            if not getattr(args, "no_grad_ckpt", False):
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=not getattr(args, "no_grad_ckpt", False))
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if resume["resume_from_checkpoint"]:
            print(f"auto-resuming from {resume['resume_from_checkpoint']}", flush=True)
            peft_cfg = LoraConfig(**lora_config_dict())  # Trainer loads adapter weights from checkpoint
        elif args.init_adapter:
            model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
            peft_cfg = None
            print(f"initialising from adapter {args.init_adapter}", flush=True)
        else:
            peft_cfg = LoraConfig(**lora_config_dict())
    print(f"backend={backend} liger={use_liger} bs={args.per_device_bs} accum={args.grad_accum}", flush=True)

    train_recs = select_records(load_records(args.data), args.train_limit)
    print(f"train rows used: {len(train_recs)} (limit={args.train_limit})", flush=True)
    train_ds = SFTTokenDataset(train_recs, tok, args.max_len)
    eval_ds = None
    if args.val_data:
        eval_recs = select_records(load_records(args.val_data), args.eval_limit)
        print(f"eval rows used: {len(eval_recs)} (limit={args.eval_limit})", flush=True)
        eval_ds = SFTTokenDataset(eval_recs, tok, args.max_len)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    import inspect as _inspect
    _kw = adapt_training_kwargs(training_kwargs(
        args.out, epochs=args.epochs, max_steps=args.max_steps, precision=precision,
        save_steps=args.save_steps, save_total_limit=args.save_total_limit,
        seed=args.seed, learning_rate=args.lr, per_device_bs=args.per_device_bs,
        grad_accum=args.grad_accum, use_liger=use_liger,
        grad_ckpt=not getattr(args, "no_grad_ckpt", False),
        optim=getattr(args, "optim", "paged_adamw_8bit")),
        set(_inspect.signature(TrainingArguments.__init__).parameters))
    targs = TrainingArguments(**_kw)
    callbacks = [c for c in [make_telemetry_callback(args.out)] if c is not None]
    import inspect
    if peft_cfg is not None and "peft_config" not in inspect.signature(Trainer.__init__).parameters:
        # older transformers: wrap here instead of via Trainer's peft_config
        from peft import get_peft_model
        model = get_peft_model(model, peft_cfg)
        peft_cfg = None
    trainer_kw = {}
    if peft_cfg is not None and "peft_config" in _inspect.signature(Trainer.__init__).parameters:
        trainer_kw["peft_config"] = peft_cfg
    trainer_cls = Trainer
    if getattr(args, "length_sorted", False) or getattr(args, "span_lm_head", False):
        class _FastTrainer(Trainer):
            def _get_train_dataloader(self):
                if getattr(args, "length_sorted", False):
                    from torch.utils.data import DataLoader
                    lengths = [len(e["input_ids"]) for e in self.train_dataset.examples]
                    sampler = LengthGroupedBatchSampler(lengths, args.per_device_bs, args.seed)
                    return DataLoader(self.train_dataset, batch_sampler=sampler,
                                      collate_fn=lambda b: collate_fn(b, pad_id), num_workers=0)
                return super()._get_train_dataloader()

            def compute_loss(self, model_, inputs, return_outputs=False, num_items_in_batch=None):
                if not getattr(args, "span_lm_head", False):
                    return super().compute_loss(model_, inputs, return_outputs=return_outputs,
                                                num_items_in_batch=num_items_in_batch)
                labels = inputs.get("labels")
                m = model_.get_base_model() if hasattr(model_, "get_base_model") else model_
                transformer = getattr(m, "model", None)
                lm_head = getattr(m, "lm_head", None)
                if transformer is None or lm_head is None or labels is None:
                    return super().compute_loss(model_, inputs, return_outputs=return_outputs,
                                                num_items_in_batch=num_items_in_batch)
                out = transformer(input_ids=inputs["input_ids"],
                                  attention_mask=inputs.get("attention_mask"))
                hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                if num_items_in_batch is not None:
                    # transformers 5.x contract: return token-sum / num_items_in_batch
                    # (summed across accumulation micro-batches by Trainer)
                    total = span_cross_entropy(hidden, labels, lm_head.weight,
                                               getattr(lm_head, "bias", None), reduction="sum")
                    loss = total / num_items_in_batch
                else:
                    loss = span_cross_entropy(hidden, labels, lm_head.weight,
                                              getattr(lm_head, "bias", None))
                return (loss, out) if return_outputs else loss
        trainer_cls = _FastTrainer
    trainer = trainer_cls(model=model, args=targs, train_dataset=train_ds, eval_dataset=eval_ds,
                          processing_class=tok,
                          data_collator=lambda b: collate_fn(b, pad_id), callbacks=callbacks,
                          **trainer_kw)
    trainer.train(resume_from_checkpoint=resume["resume_from_checkpoint"] or False)
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    print(f"saved adapter -> {args.out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--val-data", default=None, help="dataset_val.jsonl for eval_loss / best checkpoint")
    ap.add_argument("--out", default="out/sft")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=0, help="0 = epoch-based (use for smoke runs, e.g. 15)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-len", type=int, default=MAX_LEN_DEFAULT)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fresh", action="store_true", help="ignore existing checkpoints in --out")
    ap.add_argument("--init-adapter", default=None, help="initialise LoRA from this adapter dir (e.g. vyse-base for vyse-vision)")
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--save-total-limit", type=int, default=3)
    ap.add_argument("--train-limit", type=int, default=0,
                    help="deterministic subset incl. longest record (smoke runs); 0 = all")
    ap.add_argument("--eval-limit", type=int, default=0,
                    help="deterministic eval slice incl. longest record; 0 = all val rows")
    ap.add_argument("--expect-train", type=int, default=None)
    ap.add_argument("--expect-val", type=int, default=None)
    ap.add_argument("--base-model", default=None, help="override base model id/path (tiny CPU smoke)")
    ap.add_argument("--no-quant", "--no-4bit", dest="no_quant", action="store_true",
                    help="plain load, no bitsandbytes (CPU tiny smoke; Qwen3-1.7B fp16 via --dtype fp16)")
    ap.add_argument("--precision", default="auto", choices=["auto", "fp16", "bf16", "none"],
                    help="'none' = fp32 both off (CPU tiny-model smoke)")
    ap.add_argument("--backend", default="auto", choices=["auto", "unsloth", "plain"],
                    help="auto = unsloth on CUDA, plain on CPU (tiny smoke); liger fallback if unsloth fails")
    ap.add_argument("--liger", action="store_true", help="use_liger_kernel=True (plain path bench/full run)")
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp16", "fp32"],
                    help="plain (no-quant) load dtype; fp16 for Qwen3-1.7B path")
    ap.add_argument("--optim", default="paged_adamw_8bit",
                    choices=["paged_adamw_8bit", "adamw_torch_fused", "adamw_torch"])
    ap.add_argument("--no-grad-ckpt", action="store_true", help="disable gradient checkpointing (1.7B path)")
    ap.add_argument("--length-sorted", action="store_true",
                    help="length-grouped batch sampler (zero padding waste at bs>1)")
    ap.add_argument("--span-lm-head", action="store_true",
                    help="apply lm_head only on completion-span hidden states (no full-seq logits)")
    ap.add_argument("--per-device-bs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--smoke-test", action="store_true", help="token-free CPU structural check, no downloads")
    ap.add_argument("--preflight-only", action="store_true",
                    help="load tokenizer only, run the fast gate, exit (no weights, no CUDA training)")
    ap.add_argument("--preflight-full", action="store_true",
                    help="tokenize EVERY row of train+val and audit lengths/masking/EOS (CPU, ~15s)")
    args = ap.parse_args()
    if args.smoke_test:
        print(json.dumps(smoke_test(args.data, out_dir=args.out, fresh=args.fresh,
                                    init_adapter=args.init_adapter), indent=2))
        return
    if args.preflight_only or args.preflight_full:
        tok = _load_tokenizer(args.base_model or BASE_MODEL)
        print(json.dumps(preflight(args.data, args.val_data, args.out, tokenizer=tok,
                                   max_len=args.max_len, expect_train=args.expect_train,
                                   expect_val=args.expect_val), indent=2), flush=True)
        if args.preflight_full:
            splits = {}
            if args.data:
                splits["train"] = load_records(args.data)
            if args.val_data:
                splits["val"] = load_records(args.val_data)
            audit = full_token_audit(splits, tok, max_len=args.max_len)
            print(json.dumps(audit, indent=2), flush=True)
            if audit["audit"] != "PASS":
                raise SystemExit(f"FULL TOKEN AUDIT FAIL: {audit['problems'][:3]}")
        return
    if not args.data:
        ap.error("--data required (or use --smoke-test / --preflight-only)")
    train(args)


if __name__ == "__main__":
    main()
