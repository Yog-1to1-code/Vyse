"""LoRA-1 SFT pre-flight refactor: completion masking, T4 config sanity,
chat-template consistency, dataset parser, pre-flight gate, hard aborts.
All torch-free (fake tokenizer) so they run on the dev Mac."""
import json
import re

import pytest

from training.train_sft_cuda import (
    ABORT_GRAD_NORM, ABORT_VMRSS_GB, MIN_FREE_GB, PreflightError,
    SFTTokenDataset, UNSLOTH_MODEL, _as_id_list, adapt_training_kwargs, build_example, chat_template_kwargs, collate_check, validate_records,
    collate_fn, full_token_audit, lora_config_dict, load_records, preflight, resolve_backend, select_precision,
    select_records, telemetry_violations, training_kwargs,
)
from vyse_mind.inference import build_prompt, chat_template_kwargs as inf_kwargs

COMPLETION = ('<vision>\nLift the shadows.\n</vision>\n<critique>\nToo dark.\n</critique>\n'
              '<edit_ops>[{"op":"exposure","ev":0.5}]</edit_ops>')


def make_record(intent="[AUTO]", ir="Photo-IR v2 100x100\nabc"):
    from vyse_mind.inference import read_guide
    return {
        "image": "a.jpg", "intent": intent, "edit_ops": [{"op": "exposure", "ev": 0.5}],
        "messages": [
            {"role": "system", "content": read_guide()},
            {"role": "user", "content": f"Intent: {intent}\n\n{ir}"},
        ] + [{"role": "assistant", "content": COMPLETION}],
        "prompt": "legacy raw prompt (unused)",
        "completion": COMPLETION,
    }


class FakeTokenizer:
    """Deterministic chat-template tokenizer: text is prefix-stable, specials
    are single tokens, words map to stable ids. Mirrors the real contract
    build_example relies on (prompt ids prefix full ids)."""
    chat_template = "{% for m in messages %}{{ m.role }}:{{ m.content }}{% endfor %}"

    def __init__(self, template=None):
        if template is not None:
            self.chat_template = template
        self.vocab, self.pad_token_id, self.eos_token_id = {}, 0, 1

    def _ids(self, text):
        ids = []
        for tok in re.findall(r"<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|[^\s<]+|<[^>]*>|\s+", text):
            if tok not in self.vocab:
                self.vocab[tok] = len(self.vocab) + 2
            ids.append(self.vocab[tok])
        return ids

    def convert_tokens_to_ids(self, tok):
        return self.vocab.setdefault(tok, len(self.vocab) + 2)

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, **kw):
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        text = "".join(parts)
        return self._ids(text) if tokenize else text


# ---------------- completion-only masking ---------------- #
def test_masking_prompt_minus100_completion_unmasked():
    ex = build_example(make_record(), FakeTokenizer())
    assert ex["labels"][:ex["n_prompt"]] == [-100] * ex["n_prompt"]
    assert ex["labels"][ex["n_prompt"]:] == ex["input_ids"][ex["n_prompt"]:]
    assert ex["n_completion"] > 0
    assert ex["n_prompt"] > 10  # system+user really masked, not empty (word-level fake tok)


def test_masking_matches_inference_rendering():
    # Runtime prompt = build_prompt(photo_ir, intent) rendered with generation
    # header; training prompt must be its exact tokenization.
    rec = make_record()
    tok = FakeTokenizer()
    ex = build_example(rec, tok)
    msgs = build_prompt("Photo-IR v2 100x100\nabc", "[AUTO]")
    assert msgs == rec["messages"][:-1]  # training prompt == inference prompt, exactly


def test_build_example_rejects_overlong_never_truncates():
    with pytest.raises(ValueError, match="refusing to truncate"):
        build_example(make_record(), FakeTokenizer(), max_len=10)


def test_build_example_rejects_missing_assistant_and_completion_mismatch():
    r = make_record(); r["messages"] = r["messages"][:-1]
    with pytest.raises(ValueError, match="assistant"):
        build_example(r, FakeTokenizer())
    r = make_record(); r["completion"] = "different"
    with pytest.raises(ValueError, match="disagrees"):
        build_example(r, FakeTokenizer())


def test_legacy_prompt_completion_fields_not_needed():
    r = make_record(); del r["prompt"]; del r["completion"]
    ex = build_example(r, FakeTokenizer())
    assert ex["n_completion"] > 0


def test_collate_pads_with_minus100_labels():
    ds = SFTTokenDataset([make_record(), make_record(ir="x")], FakeTokenizer())
    batch = collate_fn(ds.examples, pad_id=0)
    assert len(batch["input_ids"]) == 2
    def _rows(x):
        return x.tolist() if hasattr(x, "tolist") else [list(r) for r in x]
    for labs, attn in zip(_rows(batch["labels"]), _rows(batch["attention_mask"])):
        assert all(l == -100 for l, a in zip(labs, attn) if a == 0)


# ---------------- T4 config sanity ---------------- #
def test_select_precision_turing_is_fp16():
    assert select_precision(7) == "fp16"   # T4/P100 sm7.5
    assert select_precision(8) == "bf16"
    assert select_precision(None) == "fp16"


def test_lora_config_explicit_targets():
    c = lora_config_dict()
    assert c["r"] == 16 and c["lora_alpha"] == 32 and c["lora_dropout"] == 0.0
    assert c["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj",
                                   "gate_proj", "up_proj", "down_proj"]


def test_training_kwargs_t4_safe():
    kw = training_kwargs("out", precision="fp16")
    assert kw["bf16"] is False and kw["fp16"] is True
    assert kw["per_device_train_batch_size"] == 1 and kw["gradient_accumulation_steps"] == 16
    assert kw["optim"] == "paged_adamw_8bit"
    assert kw["gradient_checkpointing"] is True
    assert kw["gradient_checkpointing_kwargs"] == {"use_reentrant": False}
    assert kw["save_strategy"] == "steps" and kw["save_steps"] == 50
    assert kw["save_total_limit"] == 3
    assert kw["eval_strategy"] == "steps" and kw["load_best_model_at_end"] is True
    assert kw["metric_for_best_model"] == "eval_loss"
    assert kw["logging_steps"] == 10 and kw["max_grad_norm"] == 1.0
    assert kw["prediction_loss_only"] is True
    kw_bf = training_kwargs("out", precision="bf16", max_steps=15)
    assert kw_bf["bf16"] is True and kw_bf["fp16"] is False and kw_bf["max_steps"] == 15


def test_chat_template_kwargs_enable_thinking_only_when_supported():
    assert chat_template_kwargs(FakeTokenizer()) == {}
    think = FakeTokenizer(template="{{ '<think>' if enable_thinking else '' }}")
    assert chat_template_kwargs(think) == {"enable_thinking": False}
    assert inf_kwargs(think) == {"enable_thinking": False}  # training == inference helper


# ---------------- dataset parser / structural check ---------------- #
def test_load_records_and_collate_check(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text("\n".join(json.dumps(make_record()) for _ in range(3)) + "\n\n")
    recs = load_records(str(p))
    assert len(recs) == 3
    assert collate_check(recs)["records"] == 3


def test_collate_check_rejects_bad_roles(tmp_path):
    r = make_record(); r["messages"] = r["messages"][::-1]
    with pytest.raises(AssertionError):
        collate_check([r])


# ---------------- pre-flight gate ---------------- #
def _write_jsonl(tmp_path, name, n):
    p = tmp_path / name
    p.write_text("\n".join(json.dumps(make_record()) for _ in range(n)) + "\n")
    return p


def test_preflight_pass(tmp_path):
    tr = _write_jsonl(tmp_path, "train.jsonl", 3)
    va = _write_jsonl(tmp_path, "val.jsonl", 1)
    info = preflight(str(tr), str(va), str(tmp_path), tokenizer=FakeTokenizer(),
                     expect_train=3, expect_val=1, min_free_gb=0.0,
                     env={"HF_TOKEN": "x"})
    assert info["preflight"] == "PASS" and info["rows"] == {"train": 3, "val": 1}
    assert all(s["completion"] > 0 for v in info["token_samples"].values() for s in v)


def test_preflight_fails_fast_on_missing_token(tmp_path):
    tr = _write_jsonl(tmp_path, "train.jsonl", 1)
    with pytest.raises(PreflightError, match="HF_TOKEN"):
        preflight(str(tr), None, str(tmp_path), min_free_gb=0.0, env={})


def test_preflight_fails_on_low_disk_and_wrong_counts(tmp_path):
    tr = _write_jsonl(tmp_path, "train.jsonl", 2)
    with pytest.raises(PreflightError):  # impossible free-space floor
        preflight(str(tr), None, str(tmp_path), min_free_gb=1e9, env={"HF_TOKEN": "x"})
    with pytest.raises(PreflightError, match="expected 5"):
        preflight(str(tr), None, str(tmp_path), expect_train=5, min_free_gb=0.0,
                  env={"HF_TOKEN": "x"})


def test_preflight_fails_on_overlong_sample(tmp_path):
    tr = _write_jsonl(tmp_path, "train.jsonl", 1)
    with pytest.raises(PreflightError, match="tokenization"):
        preflight(str(tr), None, str(tmp_path), tokenizer=FakeTokenizer(), max_len=10,
                  min_free_gb=0.0, env={"HF_TOKEN": "x"})


def test_preflight_fails_on_invalid_plan(tmp_path):
    r = make_record(); r["messages"][2]["content"] = "no blocks here"; r["completion"] = "no blocks here"
    p = tmp_path / "bad.jsonl"; p.write_text(json.dumps(r) + "\n")
    with pytest.raises(PreflightError, match="validation"):
        preflight(str(p), None, str(tmp_path), min_free_gb=0.0, env={"HF_TOKEN": "x"})


def test_min_free_default_is_5gb():
    assert MIN_FREE_GB == 5.0


def test_select_records_includes_longest():
    recs = [make_record(ir="x")] * 10
    recs[7] = make_record(ir="y" * 5000)
    sel = select_records(recs, 4)
    assert 4 < len(sel) <= 5 and recs[7] in sel  # longest always present
    assert select_records(recs, 0) == recs


def test_full_token_audit_pass_and_fail():
    tok = FakeTokenizer()
    tok.convert_tokens_to_ids("<|im_end|>")  # register eos token id
    recs = {"train": [make_record(), make_record()], "val": [make_record()]}
    audit = full_token_audit(recs, tok, max_len=3072)
    assert audit["audit"] == "PASS" and audit["train"]["rows"] == 2
    assert audit["prompt_matches_inference"] is True
    assert audit["train"]["eos_bad"] == 0 and audit["train"]["over_max"] == 0
    bad = full_token_audit(recs, tok, max_len=5)
    assert bad["audit"] == "FAIL" and bad["train"]["over_max"] == 2


def test_adapt_training_kwargs_both_eras():
    kw = {"greater_is_best": False, "eval_strategy": "steps", "prediction_loss_only": True, "x": 1}
    modern = adapt_training_kwargs(kw, {"greater_is_better", "eval_strategy", "prediction_loss_only"})
    assert modern == {"greater_is_better": False, "eval_strategy": "steps",
                      "prediction_loss_only": True, "x": 1}
    legacy = adapt_training_kwargs(kw, {"greater_is_best", "evaluation_strategy"})
    assert legacy == {"greater_is_best": False, "evaluation_strategy": "steps", "x": 1}
    no_gbl = adapt_training_kwargs({"group_by_length": True, "x": 1}, {"x"})
    assert no_gbl == {"x": 1}  # transformers 5.x dropped group_by_length
    assert kw["greater_is_best"] is False  # input not mutated


def test_as_id_list_all_return_shapes():
    assert _as_id_list([1, 2, 3]) == [1, 2, 3]
    assert _as_id_list({"input_ids": [4, 5]}) == [4, 5]          # transformers 5.x BatchEncoding
    assert _as_id_list([[6, 7]]) == [6, 7]                        # batched
    assert _as_id_list({"input_ids": [[8, 9]]}) == [8, 9]
    class _BE:  # transformers 5.x BatchEncoding: Mapping w/ .input_ids, not a dict
        input_ids = [10, 11]
    assert _as_id_list(_BE()) == [10, 11]


def test_build_example_with_batchencoding_tokenizer():
    class DictTok(FakeTokenizer):
        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, **kw):
            return {"input_ids": super().apply_chat_template(
                messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt, **kw)}
    ex = build_example(make_record(), DictTok())
    assert ex["n_completion"] > 0


def test_resolve_backend():
    assert resolve_backend("auto", True, False) == "unsloth"
    assert resolve_backend("auto", False, False) == "plain"
    assert resolve_backend("auto", True, True) == "plain"   # tiny CPU always plain
    assert resolve_backend("plain", True, False) == "plain"
    assert resolve_backend("unsloth", True, False) == "unsloth"
    assert "bnb-4bit" in UNSLOTH_MODEL


def test_training_kwargs_bs_accum_liger_groupbylength():
    kw = training_kwargs("out", per_device_bs=4, grad_accum=4, use_liger=True)
    assert kw["per_device_train_batch_size"] == 4 and kw["gradient_accumulation_steps"] == 4
    assert kw["group_by_length"] is True and kw["use_liger_kernel"] is True
    kw2 = training_kwargs("out")
    assert kw2["per_device_train_batch_size"] == 1 and kw2["gradient_accumulation_steps"] == 16
    assert kw2["use_liger_kernel"] is False


def test_training_kwargs_precision_none_cpu():
    kw = training_kwargs("out", precision="none")
    assert kw["bf16"] is False and kw["fp16"] is False


# ---------------- telemetry hard aborts ---------------- #
def test_telemetry_violations():
    assert telemetry_violations(loss=1.2, grad_norm=0.5, vmrss_gb=3.0, vram_gb=8.0) == []
    assert any("loss" in v for v in telemetry_violations(loss=float("nan")))
    assert any("loss" in v for v in telemetry_violations(loss=float("inf")))
    assert any("grad_norm" in v for v in telemetry_violations(grad_norm=ABORT_GRAD_NORM + 1))
    assert any("VmRSS" in v for v in telemetry_violations(vmrss_gb=ABORT_VMRSS_GB + 0.1))
    assert any("VRAM" in v for v in telemetry_violations(vram_gb=15.0))
    assert any("stall" in v for v in telemetry_violations(stall_s=301))
