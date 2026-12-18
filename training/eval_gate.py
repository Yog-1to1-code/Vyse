"""Post-train eval gate for a LoRA adapter (Phase 3).

Runs N held-out dataset_val.jsonl rows through the exact runtime path:
base+adapter generation (chat template shared with vyse_mind.inference)
-> XML/JSON parse -> Schema v2 op validation -> Vyse-Engine render ->
Vyse-Critic, plus rendered agreement vs the ground-truth expert ops:
  * mean Oklab deltaE (x100) between predicted render and target render
  * explained = 1 - d(pred,target)/d(before,target)  (1.0 = target render)
Rates reported: xml_parse, schema_valid, critic_clean (penalty==0),
plus p50 deltaE / explained over rows that rendered.

Usage (Colab):
  python training/eval_gate.py --val <dataset_val.jsonl> --data-dir <data/> \\
      --adapter <lora1 dir> --n 40 --out eval_gate.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

_BLOCK = {name: re.compile(rf"<{name}>(.*?)</{name}>", re.DOTALL | re.IGNORECASE)
          for name in ("vision", "critique", "edit_ops")}
PREVIEW_PX = 256


def parse_levels(text: str) -> tuple[bool, bool, object]:
    """(xml_json_ok, schema_ok, EditPlan|None) — separates the two gate rates."""
    from vyse_mind.schema import EditPlan, EditOp
    found = {}
    for name, rx in _BLOCK.items():
        m = rx.search(text or "")
        if not m:
            return False, False, None
        found[name] = m.group(1).strip()
    try:
        raw_ops = json.loads(found["edit_ops"])
        if not isinstance(raw_ops, list):
            return False, False, None
    except Exception:
        return False, False, None
    try:
        plan = EditPlan(vision=found["vision"], critique=found["critique"],
                        edit_ops=[EditOp(**o) for o in raw_ops])
    except Exception:
        return True, False, None
    return True, True, plan


def mean_oklab_dist(a_linear: np.ndarray, b_linear: np.ndarray) -> float:
    """Mean Euclidean Oklab distance between two linear-sRGB renders."""
    from vyse_eye.oklab import linear_srgb_to_oklab
    la = linear_srgb_to_oklab(np.clip(a_linear, 0, None)).reshape(-1, 3)
    lb = linear_srgb_to_oklab(np.clip(b_linear, 0, None)).reshape(-1, 3)
    return float(np.sqrt(((la - lb) ** 2).sum(axis=1)).mean())


def score_render(before_linear, pred_ops, target_ops) -> dict:
    """Render pred/target through the engine; deltaE + explained + critic."""
    from vyse_engine.renderer import apply_ops
    from vyse_critic.physics import analyze_images
    from vyse_eye.image_io import downscale_area
    from vyse_mind.schema import EditOp
    before = downscale_area(np.asarray(before_linear, dtype=np.float32), PREVIEW_PX)
    pred = [o if hasattr(o, "op") else EditOp(**o) for o in pred_ops]
    tgt = [o if hasattr(o, "op") else EditOp(**o) for o in target_ops]
    pred_render = apply_ops(before, pred)
    target_render = apply_ops(before, tgt)
    d_pred = mean_oklab_dist(pred_render, target_render)
    d_base = mean_oklab_dist(before, target_render)
    explained = 1.0 - d_pred / d_base if d_base > 1e-9 else (1.0 if d_pred <= 1e-9 else 0.0)
    rep = analyze_images(before, pred_render)
    return {"deltaE_x100": round(d_pred * 100.0, 3),
            "deltaE_base_x100": round(d_base * 100.0, 3),
            "explained": round(float(explained), 4),
            "critic_clean": bool(rep.clean), "critic_penalty": round(float(rep.penalty), 4),
            "smudge": round(float(rep.smudge), 4)}


def evenly_spaced(rows, n: int):
    if n <= 0 or n >= len(rows):
        return list(rows)
    idx = sorted({round(i * (len(rows) - 1) / max(1, n - 1)) if n > 1 else 0 for i in range(n)})
    return [rows[i] for i in idx]


def summarize(results: list[dict]) -> dict:
    n = len(results)
    def rate(key):
        return round(sum(1 for r in results if r.get(key)) / n, 4) if n else 0.0
    rendered = [r for r in results if "deltaE_x100" in r]
    def p50(key):
        vals = sorted(r[key] for r in rendered)
        return round(float(vals[len(vals) // 2]), 4) if vals else None
    return {"n": n, "n_rendered": len(rendered),
            "xml_parse_rate": rate("xml_ok"), "schema_valid_rate": rate("schema_ok"),
            "critic_clean_rate": rate("critic_clean"),
            "deltaE_p50": p50("deltaE_x100"), "deltaE_base_p50": p50("deltaE_base_x100"),
            "explained_p50": p50("explained")}


def run_gate(val_path, data_dir, adapter_path, n: int = 40, base_model: str | None = None,
             max_new_tokens: int = 1024, oracle: bool = False) -> dict:
    """oracle=True: mock generator returns each row's ground-truth completion
    (exercises loader/parser/schema/engine/critic/scorer on real Drive data
    with no model weights — CPU dry run before the GPU training finishes)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from training.train_sft_cuda import BASE_MODEL, select_precision
    from training.preview_store import load_preview_linear
    from vyse_mind.inference import chat_template_kwargs

    rows = evenly_spaced([json.loads(l) for l in Path(val_path).read_text().splitlines() if l.strip()], n)
    if oracle:
        results = []
        for r in rows:
            text = r["messages"][-1]["content"]
            xml_ok, schema_ok, plan = parse_levels(text)
            row = {"image": r.get("image"), "xml_ok": xml_ok, "schema_ok": schema_ok, "oracle": True}
            if schema_ok:
                before = load_preview_linear(data_dir, r.get("image"))
                if before is None:
                    row["render_error"] = "preview not found"
                else:
                    try:
                        row.update(score_render(before, plan.edit_ops, r.get("edit_ops") or []))
                    except Exception as exc:
                        row["render_error"] = f"{type(exc).__name__}: {exc}"
            results.append(row)
            print(f"EVAL(oracle) {r.get('image')} xml={xml_ok} schema={schema_ok} "
                  f"deltaE={row.get('deltaE_x100')} explained={row.get('explained')} "
                  f"critic_clean={row.get('critic_clean')} err={row.get('render_error')}", flush=True)
        return {"summary": summarize(results), "rows": results}
    tok = AutoTokenizer.from_pretrained(base_model or BASE_MODEL)
    major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else None
    precision = select_precision(major)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16 if precision == "bf16" else torch.float16,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(base_model or BASE_MODEL, quantization_config=bnb,
                                                 device_map="auto", attn_implementation="sdpa")
    model = PeftModel.from_pretrained(model, adapter_path).eval()
    results = []
    for r in rows:
        messages = r["messages"][:-1]  # system+user, exactly as inference builds them
        from vyse_mind.inference import _extract_input_ids
        try:
            enc = tok.apply_chat_template(messages, tokenize=True, return_tensors="pt",
                                          add_generation_prompt=True,
                                          **chat_template_kwargs(tok))
        except TypeError:
            enc = tok.apply_chat_template(messages, tokenize=True, return_tensors="pt",
                                          add_generation_prompt=True)
        ids = _extract_input_ids(enc)
        if not torch.is_tensor(ids):
            ids = torch.tensor(ids, dtype=torch.long)
        ids = ids.to(model.device)
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
        xml_ok, schema_ok, plan = parse_levels(text)
        row = {"image": r.get("image"), "xml_ok": xml_ok, "schema_ok": schema_ok}
        if schema_ok:
            before = load_preview_linear(data_dir, r.get("image"))
            if before is not None:
                try:
                    row.update(score_render(before, plan.edit_ops, r.get("edit_ops") or []))
                except Exception as exc:
                    row["render_error"] = f"{type(exc).__name__}: {exc}"
        results.append(row)
        print(f"EVAL {r.get('image')} xml={xml_ok} schema={schema_ok} "
              f"deltaE={row.get('deltaE_x100')} explained={row.get('explained')} "
              f"critic_clean={row.get('critic_clean')}", flush=True)
    return {"summary": summarize(results), "rows": results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--data-dir", required=True, help="dir holding previews_*.tar (dataset dir)")
    ap.add_argument("--adapter", default=None, help="required unless --oracle")
    ap.add_argument("--oracle", action="store_true", help="mock generator = ground-truth completion (CPU dry run)")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if not args.adapter and not args.oracle:
        ap.error("--adapter required (or use --oracle)")
    report = run_gate(args.val, args.data_dir, args.adapter, n=args.n, oracle=args.oracle)
    print(json.dumps(report["summary"], indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
