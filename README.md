# Project Vyse

Neuro-symbolic AI photo editing: pixels → **Photo-IR** (Oklab telemetry, 12×12
LLABF digit grid, ~950–1100 real Qwen tokens) → reasoning brain (Qwen3-4B LoRA,
trained on Colab/Kaggle) → deterministic
float32 engine → physics Critic. See `ARCHITECTURE.md` for the full spec.

## Quick start (Phase 1 — runs today, no model downloads)

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e '.[test,raw]'        # rawpy optional, only for RAW files
pytest -q

vyse inspect photo.jpg                              # Photo-IR text block
vyse zoom photo.jpg 4 7                             # 8x8 foveal subgrid (0-based)
vyse render photo.jpg ops.json out.jpg              # deterministic render
vyse verify before.jpg after.jpg                    # Critic physics report
vyse auto photo.jpg out.jpg                         # heuristic Best-of-3 (Phase-1 brain)
vyse export ops.json photo.jpg --xmp out.xmp --cube out.cube
python -m mcp_server.server                         # MCP tools for external agents
```

`ops.json` = JSON array of ops (see `vyse_mind/read_guide.md` for the table)
or `{"edit_ops": [...]}`. Example:

```json
[
  {"op": "exposure", "ev": 0.25},
  {"op": "tone_curve", "scope": "global", "highlights": -0.35, "shadows": 0.20, "blacks": -0.08},
  {"op": "oklab_wb", "scope": "subject_skin", "delta_a": 0.01, "delta_b": 0.03},
  {"op": "local", "ev": -0.7, "shape": {"t": "grad", "from": [0.5, 0.0], "to": [0.5, 0.45]}, "range": {"lo": 0.6, "hi": 1.0}},
  {"op": "grade", "sh": {"h": 205, "c": 0.03}, "hi": {"h": 55, "c": 0.025}, "bal": 0.0},
  {"op": "vignette", "scope": "global", "amount": -0.18, "midpoint": 0.65}
]
```

## Layout
`vyse_eye/` Photo-IR compiler · `vyse_engine/` float32 renderer/exporter ·
`vyse_mind/` schema + Read Guide + inference dispatch · `vyse_critic/`
physics verifier + Best-of-3 · `mcp_server/` FastMCP tools · `training/`
FiveK/XMP parsers + QLoRA config · `studio_ui/` (Phase 4).

## Status
Phase 1 + MCP + training scaffolds complete (see git log M1–M5).
Phase 2: Depth Anything/SAM2 in `vyse_eye/layers.py` (lazy-import hook ready).
Phase 3: train the LoRA per `training/README.md`.
