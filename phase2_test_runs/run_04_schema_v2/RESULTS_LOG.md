# Schema v2 Freeze — run_04_schema_v2

> **run_05 addendum:** renders + `results.json` in this folder were regenerated
> under the FiveK-parity parametrization (tone logit-gamma, Oklab-polar hsl
> bands, EV vignette; see commit M16). Metrics unchanged in substance:
> all stress/auto penalties 0.0, smudge 0.0, banding 0px (portrait stress
> banding=7px, below trigger). The tables below describe the original run.

Inputs `/Users/yogesh/Downloads/Vyse-testing` (5 photos) sha256-unchanged: **True**.
run_01/run_02 (and run_03) untouched. Script: `scripts/run_phase4_v2_audit.py`;
data: `results.json`. (Historical v1 runners `run_phase1_audit.py` /
`run_phase3_fixes.py` are frozen records of run_01/run_03 and still reference
the retired `local_dodge_burn` op.)

## Schema v2.0 (frozen for vyse-base + vyse-vision)

- `local_dodge_burn` replaced by unified **`local`** (`vyse_mind/schema.py`):
  shapes `grad` (from/to normalized, ramp clamped ≥0.15 in engine),
  `sem` (sky|person|skin|bg), `rad` (c, r≥0.12 floor validated, |EV|≤1.0),
  `cells` (ROI prior — **standalone rejected** unless paired with `range`
  or sem `intersect`; non-sem |EV|≤1.5). Optional Oklab-L `range`
  {lo,hi,soft=0.12} mask on pre-blurred L (σ≈0.3% side) with C² smootherstep
  (`vyse_eye.oklab.ss5`) edges. Applied in linear light: `rgb_lin * exp2(ev*M)`.
- **Guided filter** (`vyse_engine/masks.py: guided_filter`): He et al. box
  filter, r≈0.4% long side, eps=1e-3, ¼-res a/b upsample above 1024px.
  `sem sky` subtracts the guided person mask before refinement (hair-halo
  safety test in `tests/test_schema_v2.py`).
- **`grade`**: 3-way split-toning, partition-of-unity C² weights
  (pv=0.5+0.2·bal; w_sh=1−ss5(pv−0.30,pv,L), w_hi=ss5(pv,pv+0.30,L)),
  h 0–360°, c 0–0.08. **`tone_curve.matte`** 0–0.08: `m+(1−m)·curve(L)`, monotone.
- **Canonical order** in renderer/exporter: exposure → oklab_wb → tone_curve
  → hsl_shift → grade → local → clarity_grain → vignette (stable sort;
  emission order cannot change the render — tested).
- **Quantization** (`schema.quantize_ops`, used in training data via
  `build_dataset`, `EditPlan.to_xml`, exporter): EV→0.1, hue→5°, chroma→2dp.
  Exporter stamps `vyse:schema="2.0"` in the XMP; .cube LUT includes `grade`,
  skips `local`/vignette, uses the high-only soft shoulder.
- XMP split-toning tags map to `grade` (`training/parse_xmp.py`); FiveK
  targets never emit standalone cell locals.

## Critic calibration (exact P_smudge, `tests/test_critic_calibration.py`)

| Injected edit | P_smudge | Required |
|---|---|---|
| Gaussian blob σ=3% A=0.25EV | 0.634 | ≥0.4 ✓ |
| Gaussian blob σ=3% A=0.5EV | 1.000 | ≥0.9 ✓ |
| Gaussian blob σ=3% A=1.0EV | 1.000 | 1.0 ✓ |
| Gaussian blob σ=5% A=0.25EV | 0.882 | ≥0.4 ✓ |
| Gaussian blob σ=5% A=0.5EV | 1.000 | ≥0.9 ✓ |
| Gaussian blob σ=5% A=1.0EV | 1.000 | 1.0 ✓ |
| Gaussian blob σ=10% A=0.25EV | 0.514 | ≥0.4 ✓ |
| Gaussian blob σ=10% A=0.5EV | 1.000 | ≥0.9 ✓ |
| Gaussian blob σ=10% A=1.0EV | 1.000 | 1.0 ✓ |
| Graduated filter 1.5EV (engine grad) | 0.000 | <0.05 ✓ |
| Vignette −1.5EV corners (quadratic) | 0.000 | <0.05 ✓ |
| Engine vignette −0.15 (auto magnitude) | 0.000 | — |
| Guided skin sem dodge +0.5EV (synthetic face + real portrait) | <0.10 ✓ (0.0 measured) | <0.10 ✓ |
| Global exposure +0.5EV | 0.000 | ==0.0 ✓ |
| Tone curve + matte | 0.000 | ==0.0 ✓ |

Detector implementation notes (calibrations vs the literal spec text):
tone-bin field is *interpolated* between smoothed medians (step field left
within-bin trend residual that read as blobs on the bimodal silhouette);
tone subtraction gated on variance-explained ≥0.85 (on gradient skies L
correlates with position and unconditional subtraction corrupts spatial
fields); response percentile P99.9 (P99.5 misses σ=3% blob peaks);
ss5 ramp (0.03, 0.06) separating the weakest blob row (r≈0.045) from
legitimate targeted edits (r≤0.032).

Known limitations (documented in `vyse_critic/physics.py`):
1. Large L-segregated sem regions (e.g. `sem sky` ±0.5EV) can score high —
   gain absorbed by L-bin medians manufactures a complementary field along
   L-isocontours. Skin dodges unaffected. GRPO veto (P≥0.9 → −1) could hit
   sky/person sem completions on fallback masks; neural masks in Colab do
   not change the L-segregation — flagged for post-freeze follow-up.
2. Strong *saturated* engine vignettes (amount ≤−0.3; plateau+ring shape)
   are not representable by the deg-4 field and can score high; quadratic
   and gentle (≥−0.15) vignettes score 0.0.

Adjacent fixes found en route: `layers.get_masks_for_scope` cache crash on
second call (`hit[0].shape` on a tuple); `save_srgb_float32` now writes
JPEG q92 4:4:4 (PIL q75/4:2:0 defaults banded skies enough to trip the
smudge detector) with an upper-only soft shoulder so near-blacks are not
toe-lifted (that asymmetry manufactured gain fields on smooth dark regions).

## GRPO reward (`training/train_grpo_cuda.py`)

Multiplicative gating: `R = R_quality·(1−P_smudge)·(1−P_band)·(1−P_clip)`,
hard veto `P_smudge ≥ 0.9 → −1.0` before any separation/alignment bonus;
gated severities excluded from the physics term to avoid double counting.

## run_04 renders (native res, all 5 photos)

Stress v2 = all 8 ops (exposure, oklab_wb, tone_curve+matte 0.03, hsl_shift,
grade, local grad+range −0.7EV, clarity_grain, vignette −0.18):

| Photo | stress penalty | smudge | banding px | auto penalty | auto smudge |
|---|---|---|---|---|---|
| 20261209_102427 (silhouette) | 0.0 | 0.009 | 0 | 0.0 | 0.0 |
| IMG_20261120_103628794 (auditorium) | 0.0 | 0.000 | 0 | 0.0 | 0.0 |
| IMG_20261202_182148434_HDR (dusk) | 0.0 | 0.000 | 0 | 0.0 | 0.0 |
| IMG_20261202_182206525_HDR (dusk) | 0.0 | 0.000 | 0 | 0.0 | 0.0 |
| IMG_20261209_120359121_HDR_PORTRAIT | 0.0 | 0.000 | 0 | 0.0 | 0.0 |

Zero smudges (max P=0.009, no issues), zero banding, all finite.

## Tests

`pytest tests/`: **71 passed, 2 skipped** (offline; neural/tokenizer skips).
New: `test_critic_calibration.py` (14), `test_schema_v2.py` (9: version
freeze, standalone-cells rejection, rad floor/EV caps, quantization,
canonical order, grad clamp, guided hair-halo, GRPO veto, XMP grade);
both CUDA `--smoke-test` CLIs still pass (in `test_streaming_and_resume.py`).
