# Phase-3 Fix Verification — run_03_fixes

Inputs `/Users/yogesh/Downloads/Vyse-testing` (5 photos) sha256-unchanged: **True**.
run_01/run_02 untouched. Renders: `renders/<stem>__stress.jpg`, `__auto.jpg` (native res).
Script: `scripts/run_phase3_fixes.py`; full data: `results.json`.

## Diagnosis (ablation on the portrait, 1024px preview)

**Floating grey box** — `cell_XX` masks were filled rectangles
(`vyse_engine/masks.py: cell_rect_mask`) blurred with sigma = feather_px/2
(22px on a 3072px-wide image for feather 45). At native res that is a hard
rectangle edge embossed into smooth regions.

**Jagged sky contour** — exact culprit chain, verified by ablation
(clip-fraction of pixels with any linear channel >1, cumulative):
exposure → 14.9% >1 · +tone_curve → 0.9% · +oklab_wb → 4.6% ·
**+hsl_shift → 0.0%**. `hsl_shift` was the only op that hard-clipped its
input (`np.clip(img,0,None)`) and output (`np.clip(edited_gamma,0,1)`,
old `vyse_engine/ops.py:117,126`), flattening 4.6% of pixels into a plateau
mid-chain; the plateau's wavy gamma=1 iso-boundary is the contour, then
`clarity_grain`'s micro-contrast amplified the kink and the old hard clip in
`save_srgb_float32` (`vyse_eye/image_io.py`, `np.clip(...,0,1)`) re-plated the
export. Secondary contributor: ungated hue weight on near-achromatic pixels
(satin sky S p10 = 0.033; hue angle is noise there) — hsl alone flagged
116 smooth pixels, max smooth grad 0.0182.

**Warm cast** — purely the stress plan's own `oklab_wb(delta_a=+0.01,
delta_b=+0.02)`: cumulative mean Oklab Δa/Δb after all 7 ops = (+0.0099,
+0.0190); exposure/tone/clarity/vignette each contribute |Δb| ≤ 0.0002,
hsl −0.0009 (slightly cooling). No engine bias. `vyse auto` branches contain
no WB op at all (`vyse_cli.py`: tone_curve ± vignette); tone_curve scales
(a,b) by one shared factor so hue angle is preserved exactly, exposure
scales a,b with L^(1/3) — no warmth drift mechanism. Perceived warmth in
stress was amplified by the exposure lift (same absolute b at higher L).

**Other audit finds**: `parse_cell_ref` used `lstrip("CELL_")`, which strips
the letters C/E/L from refs — `cell_E3` crashed with ValueError (columns
C, E, L unusable). tone_curve's chroma ratio `new_L/L` amplified chroma
near blacks (capped at 2.0 by a hard clip). clarity/tone used hard L clips.

## Fixes

1. `masks.py`: cell scopes are elliptical radial **Gaussian** masks
   (separable), sigma = 0.62·rect-half + 0.5·scaled feather; `feather_px`
   is resolution-scaled (authored at 1024px reference) → identical relative
   falloff at 512px and 12MP. Semantic-mask feather also scaled.
2. `ops.py`: `hsl_shift` — soft shoulders in/out (no hard clip anywhere),
   hue/sat/lightness weight gated by smoothstep(saturation) so achromatic
   pixels are untouched. `tone_curve` — soft L shoulder, regularised
   chroma ratio `(newL+0.02)/(L+0.02)` with soft cap. `clarity_grain` —
   soft L shoulder. `image_io.save_srgb_float32` + `renderer` — soft gamut
   shoulder at export instead of hard clip (`vyse_eye/oklab.py:
   soft_clip01/smoothstep01`).
3. `physics.py`: **smooth-region banding detector** — Gaussian-blurred
   (sigma ∝ size, so grain averages out) gradient+Laplacian comparison
   restricted to regions smooth *before*; flags coherent new edges
   (grad > max(0.010, 2.5×before) or laplacian > 0.005 & >3×before),
   penalty = min(1, 40·frac) once ≥20 px and ≥0.1% of smooth pixels flag.
   Runs unconditionally (the old halo check needed a mask that audit
   callers didn't pass, and the grid FF check was too coarse).
4. `read_guide.md`: cell masks documented as soft radial Gaussians;
   gentle EV (≤0.7) on smooth regions; feather is resolution-relative.
5. `grid_encoder.parse_cell_ref`: prefix strip fixed (`CELL_E3` works).

Honest detector limit: a *gentle* plateau kink (derivative jump ~0.001/px)
sits below JPEG-sky Laplacian noise at any blur scale we calibrated
(sigma 2–6), so per-pixel detection of that exact artefact is not claimed;
it is eliminated at the source by the soft shoulders (ablation clip
plateau 4.6%→0 with monotonic soft compression instead). The detector
catches inserted edges/steps (hard box, posterisation) and strong kinks —
the coherent-edge class that matters for GRPO reward shaping.

## Before vs after (Critic, portrait)

| Render | penalty before (run_02) | penalty after (run_03) | banding px |
|---|---|---|---|
| stress (all-7) | 0.0 | **0.0** | 0 |
| auto | 0.0 | **0.0** | 0 |
| old hard-box dodge (simulated, 1024px) | 0.0 (blind) | **0.44** | 5,436 (1.10% of smooth) |
| old banding step (simulated, 1024px) | 0.0 + clip only | **2.12** (banding sev 1.0) | 22,944 (4.66%) |

All 5 photos: fixed stress + auto Critic penalty 0.0, banding 0 px,
mean smooth-region grad moves ≤ +0.0002 (e.g. portrait stress
0.00071→0.00081). Planner still picks the same auto branches.

## Tests

New `tests/test_phase3_smooth_regions.py` (10 tests): old hard-box and
old banding step trigger penalty; fixed cell dodge clean on sky with
visible centre burn; Gaussian profile identical at 256px vs 1024px;
feather scaling; hsl near-white stability + saturated-colour still works;
tone/exposure/clarity clean on sky gradient; soft_clip01 monotonicity;
fixed all-7 stress on the real portrait clean. Updated the two tests whose
assumptions the new masks intentionally change
(`test_vyse_engine.py::test_local_dodge_burn_cell`,
`test_vyse_critic_e2e.py::test_halo_detector_triggers_on_unfeathered_mask`).
