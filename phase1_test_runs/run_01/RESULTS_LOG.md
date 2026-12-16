# Phase 1 Real-Photo Audit — run_01

- Input: `/Users/yogesh/Downloads/Vyse-testing`  |  Input untouched (sha256): **True**
- Files seen: ['20261209_102427.jpg', 'IMG_20261202_182148434_HDR.jpg', 'IMG_20261202_182206525_HDR.jpg', 'IMG_20261209_120359121_HDR_PORTRAIT.jpg']
- Unsupported/failed ingestion: none (all files attempted)

## Overall Summary

| Image | Resolution (displayed) / format | Eye ms | Engine ms (all-7 stress) | Critic ms | Photo-IR ws-tok / char4 | Critic penalty (auto) | Status |
|---|---|---|---|---|---|---|---|
| 20261209_102427.jpg | 3000x4000 JPEG | 434.5 | 8173.0 | 3109.7 | 436 / 1001 | 0.0 | **Warn** |
| IMG_20261202_182148434_HDR.jpg | 4096x3072 JPEG | 389.4 | 8249.3 | 3164.8 | 436 / 999 | 0.0 | **Warn** |
| IMG_20261202_182206525_HDR.jpg | 3072x4096 JPEG | 636.3 | 10914.6 | 3369.5 | 436 / 1000 | 0.0 | **Warn** |
| IMG_20261209_120359121_HDR_PORTRAIT.jpg | 3072x4096 JPEG | 453.8 | 8109.6 | 3098.6 | 436 / 1001 | 0.0 | **Warn** |

## Per-Photo Breakdown

### 20261209_102427.jpg — Warn
- **Visual ground truth:** Visual ground truth: deliberate backlit SILHOUETTE of a person in a stone fort window. Skin is essentially absent (camera sees the dark back of head/shoulders); the bright window rectangle is the SUBJECT, not a distraction; warm brown stone is the main skin-hue false-positive risk.
- Zones % (0..X): [1.03, 55.13, 11.09, 2.42, 0.39, 0.17, 0.14, 0.58, 2.48, 11.2, 15.37]
- Clipping: shadow 0.0% / highlight 0.0% | Kelvin est 6614K tint(a)=-0.0007 warmth(b)=-0.0038 | mean Oklab [0.365, -0.0007, -0.0038]
- Skin: 0.008% mean=[0.5615538954734802, 0.019748834893107414, 0.03856683894991875] | Key light: {'azimuth_deg': 188.83596285197788, 'elevation_deg': 44.395415212175216, 'strength': 0.00012900607781663552}
- Brightest cell: {'ref': 'K8', 'row': 7, 'col': 10, 'token': '93494804'} | Zooms: {"brightest": {"row": 7, "col": 10, "ms": 92.7, "shape": [8, 8, 4], "ll_min": 92, "ll_max": 93, "ll_mean": 92.6, "chars": 575}, "centre": {"row": 7, "col": 7, "ms": 93.3, "shape": [8, 8, 4], "ll_min": 15, "ll_max": 92, "ll_mean": 36.6, "chars": 575}}
- Layers (heuristic_fallback):
  - subject_skin: cover 0.007502237955729167% bbox=[527, 1094, 2734, 3727] mean=[0.5615538954734802, 0.019748834893107414, 0.03856683894991875] noise=0.0678
  - subject_body: cover 45.369720458984375% bbox=[363, 480, 2734, 3727] mean=[0.5110276341438293, -0.0016260924749076366, -0.007063299883157015] noise=0.2346
  - sky: cover 8.674367268880207% bbox=[527, 1289, 2906, 1797] mean=[0.9111618995666504, -0.01193232275545597, -0.021486254408955574] noise=0.0158
  - background: cover 53.37816874186198% bbox=[0, 0, 3000, 4000] mean=[0.22934338450431824, 0.0003988152020610869, -0.0004427302337717265] noise=0.0220
  - bright_distractions: cover 0.0006357828776041667% bbox=[1230, 2227, 1812, 2258] mean=[0.9757539629936218, -0.000134648522362113, -0.0028086795937269926] noise=0.0038
- `vyse auto`: rc=0 in 18088.2ms; stdout:
```
winner=branch#1 score=0.4109
 branch#0 score=-0.0014 penalty=0.800 sep=0.401
 branch#1 score=0.4109 penalty=0.000 sep=0.413
 branch#2 score=0.3773 penalty=0.000 sep=0.377
auto-retouched -> /Users/yogesh/Desktop/Vyse/phase1_test_runs/run_01/renders/20261209_102427__auto.jpg (branch 1)
```
- Critic(auto): penalty=0.0 clipΔ hi=0.001 sh=-0.083 halos=0 skinDrift=1.5° separation 0.3943->0.411 fixes=[]
  issues: none
- Critic(stress all-7): penalty=0.0 halos=0 skinDrift=0.8° issues=none
- Stress render: {'finite': True, 'min': -0.0024, 'max': 1.1663, 'mean': 0.2326, 'frac_out_of_0_1_linear': 0.01883} (finite=True)
- **Anomalies:**
  - Eye latency 434.5ms exceeds 300ms Phase-1 target (incl. decode+downscale)
  - Photo-IR 1001 chars/4 tokens > 650 target (whitespace tokens: 436)
  - subject_body covers 45.369720458984375% (~fixed centre ellipse prior, not a detected subject)
  - sky heuristic cover=8.674367268880207% bbox=(527, 1289, 2906, 1797)
  - key-light strength ~0 (mean gradient cancels); azimuth/elevation unreliable

### IMG_20261202_182148434_HDR.jpg — Warn
- **Visual ground truth:** Visual ground truth: dusk cityscape from a rooftop (landscape, EXIF=1). One small person at far bottom-left edge only. Warm building walls, laundry and lit windows are skin-hue false-positive risks; pink horizon + blue zenith makes single-Kelvin summary meaningless.
- Zones % (0..X): [0.39, 10.6, 13.54, 8.63, 6.26, 18.47, 18.84, 16.29, 6.76, 0.1, 0.11]
- Clipping: shadow 0.0% / highlight 0.024% | Kelvin est 6936K tint(a)=-0.0024 warmth(b)=-0.0145 | mean Oklab [0.4675, -0.0024, -0.0145]
- Skin: 2.172% mean=[0.6773379445075989, 0.034187354147434235, 0.03730808570981026] | Key light: {'azimuth_deg': 84.87176720427637, 'elevation_deg': 43.754681629884935, 'strength': 0.00031062869600478134}
- Brightest cell: {'ref': 'F9', 'row': 8, 'col': 5, 'token': '78525206'} | Zooms: {"brightest": {"row": 8, "col": 5, "ms": 100.7, "shape": [8, 8, 4], "ll_min": 76, "ll_max": 79, "ll_mean": 77.7, "chars": 575}, "centre": {"row": 7, "col": 7, "ms": 97.3, "shape": [8, 8, 4], "ll_min": 73, "ll_max": 76, "ll_mean": 74.9, "chars": 575}}
- Layers (heuristic_fallback):
  - subject_skin: cover 2.172342936197917% bbox=[0, 1680, 3296, 2440] mean=[0.6773379445075989, 0.034187354147434235, 0.03730808570981026] noise=0.0858
  - subject_body: cover 45.4681396484375% bbox=[0, 372, 3608, 2704] mean=[0.5607288479804993, 7.462015491910279e-05, -0.011390162631869316] noise=0.1296
  - sky: cover 24.423090616861977% bbox=[0, 388, 4096, 1380] mean=[0.6280888915061951, -0.0062553067691624165, -0.038077156990766525] noise=0.0590
  - background: cover 47.40549723307292% bbox=[0, 0, 4096, 3072] mean=[0.3579161465167999, -0.00414162315428257, -0.015195322223007679] noise=0.2096
  - bright_distractions: cover 0.06459554036458334% bbox=[260, 1756, 3384, 2432] mean=[0.9883140325546265, -0.0062106880359351635, 0.01849055290222168] noise=0.0062
- `vyse auto`: rc=0 in 20003.5ms; stdout:
```
winner=branch#1 score=0.3490
 branch#0 score=0.3292 penalty=0.000 sep=0.332
 branch#1 score=0.3490 penalty=0.000 sep=0.352
 branch#2 score=0.2842 penalty=0.000 sep=0.284
auto-retouched -> /Users/yogesh/Desktop/Vyse/phase1_test_runs/run_01/renders/IMG_20261202_182148434_HDR__auto.jpg (branch 1)
```
- Critic(auto): penalty=0.0 clipΔ hi=-0.004 sh=0.005 halos=0 skinDrift=0.15° separation 0.3244->0.3519 fixes=[]
  issues: none
- Critic(stress all-7): penalty=0.0 halos=0 skinDrift=4.75° issues=none
- Stress render: {'finite': True, 'min': -0.0138, 'max': 1.502, 'mean': 0.1716, 'frac_out_of_0_1_linear': 0.00481} (finite=True)
- **Anomalies:**
  - Eye latency 389.4ms exceeds 300ms Phase-1 target (incl. decode+downscale)
  - Photo-IR 999 chars/4 tokens > 650 target (whitespace tokens: 436)
  - skin mask covers 2.172% (skin mean [0.6773379445075989, 0.034187354147434235, 0.03730808570981026], chroma 0.051); verify vs visual ground truth - warm walls/stone/laundry false-positive risk
  - subject_body covers 45.4681396484375% (~fixed centre ellipse prior, not a detected subject)
  - sky heuristic cover=24.423090616861977% bbox=(0, 388, 4096, 1380)
  - key-light strength ~0 (mean gradient cancels); azimuth/elevation unreliable

### IMG_20261202_182206525_HDR.jpg — Warn
- **Visual ground truth:** Visual ground truth: SAME dusk cityscape seconds later, stored 4096x3072 with EXIF orientation 6 (intended portrait 3072x4096). Pre-fix loader analysed it sideways; post-fix loader transposes. Near-duplicate of the previous photo, so telemetry should match it closely - a built-in consistency check.
- Zones % (0..X): [0.25, 9.35, 14.63, 6.13, 17.39, 16.0, 15.85, 13.21, 6.97, 0.1, 0.11]
- Clipping: shadow 0.0% / highlight 0.026% | Kelvin est 7179K tint(a)=-0.0049 warmth(b)=-0.0226 | mean Oklab [0.4551, -0.0049, -0.0226]
- Skin: 2.109% mean=[0.6671963334083557, 0.0343460813164711, 0.03779419884085655] | Key light: {'azimuth_deg': 71.59379952034861, 'elevation_deg': 44.227690314947786, 'strength': 0.00016512657697669532}
- Brightest cell: {'ref': 'F10', 'row': 9, 'col': 5, 'token': '78535206'} | Zooms: {"brightest": {"row": 9, "col": 5, "ms": 109.5, "shape": [8, 8, 4], "ll_min": 75, "ll_max": 79, "ll_mean": 78.0, "chars": 575}, "centre": {"row": 7, "col": 7, "ms": 112.8, "shape": [8, 8, 4], "ll_min": 66, "ll_max": 72, "ll_mean": 68.8, "chars": 575}}
- Layers (heuristic_fallback):
  - subject_skin: cover 2.109018961588542% bbox=[0, 2468, 2728, 3252] mean=[0.6671963334083557, 0.0343460813164711, 0.03779419884085655] noise=0.0895
  - subject_body: cover 45.797856648763016% bbox=[0, 492, 2728, 3608] mean=[0.5543686747550964, -0.0033458806574344635, -0.021036922931671143] noise=0.1437
  - sky: cover 14.188893636067709% bbox=[0, 1024, 3044, 1840] mean=[0.6069785356521606, -0.009802425280213356, -0.04800063371658325] noise=0.0450
  - background: cover 51.07816060384115% bbox=[0, 0, 3072, 4096] mean=[0.3572867512702942, -0.006022829096764326, -0.02289138175547123] noise=0.1931
  - bright_distractions: cover 0.061543782552083336% bbox=[268, 2560, 2816, 3256] mean=[0.9888755083084106, -0.006121728103607893, 0.016769342124462128] noise=0.0057
- `vyse auto`: rc=0 in 24350.6ms; stdout:
```
winner=branch#1 score=0.3908
 branch#0 score=0.3745 penalty=0.000 sep=0.378
 branch#1 score=0.3908 penalty=0.000 sep=0.394
 branch#2 score=0.3222 penalty=0.000 sep=0.322
auto-retouched -> /Users/yogesh/Desktop/Vyse/phase1_test_runs/run_01/renders/IMG_20261202_182206525_HDR__auto.jpg (branch 1)
```
- Critic(auto): penalty=0.0 clipΔ hi=-0.006 sh=0.008 halos=0 skinDrift=0.34° separation 0.3682->0.3935 fixes=[]
  issues: none
- Critic(stress all-7): penalty=0.0 halos=0 skinDrift=4.66° issues=none
- Stress render: {'finite': True, 'min': -0.0138, 'max': 1.4522, 'mean': 0.1653, 'frac_out_of_0_1_linear': 0.00446} (finite=True)
- **Anomalies:**
  - EXIF orientation 6 present (loader now transposes; pre-fix analysed sideways)
  - Eye latency 636.3ms exceeds 300ms Phase-1 target (incl. decode+downscale)
  - Photo-IR 1000 chars/4 tokens > 650 target (whitespace tokens: 436)
  - skin mask covers 2.109% (skin mean [0.6671963334083557, 0.0343460813164711, 0.03779419884085655], chroma 0.051); verify vs visual ground truth - warm walls/stone/laundry false-positive risk
  - subject_body covers 45.797856648763016% (~fixed centre ellipse prior, not a detected subject)
  - sky heuristic cover=14.188893636067709% bbox=(0, 1024, 3044, 1840)
  - key-light strength ~0 (mean gradient cancels); azimuth/elevation unreliable

### IMG_20261209_120359121_HDR_PORTRAIT.jpg — Warn
- **Visual ground truth:** Visual ground truth: sunlit outdoor PORTRAIT - man in white/red t-shirt leaning on a stone fort wall, face/hands/arms genuinely skin, bright hazy sky left, green foliage. Stored 4096x3072 EXIF orientation 6 (intended portrait). This is the audit's positive control for skin detection: skin mask should fire on face/forearms, NOT on sky/stone/white shirt; sky heuristic is challenged because sky is on the LEFT after transpose is handled correctly (top-of-frame assumption still applies post-transpose).
- Zones % (0..X): [0.0, 6.02, 5.76, 2.95, 5.01, 5.4, 5.68, 8.0, 15.85, 30.98, 14.36]
- Clipping: shadow 0.0% / highlight 0.0% | Kelvin est 6492K tint(a)=-0.0044 warmth(b)=0.0003 | mean Oklab [0.6924, -0.0044, 0.0003]
- Skin: 2.124% mean=[0.609846293926239, 0.07464735954999924, 0.0456109456717968] | Key light: {'azimuth_deg': 95.75911940031732, 'elevation_deg': 42.82099381436826, 'strength': 0.0006027525488740609}
- Brightest cell: {'ref': 'O6', 'row': 5, 'col': 14, 'token': '94505000'} | Zooms: {"brightest": {"row": 5, "col": 14, "ms": 106.2, "shape": [8, 8, 4], "ll_min": 93, "ll_max": 94, "ll_mean": 94.0, "chars": 575}, "centre": {"row": 7, "col": 7, "ms": 96.2, "shape": [8, 8, 4], "ll_min": 18, "ll_max": 69, "ll_mean": 37.0, "chars": 575}}
- Layers (heuristic_fallback):
  - subject_skin: cover 2.123514811197917% bbox=[244, 1668, 3068, 3700] mean=[0.609846293926239, 0.07464735954999924, 0.0456109456717968] noise=0.1612
  - subject_body: cover 45.495351155598954% bbox=[244, 492, 3068, 3700] mean=[0.7642760872840881, 0.0011837537167593837, 0.0018495289841666818] noise=0.1046
  - sky: cover 44.177373250325516% bbox=[0, 0, 3072, 1840] mean=[0.8597877025604248, -0.008933000266551971, -0.02111745998263359] noise=0.0615
  - background: cover 28.38274637858073% bbox=[0, 1840, 3072, 4096] mean=[0.43686866760253906, -0.007456293795257807, 0.022012727335095406] noise=0.3370
  - bright_distractions: cover 0.6923675537109375% bbox=[1092, 1840, 3072, 3692] mean=[0.9271241426467896, -0.000194360880414024, 0.0011937388917431235] noise=0.0027
- `vyse auto`: rc=0 in 19136.9ms; stdout:
```
winner=branch#1 score=0.1558
 branch#0 score=0.1214 penalty=0.000 sep=0.123
 branch#1 score=0.1558 penalty=0.000 sep=0.157
 branch#2 score=0.1140 penalty=0.000 sep=0.114
auto-retouched -> /Users/yogesh/Desktop/Vyse/phase1_test_runs/run_01/renders/IMG_20261209_120359121_HDR_PORTRAIT__auto.jpg (branch 1)
```
- Critic(auto): penalty=0.0 clipΔ hi=0.024 sh=0.0 halos=0 skinDrift=0.0° separation 0.1231->0.1565 fixes=[]
  issues: none
- Critic(stress all-7): penalty=0.0 halos=0 skinDrift=5.37° issues=none
- Stress render: {'finite': True, 'min': -0.0241, 'max': 1.4403, 'mean': 0.4508, 'frac_out_of_0_1_linear': 0.01188} (finite=True)
- **Anomalies:**
  - EXIF orientation 6 present (loader now transposes; pre-fix analysed sideways)
  - Eye latency 453.8ms exceeds 300ms Phase-1 target (incl. decode+downscale)
  - Photo-IR 1001 chars/4 tokens > 650 target (whitespace tokens: 436)
  - skin mask covers 2.124% (skin mean [0.609846293926239, 0.07464735954999924, 0.0456109456717968], chroma 0.087); verify vs visual ground truth - warm walls/stone/laundry false-positive risk
  - subject_body covers 45.495351155598954% (~fixed centre ellipse prior, not a detected subject)
  - sky heuristic cover=44.177373250325516% bbox=(0, 0, 3072, 1840)
  - key-light strength ~0 (mean gradient cancels); azimuth/elevation unreliable

## Exports

```json
{
  "20261209_102427.jpg": {
    "returncode": 0,
    "xmp_bytes": 2048,
    "cube_bytes": 884768,
    "cube_lines": 32770,
    "cube_header_ok": true,
    "cube_expected_values": 32768,
    "xmp_contains_edit_ops": true
  },
  "IMG_20261202_182148434_HDR.jpg": {
    "returncode": 0,
    "xmp_bytes": 2059,
    "cube_bytes": 884768,
    "cube_lines": 32770,
    "cube_header_ok": true,
    "cube_expected_values": 32768,
    "xmp_contains_edit_ops": true
  },
  "IMG_20261202_182206525_HDR.jpg": {
    "returncode": 0,
    "xmp_bytes": 2059,
    "cube_bytes": 884768,
    "cube_lines": 32770,
    "cube_header_ok": true,
    "cube_expected_values": 32768,
    "xmp_contains_edit_ops": true
  },
  "IMG_20261209_120359121_HDR_PORTRAIT.jpg": {
    "returncode": 0,
    "xmp_bytes": 2068,
    "cube_bytes": 884768,
    "cube_lines": 32770,
    "cube_header_ok": true,
    "cube_expected_values": 32768,
    "xmp_contains_edit_ops": true
  }
}
```

## Bugs Fixed During This Audit

1. EXIF orientation ignored by vyse_eye/image_io.load_srgb_float32 (orientation-6 photo analysed sideways; sky/top-of-frame heuristics broken). Fixed via PIL ImageOps.exif_transpose for both path and PIL inputs; regression tests in tests/test_audit_fixes.py.
2. Vyse-Eye latency/memory at 12MP: 6,079ms on IMG_…182206525 pre-fix (full-res float64 Oklab, computed twice). Fixed: analysis capped at 1024px (Engine stays native-res, zoom_cell stays native-res), semantic_layers() accepts precomputed Oklab, layer bboxes rescaled to original coordinates. Post-fix Eye ~300-420ms incl. decode.
3. hsl_shift crash on real photos: _hsl_to_rgb indexed scalar 0 channels (`0[sel]` TypeError) for hue segments 2/3/5; unit tests never exercised hsl_shift. Fixed by broadcasting scalar channels; regression test test_hsl_shift_all_hue_segments covers all 6 hue segments.

## Phase 1 Readiness Verdict

**Solid enough to move to Phase 2** — after the fixes below the full pipeline
(Eye → auto Best-of-3 → all-7 stress → Critic → exports) ran crash-free and
finite on all 4 real 12MP photos, input files untouched (sha256 verified).
Critic penalty was 0.0 on every auto/stress pair; no false halo/clipping alerts
fired. All 4 photos rate **Warn**, not Fail, for the heuristic/latency reasons below.

### Measured headline numbers (run_01)
- Eye: 389–636ms at 12MP (incl. decode+downscale; was 6,079ms pre-fix). Target 300ms: close, not met.
- Engine all-7 stress (native res): 8.1–10.9s/photo. `vyse auto` CLI total: 18.1–24.4s. Critic: 3.1–3.4s/pair. Peak RSS ~2.5–2.9GB.
- Photo-IR: 436 whitespace tokens (within 650) but ~1,000 by the chars/4 estimator — real BPE count unmeasured; budget risk stands.
- Stress renders finite everywhere; linear range exceeded [0,1] on 0.4–1.9% of pixels (expected mid-chain gamut excursion, clipped only on export).
- Exports: .xmp (2.0KB, contains edit_ops) + .cube (32³ = 32,770 lines) valid for all 4 photos.

### Heuristic limitations Phase 2 must solve (prioritised)
1. **subject_body is a fixed centre ellipse** — 45.4%/45.5%/45.8% coverage on every photo regardless of content. Neural subject segmentation (SAM2/FastSAM) required; until then don't trust subject_body-scoped ops.
2. **Skin false positives on warm architecture** — 2.1–2.2% 'skin' (chroma only 0.051, bbox spanning half the frame) on both people-free cityscapes (walls/laundry/lit concrete), while correctly ~0.01% on the silhouette, and on the genuine sunlit portrait it fires at the same 2.12% with stronger chroma (0.087) but a frame-spanning scattered bbox (face/arms + stone/foliage) - right amount, wrong localisation. Colour-only skin model needs chroma floor + neural person mask.
3. **Sky heuristic misses dusk sky** — 'top 45% + L>0.55 + b<0.02' caught 24% (landscape) / 14% (portrait) of the same pink-blue sky; the pink horizon (b>0) is excluded by construction.
4. **Single-mean Kelvin / key-light are weak** — dusk cityscapes read 6,936–7,179K (blue-zenith dominated mean hides the warm horizon); key-light strength ~1–3×10⁻⁴ (mean gradient cancels) so azimuth/elevation are noise. Needs region-wise WB + a real lighting estimator.
5. **Token budget unproven** — whitespace count (436) flatters; measure with the actual Qwen tokenizer in Phase 3 and trim header/grid formatting if >650.
6. **Full-res Engine/Critic latency & RAM** — seconds-to-tens-of-seconds and ~2.7GB peak at 12MP (float64 Oklab temporaries). Phase 2/3: downscaled preview renders for branch search, float32/chunked colour math, or Metal/GPU backend; keep final render native-res.
7. **Zone-X band ≠ clipping** — silhouette has 15.4% 'Zone X' with 0.0% clipped pixels (Zone X band starts at L≈0.91 in our 11-band split). Read Guide/Critic already key on clip %, but Phase 2 docs should state this explicitly to avoid model misreads.
8. **Near-duplicate consistency is partial** — the HDR pair (same scene, seconds apart, different framing/orientation) agrees on mean Oklab/skin/Kelvin but Zone IV differs 6.3% vs 17.4% (framing + HDR variance). Acceptable, but Photo-IR is framing-sensitive by design.

### Not observed (honest negatives)
- No halo false positives: 0 halo adjacencies on untouched originals and on auto/stress renders (16×16 analysis grid may simply be too coarse to trigger FF>75 next to FF<15).
- No skin false positive on the silhouette's warm stone (0.008% 'skin') — dark stone falls below the model's lightness/chroma gates.
- No load failures: all 4 files are plain RGB JPEGs; HEIC/RGBA/grayscale/RAW paths remain untested by real files (RGBA/grayscale covered by unit tests only).
