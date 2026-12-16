# Phase 2 Real-Photo Audit — run_02

- Input: `/Users/yogesh/Downloads/Vyse-testing`  |  Input untouched (sha256): **True**
- Files seen: ['20261209_102427.jpg', 'IMG_20261120_103628794.jpg', 'IMG_20261202_182148434_HDR.jpg', 'IMG_20261202_182206525_HDR.jpg', 'IMG_20261209_120359121_HDR_PORTRAIT.jpg']
- Unsupported/failed ingestion: none (all files attempted)

## Overall Summary

| Image | Resolution (displayed) / format | Eye ms | Engine ms (all-7 stress) | Critic ms | Photo-IR ws-tok / char4 / REAL | Critic penalty (auto) | Status |
|---|---|---|---|---|---|---|---|
| 20261209_102427.jpg | 3000x4000 JPEG | 8176.9 | 6031.1 | 2357.1 | 39 / 166 / 639 | 0.0 | **Warn** |
| IMG_20261120_103628794.jpg | 3072x4096 JPEG | 2244.3 | 6412.9 | 2724.4 | 39 / 166 / 641 | 0.0 | **Warn** |
| IMG_20261202_182148434_HDR.jpg | 4096x3072 JPEG | 1781.4 | 6418.3 | 2320.8 | 39 / 166 / 635 | 0.0 | **Warn** |
| IMG_20261202_182206525_HDR.jpg | 3072x4096 JPEG | 1847.3 | 6213.1 | 2488.4 | 39 / 166 / 636 | 0.0 | **Warn** |
| IMG_20261209_120359121_HDR_PORTRAIT.jpg | 3072x4096 JPEG | 1690.4 | 6162.0 | 2431.1 | 39 / 166 / 642 | 0.0 | **Warn** |

## Per-Photo Breakdown

### 20261209_102427.jpg — Warn
- **Visual ground truth:** Visual ground truth: deliberate backlit SILHOUETTE of a person in a stone fort window. Skin is essentially absent (camera sees the dark back of head/shoulders); the bright window rectangle is the SUBJECT, not a distraction; warm brown stone is the main skin-hue false-positive risk.
- Zones % (0..X): [1.03, 55.13, 11.09, 2.42, 0.39, 0.17, 0.14, 0.58, 2.48, 11.2, 15.37]
- Clipping: shadow 0.0% / highlight 0.0% | Kelvin est 6614K tint(a)=-0.0007 warmth(b)=-0.0038 | mean Oklab [0.365, -0.0007, -0.0038]
- Skin: 0.0% mean=None | Key light: {'mode': 'diffuse/ambiguous', 'azimuth_deg': None, 'elevation_deg': None, 'strength': 0.005265297833830118, 'confidence': 0.107}
- Brightest cell: {'ref': 'K8', 'row': 7, 'col': 10, 'token': '93494804'} | Zooms: {"brightest": {"row": 7, "col": 10, "ms": 144.2, "shape": [8, 8, 4], "ll_min": 92, "ll_max": 93, "ll_mean": 92.6, "chars": 575}, "centre": {"row": 7, "col": 7, "ms": 97.6, "shape": [8, 8, 4], "ll_min": 15, "ll_max": 92, "ll_mean": 36.6, "chars": 575}}
- Layers (heuristic_fallback):
  - subject_skin: cover 0.0% bbox=None mean=None noise=0.0000
  - subject_body: cover 12.352498372395832% bbox=[375, 1539, 2500, 4000] mean=[0.11730507761240005, 0.0031236261129379272, -0.007551504764705896] noise=0.0097
  - sky: cover 27.2369384765625% bbox=[0, 23, 2984, 3785] mean=[0.8803504109382629, -0.008250432088971138, -0.011054085567593575] noise=0.0235
  - background: cover 60.410563151041664% bbox=[0, 0, 3000, 4000] mean=[0.18376365303993225, 0.0019329573260620236, 0.00024544112966395915] noise=0.0395
  - bright_distractions: cover 0.0006357828776041667% bbox=[1227, 2242, 1316, 2586] mean=[0.9693999290466309, -0.0003302670083940029, -0.0014261605683714151] noise=0.0083
- `vyse auto`: rc=0 in 1811.2ms; stdout:
```
winner=branch#1 score=0.4162
 branch#0 score=0.0039 penalty=0.800 sep=0.404
 branch#1 score=0.4162 penalty=0.000 sep=0.416
 branch#2 score=0.3758 penalty=0.000 sep=0.376
auto-retouched -> /Users/yogesh/Desktop/Vyse/phase2_test_runs/run_02/renders/20261209_102427__auto.jpg (branch 1)
```
- Critic(auto): penalty=0.0 clipΔ hi=0.001 sh=-0.083 halos=0 skinDrift=1.5° separation 0.3943->0.411 fixes=[]
  issues: none
- Critic(stress all-7): penalty=0.0 halos=0 skinDrift=0.8° issues=none
- Stress render: {'finite': True, 'min': -0.0024, 'max': 1.1663, 'mean': 0.2326, 'frac_out_of_0_1_linear': 0.01883} (finite=True)
- **Anomalies:**
  - Eye latency 8176.9ms exceeds 300ms Phase-1 target (incl. decode+downscale)
  - sky heuristic cover=27.2369384765625% bbox=(0, 23, 2984, 3785)

### IMG_20261120_103628794.jpg — Warn
- **Visual ground truth:** Visual ground truth: auditorium talk photo (stored sideways, EXIF to be honoured) - bright projection screen with QR codes dominates, speaker at podium bottom, audience heads foreground right. Skin: speaker face/forearms only; screen is a giant bright rectangle (not a distraction to burn blindly).
- Zones % (0..X): [0.0, 15.06, 20.89, 10.21, 12.33, 10.28, 13.47, 2.62, 0.58, 11.67, 2.87]
- Clipping: shadow 0.0% / highlight 0.0% | Kelvin est 6580K tint(a)=0.0063 warmth(b)=-0.0027 | mean Oklab [0.4366, 0.0063, -0.0027]
- Skin: 0.136% mean=[0.3445752263069153, 0.03878674656152725, 0.05676782876253128] | Key light: {'mode': 'diffuse/ambiguous', 'azimuth_deg': None, 'elevation_deg': None, 'strength': 0.017143599689006805, 'confidence': 0.062}
- Brightest cell: {'ref': 'N9', 'row': 8, 'col': 13, 'token': '94474703'} | Zooms: {"brightest": {"row": 8, "col": 13, "ms": 162.3, "shape": [8, 8, 4], "ll_min": 93, "ll_max": 94, "ll_mean": 93.9, "chars": 575}, "centre": {"row": 7, "col": 7, "ms": 101.0, "shape": [8, 8, 4], "ll_min": 73, "ll_max": 88, "ll_mean": 85.2, "chars": 575}}
- Layers (heuristic_fallback):
  - subject_skin: cover 0.13593037923177081% bbox=[372, 2492, 628, 2864] mean=[0.3445752263069153, 0.03878674656152725, 0.05676782876253128] noise=0.0490
  - subject_body: cover 4.5070648193359375% bbox=[0, 2344, 3072, 4096] mean=[0.23255327343940735, 0.005124872550368309, 0.006270354148000479] noise=0.0499
  - sky: cover 0.0% bbox=None mean=None noise=0.0000
  - background: cover 95.49293518066406% bbox=[0, 0, 3072, 4096] mean=[0.4462083876132965, 0.006374833174049854, -0.0031013861298561096] noise=0.2558
  - bright_distractions: cover 2.7950286865234375% bbox=[44, 408, 3072, 2644] mean=[0.9491178393363953, -0.018752366304397583, -0.02120625600218773] noise=0.0043
- `vyse auto`: rc=0 in 1948.2ms; stdout:
```
winner=branch#1 score=0.4633
 branch#0 score=0.4465 penalty=0.100 sep=0.500
 branch#1 score=0.4633 penalty=0.100 sep=0.514
 branch#2 score=0.3935 penalty=0.100 sep=0.444
 suggested 1-step fixes: [{'op': 'clarity_grain', 'scope': 'global', 'micro_contrast': -0.15}]
auto-retouched -> /Users/yogesh/Desktop/Vyse/phase2_test_runs/run_02/renders/IMG_20261120_103628794__auto.jpg (branch 1)
```
- Critic(auto): penalty=0.0 clipΔ hi=0.037 sh=0.0 halos=0 skinDrift=0.22° separation 0.4846->0.5048 fixes=[]
  issues: none
- Critic(stress all-7): penalty=0.0 halos=0 skinDrift=2.31° issues=none
- Stress render: {'finite': True, 'min': -0.0234, 'max': 1.2697, 'mean': 0.1991, 'frac_out_of_0_1_linear': 0.02022} (finite=True)
- **Anomalies:**
  - EXIF orientation 6 present (loader now transposes; pre-fix analysed sideways)
  - Eye latency 2244.3ms exceeds 300ms Phase-1 target (incl. decode+downscale)
  - sky heuristic cover=0.0% bbox=None
  - 2 halo-risk cell adjacencies on the UNTOUCHED original (content edges, e.g. window/person boundary) - Critic halo check cannot distinguish mask halos from scene edges

### IMG_20261202_182148434_HDR.jpg — Warn
- **Visual ground truth:** Visual ground truth: dusk cityscape from a rooftop (landscape, EXIF=1). One small person at far bottom-left edge only. Warm building walls, laundry and lit windows are skin-hue false-positive risks; pink horizon + blue zenith makes single-Kelvin summary meaningless.
- Zones % (0..X): [0.39, 10.6, 13.54, 8.63, 6.26, 18.47, 18.84, 16.29, 6.76, 0.1, 0.11]
- Clipping: shadow 0.0% / highlight 0.024% | Kelvin est 6936K tint(a)=-0.0024 warmth(b)=-0.0145 | mean Oklab [0.4675, -0.0024, -0.0145]
- Skin: 0.0% mean=None | Key light: {'mode': 'diffuse/ambiguous', 'azimuth_deg': None, 'elevation_deg': None, 'strength': 0.014311961829662323, 'confidence': 0.042}
- Brightest cell: {'ref': 'F9', 'row': 8, 'col': 5, 'token': '78525206'} | Zooms: {"brightest": {"row": 8, "col": 5, "ms": 134.7, "shape": [8, 8, 4], "ll_min": 76, "ll_max": 79, "ll_mean": 77.7, "chars": 575}, "centre": {"row": 7, "col": 7, "ms": 92.1, "shape": [8, 8, 4], "ll_min": 73, "ll_max": 76, "ll_mean": 74.9, "chars": 575}}
- Layers (heuristic_fallback):
  - subject_skin: cover 0.0% bbox=None mean=None noise=0.0000
  - subject_body: cover 0.6946563720703125% bbox=[1644, 2356, 2744, 3072] mean=[0.20661786198616028, -0.0017963162390515208, -0.003076741239055991] noise=0.0451
  - sky: cover 62.30608622233073% bbox=[0, 0, 4096, 2056] mean=[0.5968111157417297, -0.002516132779419422, -0.029099388048052788] noise=0.1123
  - background: cover 36.999257405598954% bbox=[0, 1616, 4096, 3072] mean=[0.2546233832836151, -0.002086314372718334, 0.009736302308738232] noise=0.0964
  - bright_distractions: cover 0.10515848795572917% bbox=[260, 1756, 3384, 2432] mean=[0.9726884365081787, -0.00783048290759325, 0.025188125669956207] noise=0.0252
- `vyse auto`: rc=0 in 1963.5ms; stdout:
```
winner=branch#1 score=0.3507
 branch#0 score=0.3317 penalty=0.000 sep=0.333
 branch#1 score=0.3507 penalty=0.000 sep=0.352
 branch#2 score=0.2862 penalty=0.000 sep=0.286
auto-retouched -> /Users/yogesh/Desktop/Vyse/phase2_test_runs/run_02/renders/IMG_20261202_182148434_HDR__auto.jpg (branch 1)
```
- Critic(auto): penalty=0.0 clipΔ hi=-0.004 sh=0.005 halos=0 skinDrift=0.15° separation 0.3244->0.3519 fixes=[]
  issues: none
- Critic(stress all-7): penalty=0.0 halos=0 skinDrift=4.75° issues=none
- Stress render: {'finite': True, 'min': -0.0138, 'max': 1.502, 'mean': 0.1716, 'frac_out_of_0_1_linear': 0.00481} (finite=True)
- **Anomalies:**
  - Eye latency 1781.4ms exceeds 300ms Phase-1 target (incl. decode+downscale)
  - sky heuristic cover=62.30608622233073% bbox=(0, 0, 4096, 2056)

### IMG_20261202_182206525_HDR.jpg — Warn
- **Visual ground truth:** Visual ground truth: SAME dusk cityscape seconds later, stored 4096x3072 with EXIF orientation 6 (intended portrait 3072x4096). Pre-fix loader analysed it sideways; post-fix loader transposes. Near-duplicate of the previous photo, so telemetry should match it closely - a built-in consistency check.
- Zones % (0..X): [0.25, 9.35, 14.63, 6.13, 17.39, 16.0, 15.85, 13.21, 6.97, 0.1, 0.11]
- Clipping: shadow 0.0% / highlight 0.026% | Kelvin est 7179K tint(a)=-0.0049 warmth(b)=-0.0226 | mean Oklab [0.4551, -0.0049, -0.0226]
- Skin: 0.0% mean=None | Key light: {'mode': 'directional', 'azimuth_deg': 358.04420835865704, 'elevation_deg': 40.66868187232765, 'strength': 0.008300107903778553, 'confidence': 0.152}
- Brightest cell: {'ref': 'F10', 'row': 9, 'col': 5, 'token': '78535206'} | Zooms: {"brightest": {"row": 9, "col": 5, "ms": 113.5, "shape": [8, 8, 4], "ll_min": 75, "ll_max": 79, "ll_mean": 78.0, "chars": 575}, "centre": {"row": 7, "col": 7, "ms": 105.6, "shape": [8, 8, 4], "ll_min": 66, "ll_max": 72, "ll_mean": 68.8, "chars": 575}}
- Layers (heuristic_fallback):
  - subject_skin: cover 0.0% bbox=None mean=None noise=0.0000
  - subject_body: cover 0.0659942626953125% bbox=[308, 3480, 708, 3652] mean=[0.12541638314723969, -0.0023811860010027885, 0.003360099159181118] noise=0.0130
  - sky: cover 66.6815439860026% bbox=[0, 0, 3072, 2856] mean=[0.5603667497634888, -0.005737789440900087, -0.037814538925886154] noise=0.1486
  - background: cover 33.25246175130208% bbox=[0, 2420, 3072, 4096] mean=[0.24451495707035065, -0.003268346656113863, 0.007724721450358629] noise=0.0710
  - bright_distractions: cover 0.10401407877604167% bbox=[268, 2560, 2816, 3256] mean=[0.9706361889839172, -0.008884727954864502, 0.027082372456789017] noise=0.0258
- `vyse auto`: rc=0 in 1943.9ms; stdout:
```
winner=branch#1 score=0.3920
 branch#0 score=0.3755 penalty=0.000 sep=0.377
 branch#1 score=0.3920 penalty=0.000 sep=0.393
 branch#2 score=0.3234 penalty=0.000 sep=0.323
auto-retouched -> /Users/yogesh/Desktop/Vyse/phase2_test_runs/run_02/renders/IMG_20261202_182206525_HDR__auto.jpg (branch 1)
```
- Critic(auto): penalty=0.0 clipΔ hi=-0.006 sh=0.008 halos=0 skinDrift=0.34° separation 0.3682->0.3935 fixes=[]
  issues: none
- Critic(stress all-7): penalty=0.0 halos=0 skinDrift=4.66° issues=none
- Stress render: {'finite': True, 'min': -0.0138, 'max': 1.4522, 'mean': 0.1653, 'frac_out_of_0_1_linear': 0.00446} (finite=True)
- **Anomalies:**
  - EXIF orientation 6 present (loader now transposes; pre-fix analysed sideways)
  - Eye latency 1847.3ms exceeds 300ms Phase-1 target (incl. decode+downscale)
  - sky heuristic cover=66.6815439860026% bbox=(0, 0, 3072, 2856)

### IMG_20261209_120359121_HDR_PORTRAIT.jpg — Warn
- **Visual ground truth:** Visual ground truth: sunlit outdoor PORTRAIT - man in white/red t-shirt leaning on a stone fort wall, face/hands/arms genuinely skin, bright hazy sky left, green foliage. Stored 4096x3072 EXIF orientation 6 (intended portrait). This is the audit's positive control for skin detection: skin mask should fire on face/forearms, NOT on sky/stone/white shirt; sky heuristic is challenged because sky is on the LEFT after transpose is handled correctly (top-of-frame assumption still applies post-transpose).
- Zones % (0..X): [0.0, 6.02, 5.76, 2.95, 5.01, 5.4, 5.68, 8.0, 15.85, 30.98, 14.36]
- Clipping: shadow 0.0% / highlight 0.0% | Kelvin est 6492K tint(a)=-0.0044 warmth(b)=0.0003 | mean Oklab [0.6924, -0.0044, 0.0003]
- Skin: 1.592% mean=[0.6442016363143921, 0.08738982677459717, 0.05169137194752693] | Key light: {'mode': 'diffuse/ambiguous', 'azimuth_deg': None, 'elevation_deg': None, 'strength': 0.026714561507105827, 'confidence': 0.07}
- Brightest cell: {'ref': 'O6', 'row': 5, 'col': 14, 'token': '94505000'} | Zooms: {"brightest": {"row": 5, "col": 14, "ms": 122.8, "shape": [8, 8, 4], "ll_min": 93, "ll_max": 94, "ll_mean": 94.0, "chars": 575}, "centre": {"row": 7, "col": 7, "ms": 94.3, "shape": [8, 8, 4], "ll_min": 18, "ll_max": 69, "ll_mean": 37.0, "chars": 575}}
- Layers (heuristic_fallback):
  - subject_skin: cover 1.5923817952473958% bbox=[1320, 1684, 1988, 3692] mean=[0.6442016363143921, 0.08738982677459717, 0.05169137194752693] noise=0.1113
  - subject_body: cover 16.904449462890625% bbox=[940, 1544, 2444, 4096] mean=[0.4965900182723999, 0.0169148538261652, -0.0013315696269273758] noise=0.2863
  - sky: cover 50.72148640950521% bbox=[0, 0, 3072, 2588] mean=[0.8627786636352539, -0.007969081401824951, -0.01872153952717781] noise=0.0599
  - background: cover 32.37406412760417% bbox=[0, 2072, 3072, 4096] mean=[0.5261111855506897, -0.009904759004712105, 0.030833818018436432] noise=0.2631
  - bright_distractions: cover 0.075531005859375% bbox=[1696, 2228, 2208, 3388] mean=[0.9516089558601379, 0.008055348880589008, -0.002358586061745882] noise=0.0133
- `vyse auto`: rc=0 in 2351.1ms; stdout:
```
winner=branch#1 score=0.1553
 branch#0 score=0.1245 penalty=0.000 sep=0.125
 branch#1 score=0.1553 penalty=0.000 sep=0.156
 branch#2 score=0.1167 penalty=0.000 sep=0.117
auto-retouched -> /Users/yogesh/Desktop/Vyse/phase2_test_runs/run_02/renders/IMG_20261209_120359121_HDR_PORTRAIT__auto.jpg (branch 1)
```
- Critic(auto): penalty=0.0 clipΔ hi=0.024 sh=0.0 halos=0 skinDrift=0.0° separation 0.1231->0.1565 fixes=[]
  issues: none
- Critic(stress all-7): penalty=0.0 halos=0 skinDrift=5.37° issues=none
- Stress render: {'finite': True, 'min': -0.0241, 'max': 1.4403, 'mean': 0.4508, 'frac_out_of_0_1_linear': 0.01188} (finite=True)
- **Anomalies:**
  - EXIF orientation 6 present (loader now transposes; pre-fix analysed sideways)
  - Eye latency 1690.4ms exceeds 300ms Phase-1 target (incl. decode+downscale)
  - skin mask covers 1.592% (skin mean [0.6442016363143921, 0.08738982677459717, 0.05169137194752693], chroma 0.102); verify vs visual ground truth - warm walls/stone/laundry false-positive risk
  - sky heuristic cover=50.72148640950521% bbox=(0, 0, 3072, 2588)


## Phase 1 (run_01) vs Phase 2 (run_02) Comparison

| Photo | Eye ms P1→P2 | Engine ms P1→P2 | Critic ms P1→P2 | auto CLI ms P1→P2 (peak MB P2) | Tokens P1(char4)→P2(real) | Skin% P1→P2 | body% P1→P2 | sky% P1→P2 |
|---|---|---|---|---|---|---|---|---|
| 20261209_102427.jpg | 434.5→8176.9 | 8173.0→6031.1 | 3109.7→2357.1 | 18088.2→1811.2 (936.7MB) | 1001→639 | 0.008→0.0 | 45.4→12.4 | 8.7→27.2 |
| IMG_20261120_103628794.jpg | — (new in P2) | 6412.9 | 2724.4 | 1948.2 (959.5MB) | →641 | →0.136 | →4.5 | →0.0 |
| IMG_20261202_182148434_HDR.jpg | 389.4→1781.4 | 8249.3→6418.3 | 3164.8→2320.8 | 20003.5→1963.5 (993.9MB) | 999→635 | 2.172→0.0 | 45.5→0.7 | 24.4→62.3 |
| IMG_20261202_182206525_HDR.jpg | 636.3→1847.3 | 10914.6→6213.1 | 3369.5→2488.4 | 24350.6→1943.9 (959.5MB) | 1000→636 | 2.109→0.0 | 45.8→0.1 | 14.2→66.7 |
| IMG_20261209_120359121_HDR_PORTRAIT.jpg | 453.8→1690.4 | 8109.6→6162.0 | 3098.6→2431.1 | 19136.9→2351.1 (962.5MB) | 1001→642 | 2.124→1.592 | 45.5→16.9 | 44.2→50.7 |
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
  "IMG_20261120_103628794.jpg": {
    "returncode": 0,
    "xmp_bytes": 2055,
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
