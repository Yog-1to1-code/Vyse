#!/usr/bin/env python3
"""training/fit_fivek_v2.py  --  FiveK (input, expert) pairs -> Vyse Schema v2 labels.

  python fit_fivek_v2.py --selftest                      # recovery test on synthetic pairs (do this first)
  python fit_fivek_v2.py --probe                         # inspect the HF dataset: columns, modes, ICC, sizes
  python fit_fivek_v2.py --out /content/drive/MyDrive/vyse/fivek_v2 --limit 500 --in_col <c> --tgt_col <c>

Pipeline: stream pair -> decode to linear sRGB -> QC (orientation/alignment) -> squash to a fixed bucket ->
batched staged fit (B images in parallel on GPU) -> prune -> polish -> quantize -> JSON ops
-> deterministic <vision>/<critique>. One JSONL shard per batch (atomic write) => safe to resume.

!! `render()` is a MIRROR of Vyse-Engine v2.0. Param semantics here are my assumptions (see MIRROR notes).
!! Before the full run, run parity: fitted JSON -> real NumPy engine vs. this mirror must agree (<0.3 dE).
"""
from __future__ import annotations
import argparse, glob, io, json, math, os, re, time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np
try:
    import torch
    import torch.nn.functional as F
    _HAVE_TORCH = True
except Exception:  # lean/offline Mac: module stays importable for schema/shard logic
    _HAVE_TORCH = False
    F = None

    class _NoGrad:
        def __call__(self, fn=None):
            return (lambda f: f) if fn is None else fn
        def __enter__(self):
            return None
        def __exit__(self, *a):
            return False

    class _TorchShim:
        no_grad = _NoGrad()
    torch = _TorchShim()

DEV = "cuda" if (_HAVE_TORCH and torch.cuda.is_available()) else "cpu"
SCHEMA = "2.0"


def _require_torch():
    if not _HAVE_TORCH:
        raise SystemExit("torch is required for fitting/parity (install training extras on Colab)")


# ----------------------------------------------------------------------------- colour
if _HAVE_TORCH:
    _M1 = torch.tensor([[0.4122214708, 0.5363325363, 0.0514459929],
                        [0.2119034982, 0.6806995451, 0.1073969566],
                        [0.0883024619, 0.2817188376, 0.6299787005]], dtype=torch.float64)
    _M2 = torch.tensor([[0.2104542553, 0.7936177850, -0.0040720468],
                        [1.9779984951, -2.4285922050, 0.4505937099],
                        [0.0259040371, 0.7827717662, -0.8086757660]], dtype=torch.float64)
    M1, M2 = _M1.float().to(DEV), _M2.float().to(DEV)
    M1I, M2I = torch.linalg.inv(_M1).float().to(DEV), torch.linalg.inv(_M2).float().to(DEV)
    YW = torch.tensor([0.2126, 0.7152, 0.0722], device=DEV)
else:
    _M1 = _M2 = M1 = M2 = M1I = M2I = YW = None


def s2l(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x.clamp_min(0) + 0.055) / 1.055) ** 2.4)


def l2s(x):
    x = x.clamp(0, 1)
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp_min(1e-8) ** (1 / 2.4) - 0.055)


def lin2ok(c):
    lms = torch.einsum("...c,dc->...d", c, M1).clamp_min(1e-6).pow(1 / 3)
    return torch.einsum("...c,dc->...d", lms, M2)


def ok2lin(lab):
    lms = torch.einsum("...c,dc->...d", lab, M2I) ** 3
    return torch.einsum("...c,dc->...d", lms, M1I)


def lum(lin):
    w = YW if YW.device == lin.device else YW.to(lin.device)
    return (lin * w).sum(-1)


# Fallback-path utilities (MIT TIFF = 16-bit ProPhoto/ROMM, gamma 1.8; DNG via libraw) -----------------
if _HAVE_TORCH:
    _PP2XYZ = torch.tensor([[0.7977604897, 0.1351858372, 0.0313493496],
                            [0.2880711282, 0.7118432178, 0.0000856540],
                            [0.0, 0.0, 0.8251046025]])
    _XYZ2SRGB_D50 = torch.tensor([[3.1338561, -1.6168667, -0.4906146],
                                  [-0.9787684, 1.9161415, 0.0334540],
                                  [0.0719453, -0.2289914, 1.4052427]])
else:
    _PP2XYZ = _XYZ2SRGB_D50 = None


def prophoto16_to_lin_srgb(arr16: np.ndarray) -> torch.Tensor:
    """uint16 ProPhoto-encoded HxWx3 -> linear sRGB float (NOT clipped: keep out-of-gamut negatives)."""
    x = torch.from_numpy(arr16.astype(np.float32) / 65535.0)
    lin = torch.where(x < 16 / 512, x / 16, x.clamp_min(1e-8) ** 1.8)        # ROMM decode
    return torch.einsum("...c,dc->...d", lin, _XYZ2SRGB_D50 @ _PP2XYZ)       # D50 white -> (1,1,1)


def render_dng(path):                                      # libraw baseline; see "bias audit" in the notes
    import rawpy
    with rawpy.imread(path) as r:
        rgb = r.postprocess(use_camera_wb=True, no_auto_bright=True, output_bps=16, gamma=(1, 1),
                            output_color=rawpy.ColorSpace.sRGB, half_size=True,
                            highlight_mode=rawpy.HighlightMode.Clip)
    return torch.from_numpy(rgb.astype(np.float32) / 65535.0)


# ----------------------------------------------------------------------------- engine MIRROR
def ss(e0, e1, x):
    t = ((x - e0) / (e1 - e0)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def soft_clip(x, k=0.85):
    return torch.where(x < k, x, k + (1 - k) * torch.tanh((x - k) / (1 - k)))


CENTERS = ((torch.arange(8, dtype=torch.float32) * 45 + 30).to(DEV)
           if _HAVE_TORCH else None)          # MIRROR: 8 hsl bands, Oklab hue deg
BAND_NAMES = ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "magenta"]


def hat(hue_deg):
    d = (hue_deg[..., None] - CENTERS + 180) % 360 - 180
    return (1 - d.abs() / 45).clamp_min(0)                                    # partition of unity


def vig_profile(H, W):
    y, x = torch.meshgrid(torch.linspace(-1, 1, H, device=DEV), torch.linspace(-1, 1, W, device=DEV), indexing="ij")
    r = torch.sqrt(x * x + y * y) / math.sqrt(2)
    return ss(0.4, 1.0, r)[None, ..., None]                                   # MIRROR: fixed midpoint 0.4


def V(t, i):
    return t[:, i].view(-1, 1, 1)


def render(lin, ph, vig_r):
    """lin [B,H,W,3] linear sRGB, ph = physical params dict -> linear sRGB after soft clip.
    Order: exposure -> oklab_wb -> tone_curve(+matte) -> hsl_shift -> grade -> vignette -> soft clip."""
    x = lin * torch.exp2(ph["ev"]).view(-1, 1, 1, 1)
    lab = lin2ok(x)
    L, a, b = lab[..., 0], lab[..., 1] + V(ph["wb"], 0), lab[..., 2] + V(ph["wb"], 1)
    c, s, h, m = (V(ph["tone"], i) for i in range(4))
    y = torch.sigmoid(torch.exp(c) * torch.logit(L.clamp(1e-4, 1 - 1e-4)))     # contrast: f(0.5)=0.5, f(0)=0, f(1)=1
    y = y * torch.exp(s * (1 - ss(0., .5, y)) + h * ss(.5, .8, y) * (1 - ss(.8, 1., y)))  # shadows / highlights
    y = m + (1 - m) * y                                                        # matte (black lift)
    C = torch.sqrt(a * a + b * b + 1e-10)                                      # hsl_shift (+ global sat)
    with torch.no_grad():
        w = hat(torch.rad2deg(torch.atan2(b, a)) % 360) * (C / (C + 0.03))[..., None]
    bd = ph["bands"].view(-1, 8, 3)[:, None, None]
    dh, ds, dl = ((w * bd[..., k]).sum(-1) for k in range(3))
    sc, th = torch.exp(V(ph["sat"], 0) + ds), torch.deg2rad(dh)
    a2, b2 = (a * torch.cos(th) - b * torch.sin(th)) * sc, (a * torch.sin(th) + b * torch.cos(th)) * sc
    y = y + dl
    g = ph["grade"]                                                            # [sh_a, sh_b, hi_a, hi_b] (+ optional mid/bal)
    bal = ph.get("bal", torch.zeros_like(V(ph["sat"], 0))[:, 0])
    pv = (0.5 + 0.2 * bal).view(-1, 1, 1)  # (B,1,1): broadcasts against y (B,H,W)
    wsh, whi = 1 - ss(pv - .3, pv, y), ss(pv, pv + .3, y)
    wmid = 1 - wsh - whi
    a2 = a2 + wsh * V(g, 0) + whi * V(g, 2)
    b2 = b2 + wsh * V(g, 1) + whi * V(g, 3)
    gm = ph.get("grade_mid")
    if gm is not None:
        a2 = a2 + wmid * V(gm, 0); b2 = b2 + wmid * V(gm, 1)
    # NOTE: no clamp_min(0) — NumPy engine keeps negative linear excursions
    # mid-chain (parity); gamut handled by final soft_clip + export clip.
    out = ok2lin(torch.stack([y, a2, b2], -1))
    out = out * torch.exp2(V(ph["vig"], 0)[..., None] * vig_r)                # vignette (EV at corners)
    return soft_clip(out)


# ----------------------------------------------------------------------------- parametrisation
DIMS = dict(ev=1, wb=2, tone=4, sat=1, bands=24, grade=4, vig=1)
if _HAVE_TORCH:
    _T = lambda v: torch.tensor(v, dtype=torch.float32, device=DEV)[None]
    SC = dict(ev=_T([1.]), wb=_T([.01] * 2), tone=_T([.3, .2, .2, .02]), sat=_T([.3]),
              bands=_T([10., .2, .03] * 8), grade=_T([.01] * 4), vig=_T([.5]))       # phys = SC * raw
    LOB = dict(ev=-3, wb=-6, tone=_T([-2, -1.5, -1.5, 0]), sat=-2, bands=-3, grade=-4, vig=-3)
    HIB = dict(ev=3, wb=6, tone=_T([2, 1.5, 1.5, 4]), sat=2, bands=3, grade=4, vig=1)
    QT = dict(ev=_T([.1]), wb=_T([.002] * 2), tone=_T([.05, .05, .05, .01]), sat=_T([.05]),
              bands=_T([5., .05, .01] * 8), grade=_T([.005] * 4), vig=_T([.1]))
else:
    SC = LOB = HIB = QT = {k: None for k in DIMS}
W2 = dict(ev=.01, wb=.1, tone=.1, sat=.1, bands=.3, grade=.3, vig=.3)           # L2 prior (raw units)
W1 = dict(ev=0., wb=0., tone=.05, sat=.03, bands=.3, grade=.3, vig=.2)          # sparsity
# (name, group, idx, min mean-dE cost to keep)
PRUNE = [("vig", "vig", [0], .30), ("grade_hi", "grade", [2, 3], .25), ("grade_sh", "grade", [0, 1], .25),
         ("bands", "bands", list(range(24)), .30), ("matte", "tone", [3], .15), ("shadows", "tone", [1], .20),
         ("highlights", "tone", [2], .20), ("contrast", "tone", [0], .20), ("sat", "sat", [0], .20),
         ("wb", "wb", [0, 1], .15), ("ev", "ev", [0], .10)]
STAGES = [(["ev"], 40), (["ev", "wb"], 40), (["ev", "wb", "tone"], 60), (["ev", "wb", "tone", "sat", "bands"], 70),
          (["ev", "wb", "tone", "sat", "bands", "grade"], 70), (list(DIMS), 60)]


def phys(raw, alive):
    return {k: raw[k] * SC[k] * alive[k] for k in raw}


def de(pred_lin, tgt_ok):                       # Oklab dE x100, per pixel
    d = lin2ok(pred_lin) - tgt_ok
    return 100 * torch.sqrt((d * d).sum(-1) + 1e-8)


def robust(e, tau=3.0):
    return tau * tau * (torch.sqrt(1 + (e / tau) ** 2) - 1)


def reg(raw):
    return sum(W2[k] * (raw[k] ** 2).sum(1) + W1[k] * torch.sqrt(raw[k] ** 2 + 1e-3).sum(1) for k in raw)


@torch.no_grad()
def mean_de(inp, tgt_ok, ph, vig_r):
    return de(render(inp, ph, vig_r), tgt_ok).mean((1, 2))


def run_stage(inp, tgt_ok, vig_r, raw, alive, active, steps, lr):
    ps = [raw[k].requires_grad_(True) for k in active]
    opt = torch.optim.Adam(ps, lr=lr)
    for t in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * (0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * t / steps)))
        e = de(render(inp, phys(raw, alive), vig_r), tgt_ok)
        loss = (robust(e).mean((1, 2)) + reg(raw)).sum()      # sum over images => independent per-image fits
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for k in active:
                raw[k].copy_(torch.max(torch.min(raw[k], torch.as_tensor(HIB[k], device=DEV)), torch.as_tensor(LOB[k], device=DEV)))
    for p in ps:
        p.requires_grad_(False)


def init_closed_form(inp, tgt, tgt_ok, raw):
    Yi, Yt, oi = lum(inp), lum(tgt), lin2ok(inp)
    Ci = torch.sqrt(oi[..., 1] ** 2 + oi[..., 2] ** 2)
    for i in range(inp.shape[0]):
        m = (Yi[i] > 0.02) & (Yi[i] < 0.6)
        if m.sum() > 200:
            raw["ev"][i, 0] = torch.log2((Yt[i][m] + 1e-4) / (Yi[i][m] + 1e-4)).median().clamp(-3, 3)
        m2 = Ci[i] < 0.05
        if m2.sum() > 200:
            d = (tgt_ok[i][..., 1:][m2] - oi[i][..., 1:][m2]).median(0).values
            raw["wb"][i] = (d / 0.01).clamp(-6, 6)


def quantize(ph):
    q = {k: torch.round(v / QT[k]) * QT[k] for k, v in ph.items()}
    g, out = ph["grade"], []
    for i in (0, 2):                                           # polar quantisation: hue 5 deg, chroma 0.005
        c = torch.round(torch.sqrt(g[:, i] ** 2 + g[:, i + 1] ** 2) / .005) * .005
        h = torch.round((torch.rad2deg(torch.atan2(g[:, i + 1], g[:, i])) % 360) / 5) * 5
        out += [c * torch.cos(torch.deg2rad(h)), c * torch.sin(torch.deg2rad(h))]
    q["grade"] = torch.stack(out, 1)
    return q


def fit_batch(inp, tgt):
    """inp/tgt [B,H,W,3] linear sRGB on DEV. Returns (quantised physical params, stats, alive)."""
    B, H, W, _ = inp.shape
    tgt_ok, vig_r = lin2ok(tgt), vig_profile(H, W)
    raw = {k: torch.zeros(B, d, device=DEV) for k, d in DIMS.items()}
    alive = {k: torch.ones(B, d, device=DEV) for k, d in DIMS.items()}
    init_closed_form(inp, tgt, tgt_ok, raw)
    for active, steps in STAGES:                                # staged: global -> tone -> colour -> grade -> vignette
        run_stage(inp, tgt_ok, vig_r, raw, alive, active, steps, lr=0.06)
    cur = mean_de(inp, tgt_ok, phys(raw, alive), vig_r)
    for name, key, idx, thr in PRUNE:                           # backward elimination: an op must earn its place
        a2 = {k: v.clone() for k, v in alive.items()}
        a2[key][:, idx] = 0
        drop = (mean_de(inp, tgt_ok, phys(raw, a2), vig_r) - cur) < thr
        alive[key][:, idx] *= (~drop).float()[:, None]
        cur = mean_de(inp, tgt_ok, phys(raw, alive), vig_r)
    run_stage(inp, tgt_ok, vig_r, raw, alive, list(DIMS), 50, lr=0.02)       # polish survivors
    ph = phys(raw, alive)
    pre, q = mean_de(inp, tgt_ok, ph, vig_r), quantize(ph)
    post = mean_de(inp, tgt_ok, q, vig_r)
    ident = mean_de(inp, tgt_ok, {k: torch.zeros_like(v) for k, v in ph.items()}, vig_r)
    return q, dict(de_id=ident, de_pre=pre, de_q=post, explained=1 - post / ident.clamp_min(1e-3))


# ----------------------------------------------------------------------------- ops -> JSON (adapt keys to Schema v2.0)
def _hn(h):
    for hi, n in ((15, "red"), (45, "red-orange"), (90, "orange"), (125, "yellow"), (170, "green"), (215, "teal"),
                  (285, "blue"), (325, "purple"), (350, "magenta"), (361, "red")):
        if h < hi:
            return n
    return "red"


def ops_json(q, i):
    r = lambda x, n=3: round(float(x), n)
    ops, t = [], q["tone"][i]
    if q["ev"][i, 0] != 0: ops.append({"op": "exposure", "ev": r(q["ev"][i, 0], 2)})
    if q["wb"][i].abs().sum() > 0: ops.append({"op": "oklab_wb", "delta_a": r(q["wb"][i, 0]), "delta_b": r(q["wb"][i, 1])})
    if t.abs().sum() > 0:
        ops.append({"op": "tone_curve", "contrast": r(t[0], 2), "shadows": r(t[1], 2), "highlights": r(t[2], 2), "matte": r(t[3], 2)})
    bd, bands = q["bands"][i].view(8, 3), []
    if q["sat"][i, 0] != 0: bands.append({"band": "all", "s": r(q["sat"][i, 0], 2)})
    for k in range(8):
        if bd[k].abs().sum() > 0:
            bands.append({"band": BAND_NAMES[k], "h": r(bd[k, 0], 1), "s": r(bd[k, 1], 2), "l": r(bd[k, 2], 2)})
    if bands: ops.append({"op": "hsl_shift", "bands": bands})
    g = q["grade"][i]
    if g.abs().sum() > 0:
        wheel = lambda a, b: {"h": int(round(math.degrees(math.atan2(float(b), float(a))) % 360)) % 360,
                              "c": r(math.hypot(float(a), float(b)), 3)}
        ops.append({"op": "grade", "sh": wheel(g[0], g[1]), "mid": {"h": 0, "c": 0.0}, "hi": wheel(g[2], g[3]), "bal": 0.0})
    if q["vig"][i, 0] != 0: ops.append({"op": "vignette", "ev": r(q["vig"][i, 0], 1)})
    return ops


# ----------------------------------------------------------------------------- facts + deterministic text
ZONE_NAMES = ["0", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]


def telemetry_dict(lin_np: np.ndarray) -> dict:
    """Photo-IR telemetry (vyse_eye.telemetry.compute_telemetry) as plain
    floats — the exact quantities Photo-IR v2 prints, so <critique> numbers
    always match the prompt the model sees."""
    from vyse_eye.oklab import linear_srgb_to_oklab
    from vyse_eye.telemetry import compute_telemetry
    t = compute_telemetry(linear_srgb_to_oklab(np.asarray(lin_np, np.float32)))
    return dict(zone_pct=[round(float(z), 3) for z in t.zone_pct],
                shadow_clip_pct=round(float(t.shadow_clip_pct), 3),
                highlight_clip_pct=round(float(t.highlight_clip_pct), 3),
                mean_lab=[round(float(v), 4) for v in t.mean_lab],
                est_kelvin=round(float(t.est_kelvin), 1))


def _gamma_np(lin_t) -> np.ndarray:
    """torch linear [H,W,3] (any device) -> gamma sRGB float32 numpy [0,1] (soft shoulder not applied; Eye input)."""
    from vyse_eye.oklab import linear_to_srgb
    return linear_to_srgb(np.clip(lin_t.detach().cpu().numpy().astype(np.float32), 0.0, None))


def photo_ir_and_telemetry(lin_t):
    """Compile Photo-IR v2 on the decoded input bucket + telemetry dict."""
    from vyse_eye.compiler import compile_photo_ir
    gamma = _gamma_np(lin_t)
    ir = compile_photo_ir(gamma)
    return ir.text, telemetry_dict(lin_t.detach().cpu().numpy().astype(np.float32))


def critique_text(f, q, i):
    """Grounded in Photo-IR telemetry f: cites the same zone/clip/Oklab
    numbers (same rounding) that the Photo-IR header prints."""
    s = []
    zones = f["zone_pct"]
    dom = sorted(range(11), key=lambda k: -zones[k])[:3]
    s.append("Zones %: " + " ".join(f"{ZONE_NAMES[k]}:{round(float(zones[k]))}" for k in range(11)) + ".")
    s.append(f"Dominant zones: {', '.join(ZONE_NAMES[k] for k in dom)}.")
    s.append(f"Clipping: shadow {f['shadow_clip_pct']:.1f}%, highlight {f['highlight_clip_pct']:.1f}%.")
    L, a, b = f["mean_lab"]
    s.append(f"Oklab mean L{L:.3f} a{a:+.3f} b{b:+.3f} (~{f['est_kelvin']:.0f}K).")
    if f["shadow_clip_pct"] >= 0.5:
        s.append("Shadow clipping is destroying detail.")
    if f["highlight_clip_pct"] >= 0.5:
        s.append("Highlight clipping is destroying detail.")
    deep = zones[0] + zones[1] + zones[2]
    if deep >= 20:
        s.append(f"Shadows are heavy ({deep:.0f}% in Zones 0-II).")
    hi = zones[8] + zones[9] + zones[10]
    if hi >= 20:
        s.append(f"Highlights are crowded ({hi:.0f}% in Zones VIII-X).")
    keep = [n for n, ok in (("exposure", abs(float(q['ev'][i, 0])) < .2), ("tone", float(q['tone'][i].abs().sum()) == 0),
                            ("colour grade", float(q['grade'][i].abs().sum()) == 0)) if ok]
    if keep: s.append("No change needed to: " + ", ".join(keep) + ".")
    return " ".join(s)


def vision_text(q, i, g):
    P = lambda k, j: float(q[k][i, j])
    ev, c, sh, hl, m, da, db, sat = P("ev", 0), P("tone", 0), P("tone", 1), P("tone", 2), P("tone", 3), P("wb", 0), P("wb", 1), P("sat", 0)
    o = []
    if abs(ev) >= .2: o.append(f"{'Brighten' if ev > 0 else 'Darken'} overall by about {abs(ev):.1f} EV.")
    if c >= .1: o.append("Add midtone contrast for punch.")
    elif c <= -.1: o.append("Soften contrast.")
    if sh >= .1: o.append("Open the shadows.")
    elif sh <= -.1: o.append("Deepen the shadows.")
    if hl <= -.1: o.append("Pull highlights down to protect detail.")
    elif hl >= .1: o.append("Lift the highlights.")
    if m >= .01: o.append("Lift the blacks slightly for a soft matte finish.")
    if abs(db) >= .004: o.append(f"Shift white balance {'warmer' if db > 0 else 'cooler'}.")
    if abs(da) >= .004: o.append(f"Nudge tint toward {'magenta' if da > 0 else 'green'}.")
    if sat >= .1: o.append("Enrich colour saturation.")
    elif sat <= -.1: o.append("Mute the colour.")
    bd = q["bands"][i].view(8, 3)
    for k in range(8):
        if abs(float(bd[k, 1])) >= .1: o.append(f"{'Boost' if bd[k, 1] > 0 else 'Reduce'} {BAND_NAMES[k]} saturation.")
    gr = q["grade"][i]
    for nm, j in (("shadows", 0), ("highlights", 2)):
        if math.hypot(float(gr[j]), float(gr[j + 1])) >= .01:
            o.append(f"Tint the {nm} toward {_hn(math.degrees(math.atan2(float(gr[j + 1]), float(gr[j]))) % 360)}.")
    if P("vig", 0) <= -.2: o.append("Add a gentle vignette.")
    elif P("vig", 0) >= .2: o.append("Lighten the frame edges.")
    if not o: o = ["Leave tone and colour essentially as shot."]
    return (" ".join(o) + f" Target: Oklab mean L{g['mean_lab'][0]:.3f} a{g['mean_lab'][1]:+.3f} "
            f"b{g['mean_lab'][2]:+.3f}, highlight clip {g['highlight_clip_pct']:.1f}%.")


# ----------------------------------------------------------------------------- data in
def to_bucket(lin):                              # [H,W,3] -> fixed bucket by orientation (area resample in linear light)
    H, W = lin.shape[:2]
    size = (288, 192) if H > W else (192, 288)      # (H, W): portrait / landscape
    return F.interpolate(lin.permute(2, 0, 1)[None], size=size, mode="area")[0].permute(1, 2, 0)


def edge_corr(a, b, n=96):
    def g(x):
        # downscale BEFORE lum (linear ops commute) — full-res lum x8 rotations dominated prep time
        y = F.interpolate(x.permute(2, 0, 1)[None], size=(n, n), mode="area")[0].permute(1, 2, 0)
        y = lum(y).clamp_min(1e-3).log()
        return torch.cat([(y[:, 1:] - y[:, :-1]).flatten(), (y[1:] - y[:-1]).flatten()])
    ga, gb = g(a), g(b)
    ga, gb = ga - ga.mean(), gb - gb.mean()
    return float((ga * gb).sum() / (ga.norm() * gb.norm() + 1e-8))


def align_pair(inp, tgt):                        # trap: orientation/EXIF mismatch between the two renders
    same = (inp.shape[0] > inp.shape[1]) == (tgt.shape[0] > tgt.shape[1])
    best = max(((edge_corr(inp, torch.rot90(tgt, k, (0, 1))), k) for k in ((0, 2) if same else (1, 3))))
    return torch.rot90(tgt, best[1], (0, 1)), best[0]


def decode_srgb(b):
    """Decode to linear sRGB, downscaled to <=640px long edge BEFORE float
    conversion (Colab OOM fix, run_05): full-res float32 copies x4 decode
    workers spiked worker RSS to 9-11GB and Colab's oom_monitor SIGKILLed
    the process. Area resize (per-pixel ops commute: ICC matrix, gamma)
    keeps bucket quality; align/fit inputs are <=640px by design anyway."""
    from PIL import Image, ImageOps, ImageCms
    im = Image.open(io.BytesIO(b))
    icc = im.info.get("icc_profile")
    im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    scale = 640.0 / max(w, h)
    if scale < 1.0:
        im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BOX)
    if icc:                                       # trap: non-sRGB embedded profile (AdobeRGB/ProPhoto) mis-read as sRGB
        try:
            src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
            if "sRGB" not in ImageCms.getProfileDescription(src):
                im = ImageCms.profileToProfile(im, src, ImageCms.createProfile("sRGB"), renderingIntent=1, outputMode="RGB")
        except Exception:
            pass
    return s2l(torch.from_numpy(np.asarray(im).astype(np.float32) / 255.0))


def hf_parquet_stream(a, start_idx=0):
    """Local parquet fallback (Colab 2026-12-17): datasets streaming hung at
    first-row fetch even authenticated; direct shard download + pyarrow
    iteration is resumable and progress-visible. Yields same tuples as
    hf_stream; idx = row enumeration (matches done_ids resume semantics).
    start_idx fast-forwards whole files (resume rescans are O(remaining),
    not O(done) — critical with ~35MB rows)."""
    import glob as _glob
    import pyarrow.parquet as pq
    paths = sorted(_glob.glob(a.parquet_path)) or [a.parquet_path]
    idx = 0
    for p in paths:
        pf = pq.ParquetFile(p)
        n_rows = pf.metadata.num_rows
        if idx + n_rows <= start_idx:  # whole file already processed
            idx += n_rows
            continue
        for batch in pf.iter_batches(batch_size=4):  # small: rows carry ~35MB of image bytes each
            for ex in batch.to_pylist():
                if idx >= start_idx:
                    yield idx, str(ex.get("id", ex.get("filename", idx))), ex[a.in_col]["bytes"], ex[a.tgt_col]["bytes"]
                idx += 1


def hf_stream(a):
    from datasets import load_dataset, Image as HFImage
    ds = load_dataset(a.hf_repo, a.hf_config, split=a.split_name, streaming=True)
    cols = list(ds.features) if ds.features else []
    for c in (a.in_col, a.tgt_col):
        if cols and c not in cols: raise SystemExit(f"column {c!r} not in {cols}; run --probe")
    ds = ds.cast_column(a.in_col, HFImage(decode=False)).cast_column(a.tgt_col, HFImage(decode=False))
    for i, ex in enumerate(ds):
        yield i, str(ex.get("id", ex.get("filename", i))), ex[a.in_col]["bytes"], ex[a.tgt_col]["bytes"]


def probe(a):
    from datasets import load_dataset
    from PIL import Image
    ds = load_dataset(a.hf_repo, a.hf_config, split=a.split_name, streaming=True)
    print("features:", ds.features)
    ex = next(iter(ds))
    for k, v in ex.items():
        if hasattr(v, "size"):
            print(f"{k}: mode={v.mode} size={v.size} icc={'icc_profile' in v.info} exif_orient={v.getexif().get(274)}")
        else:
            print(k, "=", str(v)[:80])


def prefetch(it, fn, n=6):                       # bounded decode-ahead; 2 workers = VM vCPU count (4 only contend + multiply transient RSS)
    ex, q = ThreadPoolExecutor(2), deque()
    for item in it:
        q.append((item, ex.submit(fn, item)))
        if len(q) >= n:
            yield q.popleft()[1].result()
    while q:
        yield q.popleft()[1].result()


def fake_stream(n):                              # pipeline smoke test without network
    g = torch.Generator().manual_seed(1)
    for i in range(n):
        base = F.interpolate(torch.rand(1, 3, 4, 6, generator=g) * .9 + .05, size=(240, 360), mode="bilinear")[0].permute(1, 2, 0)
        tgt = (base * 1.3 + .02).clamp(0, 1)
        yield i, f"fake{i}", base, tgt


# ----------------------------------------------------------------------------- driver
def done_ids(out):
    d = set()
    for p in glob.glob(os.path.join(out, "shard_*.jsonl")):
        for line in open(p):
            d.add(json.loads(line)["idx"])
    return d


def _save_preview(lin_t, path):
    """512px long-edge JPEG q92 4:4:4 preview (GRPO cache) via the shared saver."""
    from vyse_eye.image_io import save_srgb_float32
    gamma = np.clip(_gamma_np(lin_t), 0.0, 1.0)
    h, w = gamma.shape[:2]
    scale = 512.0 / max(h, w)
    if scale != 1.0:
        from PIL import Image
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        gamma = (np.asarray(Image.fromarray((gamma * 255 + 0.5).astype(np.uint8))
                            .resize((nw, nh), Image.BILINEAR)).astype(np.float32) / 255.0)
    save_srgb_float32(gamma, path)


def _safe_id(key) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(key))[:80]


def flush(items, a, shard_no):
    _require_torch()
    inp = torch.stack([it[2] for it in items]).to(DEV)
    tgt = torch.stack([it[3] for it in items]).to(DEV)
    q, st = fit_batch(inp, tgt)
    recs = []
    for i, (idx, key, _, _, corr) in enumerate(items):
        # Photo-IR on the decoded input bucket (already in memory this pass)
        photo_ir, tel_in = photo_ir_and_telemetry(inp[i])
        tel_tgt = telemetry_dict(tgt[i].detach().cpu().numpy().astype(np.float32))
        if getattr(a, "save_grpo_previews", True):
            pv_dir = os.path.join(a.out, "previews"); os.makedirs(pv_dir, exist_ok=True)
            sid = _safe_id(key)
            _save_preview(inp[i], os.path.join(pv_dir, f"{sid}_in.jpg"))
            _save_preview(tgt[i], os.path.join(pv_dir, f"{sid}_tgt.jpg"))
        rec = dict(idx=idx, id=key, split="test" if idx >= a.test_from else "train", schema=SCHEMA,
                   ops=ops_json(q, i), photo_ir=photo_ir, telemetry_in=tel_in, telemetry_tgt=tel_tgt,
                   align_corr=round(corr, 3),
                   fit={k: round(float(v[i]), 3) for k, v in st.items()})
        rec["keep"] = rec["fit"]["explained"] >= a.min_explained
        rec["critique"] = critique_text(tel_in, q, i)
        rec["vision"] = vision_text(q, i, tel_tgt)
        recs.append(rec)
    return recs


def _load_shards(out):
    recs = []
    for p in sorted(glob.glob(os.path.join(out, "shard_*.jsonl"))):
        for line in open(p):
            if line.strip():
                recs.append(json.loads(line))
    return recs


def export_sft(out) -> dict:
    """Post-pass: kept shard records -> dataset_train.jsonl / dataset_val.jsonl
    in SFT chat format (build_dataset.to_chat_record; every plan validated
    against vyse_mind/schema.py — invalid records are skipped and counted)."""
    from training.build_dataset import READ_GUIDE, to_chat_record
    guide = READ_GUIDE.read_text()
    counts = {"train": 0, "val": 0, "skipped_invalid": 0}
    writers = {s: open(os.path.join(out, f"dataset_{s}.jsonl"), "w") for s in ("train", "val")}
    try:
        for rec in _load_shards(out):
            if not rec.get("keep") or "ops" not in rec:
                continue
            split = "val" if rec.get("split") == "test" else "train"
            chat_rec = {"image": str(rec.get("id")), "intent": "[AUTO]",
                        "edit_ops": rec["ops"], "photo_ir": rec.get("photo_ir", "")}
            try:
                chat = to_chat_record(chat_rec, {}, guide)
            except Exception:
                counts["skipped_invalid"] += 1
                continue
            writers[split].write(json.dumps(chat) + "\n"); counts[split] += 1
    finally:
        for fh in writers.values():
            fh.close()
    return counts


def print_summary(out):
    recs = [r for r in _load_shards(out) if "fit" in r]
    if not recs:
        print("summary: no fitted records"); return
    expl = np.array([r["fit"]["explained"] for r in recs], dtype=np.float64)
    keep = np.array([bool(r.get("keep")) for r in recs])
    from collections import Counter
    firing = Counter()
    evs = []
    for r in recs:
        seen = set()
        for o in r.get("ops", []):
            firing[o["op"]] += 1; seen.add(o["op"])
            if o["op"] == "exposure":
                evs.append(float(o.get("ev", 0.0)))
    print(f"summary: n={len(recs)} keep={keep.mean():.1%} "
          f"explained p10/p50/p90 = {np.percentile(expl, 10):.3f}/{np.percentile(expl, 50):.3f}/{np.percentile(expl, 90):.3f}")
    print("  op firing %: " + ", ".join(f"{k}={100*v/len(recs):.1f}%" for k, v in sorted(firing.items())))
    print(f"  mean fitted ev (records with exposure op, n={len(evs)}): "
          f"{(sum(evs)/len(evs) if evs else 0.0):+.3f}  (bias audit: systematic offset shows here)")


def write_shard(out, n, recs):
    p = os.path.join(out, f"shard_{n:06d}.jsonl")
    with open(p + ".tmp", "w") as f:
        f.write("\n".join(json.dumps(r) for r in recs) + "\n")
    os.replace(p + ".tmp", p)                    # atomic: a killed Colab never leaves a half shard


def _malloc_trim():
    """Return freed heap arenas to the OS (glibc retains them per-thread;
    with decode workers this inflated RSS for hours until OOM-killed)."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def run(a):
    os.makedirs(a.out, exist_ok=True)
    done, n_shard, buckets, dropped = done_ids(a.out), len(glob.glob(os.path.join(a.out, "shard_*.jsonl"))), {0: [], 1: []}, []
    _start = 0
    while _start in done:
        _start += 1
    src = fake_stream(a.fake) if a.fake else (
        hf_parquet_stream(a, start_idx=_start) if getattr(a, "parquet_path", None) else hf_stream(a))

    def prep(item):
        # Memory fix (Colab OOM, run_05): decode+align+bucket INSIDE the
        # prefetch worker so futures hold only tiny 288x192 buckets, not
        # full-res float32 pairs (~300MB each x queue depth OOM-killed us).
        idx, key, bi, bt = item
        if idx in done or (a.limit and idx >= a.limit): return idx, key, None, None, 0.0
        li, lt = (bi, bt) if a.fake else (decode_srgb(bi), decode_srgb(bt))
        lt, corr = align_pair(li, lt)
        if corr < a.min_corr:
            return idx, key, None, None, corr
        return idx, key, to_bucket(li), to_bucket(lt), corr
    t0, n = time.time(), 0
    for idx, key, bi_, bt_, corr in prefetch(src, prep):
        if a.limit and idx >= a.limit: break
        if bi_ is None:
            if corr < a.min_corr:
                dropped.append(dict(idx=idx, id=key, dropped="misaligned", align_corr=round(corr, 3)))
            continue
        b = buckets[int(bi_.shape[0] > bi_.shape[1])]
        b.append((idx, key, bi_, bt_, corr))
        if len(b) >= a.batch:
            write_shard(a.out, n_shard, flush(b, a, n_shard) + dropped); n_shard += 1; n += len(b); b.clear(); dropped = []
            _malloc_trim()
            print(f"{n} photos, {(time.time() - t0) / n:.2f}s/photo", flush=True)
    for b in buckets.values():
        if b: write_shard(a.out, n_shard, flush(b, a, n_shard) + dropped); n_shard += 1; dropped = []
    if dropped: write_shard(a.out, n_shard, dropped)
    print_summary(a.out)
    if getattr(a, "export_sft", True):
        counts = export_sft(a.out)
        print(f"SFT export: {counts} -> {a.out}/dataset_train.jsonl + dataset_val.jsonl")


# ----------------------------------------------------------------------------- parity (torch mirror vs NumPy engine)
def _json_to_ph(plans):
    """Schema-v2 JSON op lists -> physical param tensors for render()."""
    _require_torch()
    import random as _random  # noqa: F401  (kept local; plans built by caller)
    B = len(plans)
    z = lambda *s: torch.zeros((B,) + s, dtype=torch.float32, device=DEV)
    ph = dict(ev=z(1), wb=z(2), tone=z(4), sat=z(1), bands=z(24), grade=z(4), grade_mid=z(2), bal=z(1), vig=z(1))
    band_idx = {n: k for k, n in enumerate(BAND_NAMES)}
    for i, ops in enumerate(plans):
        for o in ops:
            k = o["op"]
            if k == "exposure": ph["ev"][i, 0] = float(o.get("ev", 0.0))
            elif k == "oklab_wb":
                ph["wb"][i, 0] = float(o.get("delta_a", 0.0)); ph["wb"][i, 1] = float(o.get("delta_b", 0.0))
            elif k == "tone_curve":
                ph["tone"][i] = torch.tensor([o.get("contrast", 0.0), o.get("shadows", 0.0),
                                              o.get("highlights", 0.0), o.get("matte", 0.0)], device=DEV)
            elif k == "hsl_shift":
                for bd in o.get("bands", []):
                    if bd["band"] == "all":
                        ph["sat"][i, 0] = float(bd.get("s", 0.0))
                    elif bd["band"] in band_idx:
                        j = band_idx[bd["band"]] * 3
                        ph["bands"][i, j:j + 3] = torch.tensor([bd.get("h", 0.0), bd.get("s", 0.0), bd.get("l", 0.0)], device=DEV)
            elif k == "grade":
                ph["bal"][i, 0] = float(o.get("bal", 0.0))
                for name, ai, bi in (("sh", 0, 1), ("hi", 2, 3)):
                    pt = o.get(name) or {}
                    c, h = float(pt.get("c", 0.0)), math.radians(float(pt.get("h", 0.0)))
                    ph["grade"][i, ai] = c * math.cos(h); ph["grade"][i, bi] = c * math.sin(h)
                pt = o.get("mid") or {}
                c, h = float(pt.get("c", 0.0)), math.radians(float(pt.get("h", 0.0)))
                ph["grade_mid"][i, 0] = c * math.cos(h); ph["grade_mid"][i, 1] = c * math.sin(h)
            elif k == "vignette":
                ph["vig"][i, 0] = float(o.get("ev", 0.0))
    return ph


def _synthetic_parity_plans(n=50, seed=1234):
    import random as _r
    from vyse_mind.schema import quantize_ops
    rng = _r.Random(seed)
    plans = []
    single = [
        [{"op": "exposure", "ev": 0.7}],
        [{"op": "oklab_wb", "delta_a": 0.02, "delta_b": -0.03}],
        [{"op": "tone_curve", "contrast": 0.4, "shadows": 0.2, "highlights": -0.15, "matte": 0.04}],
        [{"op": "hsl_shift", "bands": [{"band": "all", "s": 0.25}, {"band": "blue", "h": 10, "s": 0.2, "l": 0.03}]}],
        [{"op": "grade", "sh": {"h": 205, "c": 0.03}, "mid": {"h": 90, "c": 0.01}, "hi": {"h": 55, "c": 0.025}, "bal": 0.4}],
        [{"op": "vignette", "ev": -0.8}],
        [{"op": "exposure", "ev": -0.5}, {"op": "tone_curve", "contrast": -0.3, "matte": 0.06},
         {"op": "grade", "sh": {"h": 220, "c": 0.04}, "bal": -0.5}, {"op": "vignette", "ev": 0.3}],
        [{"op": "hsl_shift", "bands": [{"band": "red", "h": -15, "s": -0.2, "l": -0.04},
                                      {"band": "green", "h": 15, "s": 0.3, "l": 0.05},
                                      {"band": "magenta", "h": 20, "s": 0.15, "l": 0.02}]}],
    ]
    plans.extend(single)
    while len(plans) < n:
        ops = []
        if rng.random() < .7: ops.append({"op": "exposure", "ev": round(rng.uniform(-1, 1) * 10) / 10})
        if rng.random() < .5: ops.append({"op": "oklab_wb", "delta_a": round(rng.uniform(-.04, .04), 3),
                                          "delta_b": round(rng.uniform(-.05, .05), 3)})
        if rng.random() < .7: ops.append({"op": "tone_curve", "contrast": round(rng.uniform(-.5, .5) * 20) / 20,
                                          "shadows": round(rng.uniform(-.25, .25), 2),
                                          "highlights": round(rng.uniform(-.25, .25), 2),
                                          "matte": round(rng.uniform(0, .06), 2)})
        if rng.random() < .6:
            bands = []
            if rng.random() < .5: bands.append({"band": "all", "s": round(rng.uniform(-.3, .3), 2)})
            for name in rng.sample(BAND_NAMES, rng.randint(0, 3)):
                bands.append({"band": name, "h": round(rng.uniform(-20, 20) / 5) * 5,
                              "s": round(rng.uniform(-.3, .3), 2), "l": round(rng.uniform(-.06, .06), 2)})
            if bands: ops.append({"op": "hsl_shift", "bands": bands})
        if rng.random() < .5:
            ops.append({"op": "grade",
                        "sh": {"h": round(rng.uniform(0, 360) / 5) * 5 % 360, "c": round(rng.uniform(0, .05), 2)},
                        "mid": {"h": 0, "c": 0.0},
                        "hi": {"h": round(rng.uniform(0, 360) / 5) * 5 % 360, "c": round(rng.uniform(0, .05), 2)},
                        "bal": round(rng.uniform(-.6, .6), 2)})
        if rng.random() < .5: ops.append({"op": "vignette", "ev": round(rng.uniform(-1.2, .4) * 10) / 10})
        plans.append(ops or [{"op": "exposure", "ev": 0.2}])
    return [quantize_ops(plan) for plan in plans]


def parity_check(a, n_plans=50):
    """Render n synthetic Schema-v2 plans through the torch mirror AND the
    real NumPy engine (vyse_engine.renderer.render_plan + the shared
    soft_shoulder_high(0.15) export shoulder); assert mean Oklab
    dE x100 < 0.3. Fails loudly (SystemExit) otherwise."""
    _require_torch()
    from vyse_engine.renderer import render_plan
    from vyse_eye.oklab import linear_srgb_to_oklab, soft_shoulder_high, srgb_to_linear
    rng = np.random.default_rng(7)
    H = W = 96
    imgs = []
    for i in range(n_plans):
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        grad = np.stack([xx / W, yy / H, (xx + yy) / (H + W)], -1)
        patches = grad.copy()
        patches[10:40, 10:40] = [0.9, 0.1, 0.1]; patches[10:40, 55:85] = [0.1, 0.85, 0.2]
        patches[55:85, 10:40] = [0.15, 0.2, 0.95]; patches[55:85, 55:85] = [0.95, 0.9, 0.15]
        noise = rng.random((H, W, 1)).astype(np.float32) * 0.3
        gamma = np.clip(patches * (0.6 + 0.3 * noise) + rng.random((H, W, 3)).astype(np.float32) * 0.05, 0, 1)
        imgs.append(srgb_to_linear(gamma.astype(np.float32)))
    plans = _synthetic_parity_plans(n_plans)
    inp = torch.from_numpy(np.stack(imgs)).to(DEV)
    ph = _json_to_ph(plans)
    with torch.no_grad():
        mirror = render(inp, ph, vig_profile(H, W)).detach().cpu().numpy().astype(np.float32)
    des = []
    for i, ops in enumerate(plans):
        eng = soft_shoulder_high(render_plan(imgs[i], ops), knee=0.15)
        d = linear_srgb_to_oklab(mirror[i].astype(np.float32)) - linear_srgb_to_oklab(eng.astype(np.float32))
        des.append(float((100 * np.sqrt((d * d).sum(-1))).mean()))
    mean_de = float(np.mean(des))
    print(f"parity: {n_plans} plans, mean Oklab dE x100 = {mean_de:.4f} (max plan {max(des):.4f})")
    if mean_de >= 0.3:
        raise SystemExit(f"PARITY FAIL: mean dE x100 {mean_de:.4f} >= 0.3 — mirror/engine drift")
    print("parity: PASS (< 0.3)")


# ----------------------------------------------------------------------------- self-test
def selftest(a):
    _require_torch()
    torch.manual_seed(0)
    B, H, W = 24, 96, 144
    for lin in ([1., 1., 1.], [.2, .5, .1]):     # ProPhoto white must map to sRGB white
        pass
    wht = prophoto16_to_lin_srgb(np.full((1, 1, 3), 65535, np.uint16))[0, 0]
    print("ProPhoto white -> linear sRGB:", [round(float(v), 4) for v in wht])
    col = F.interpolate(torch.rand(B, 3, 5, 7), size=(H, W), mode="bilinear").permute(0, 2, 3, 1) * .9 + .05
    inp = s2l(col * (0.6 + 0.4 * torch.linspace(0, 1, H)[None, :, None, None])).to(DEV)
    rnd = lambda lo, hi, p: (torch.rand(B, 1, device=DEV) < p) * (torch.rand(B, 1, device=DEV) * (hi - lo) + lo)
    T = {k: torch.zeros(B, d, device=DEV) for k, d in DIMS.items()}
    T["ev"] = rnd(-1, 1, .9)
    T["wb"] = torch.cat([rnd(-.02, .02, .7), rnd(-.02, .02, .7)], 1)
    T["tone"] = torch.cat([rnd(-.3, .4, .8), rnd(-.25, .25, .4), rnd(-.25, .25, .4), rnd(0, .03, .3)], 1)
    T["sat"] = rnd(-.3, .4, .6)
    T["grade"] = torch.cat([rnd(-.03, .03, .3) for _ in range(2)] + [rnd(-.03, .03, .3) for _ in range(2)], 1)
    T["vig"] = rnd(-1, -.4, .2)
    T = quantize(T)
    with torch.no_grad():
        tgt = render(inp, T, vig_profile(H, W))
        tgt = s2l(torch.round(l2s(tgt) * 255) / 255)                     # emulate 8-bit target
    t0 = time.time()
    q, st = fit_batch(inp, tgt)
    print(f"fit {B} imgs in {time.time() - t0:.1f}s on {DEV}")
    print("dE identity %.2f -> fitted(quantised) %.2f | explained %.2f" % (st["de_id"].mean(), st["de_q"].mean(), st["explained"].mean()))
    for k in DIMS:
        tz, fz = T[k].abs().sum(1) == 0, q[k].abs().sum(1) == 0
        fp = float(((~fz) & tz).float().sum() / tz.float().sum().clamp_min(1)); miss = float((fz & ~tz).float().sum() / (~tz).float().sum().clamp_min(1))
        err = float((q[k] - T[k]).abs()[~tz].mean()) if (~tz).any() else 0.
        print(f"  {k:6s} false-pos {fp:4.0%}  missed {miss:4.0%}  mean|err| on true ops {err:.4f}")
    r = ops_json(q, 0)
    print(json.dumps(r)[:400])
    print(vision_text(q, 0, telemetry_dict(tgt[0].detach().cpu().numpy().astype(np.float32))))
    print(critique_text(telemetry_dict(inp[0].detach().cpu().numpy().astype(np.float32)), q, 0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true"); ap.add_argument("--probe", action="store_true")
    ap.add_argument("--hf_repo", default="logasja/mit-adobe-fivek")
    ap.add_argument("--hf_config", default="c", help="HF dataset config name (logasja/mit-adobe-fivek requires one of a-e; default c)")
    ap.add_argument("--parquet_path", default=None, help="local converted-parquet shard(s) file instead of HF streaming (fallback)")
    ap.add_argument("--split_name", default="train")
    ap.add_argument("--in_col", default="original"); ap.add_argument("--tgt_col", default="c")
    ap.add_argument("--out", default="fivek_v2_out"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--fake", type=int, default=0)
    ap.add_argument("--test_from", type=int, default=4500); ap.add_argument("--min_corr", type=float, default=.6)
    ap.add_argument("--min_explained", type=float, default=.35)
    ap.add_argument("--profile", choices=["base", "vision"], default="base",
                    help="base: sparse labels for FiveK; vision: keeps subtle grade/band tints (LoRA 2)")
    ap.add_argument("--parity-check", action="store_true",
                    help="render 50 synthetic Schema-v2 plans through torch mirror AND NumPy engine; assert mean dE<0.3")
    ap.add_argument("--save-grpo-previews", dest="save_grpo_previews", action="store_true", default=True,
                    help="write previews/<id>_in.jpg + <id>_tgt.jpg (512px q92) for GRPO (default on)")
    ap.add_argument("--no-save-grpo-previews", dest="save_grpo_previews", action="store_false")
    ap.add_argument("--export-sft", dest="export_sft", action="store_true", default=True,
                    help="after fitting, export dataset_train/val.jsonl from kept shards (default on)")
    ap.add_argument("--no-export-sft", dest="export_sft", action="store_false")
    A = ap.parse_args()
    if A.profile == "vision" and _HAVE_TORCH:
        W2["grade"] = W1["grade"] = .04
        W2["bands"] = W1["bands"] = .15
        PRUNE[:] = [(n, k, i, {"grade": .08, "bands": .12}.get(k, t)) for n, k, i, t in PRUNE]
    if A.parity_check:
        parity_check(A)
    elif A.selftest:
        selftest(A)
    elif A.probe:
        probe(A)
    else:
        _require_torch()
        run(A)
