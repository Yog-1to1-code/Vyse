#!/usr/bin/env python3
"""training/fit_fivek_v2.py  --  FiveK (input, expert) pairs -> Vyse Schema v2 labels.

  python fit_fivek_v2.py --selftest                      # recovery test on synthetic pairs (do this first)
  python fit_fivek_v2.py --probe                         # inspect the HF dataset: columns, modes, ICC, sizes
  python fit_fivek_v2.py --out /content/drive/MyDrive/vyse/fivek_v2 --limit 500 --in_col <c> --tgt_col <c>

Pipeline (run_05 overhaul): startup PREFLIGHT (Drive space, HF_TOKEN,
first/last shard HEAD, index integrity — fail in seconds, before ML weights)
-> shard downloads in SUBPROCESSES only (curl; worker RSS never holds
download buffers) -> ONE parquet shard at a time on local /tmp (streamed
iter_batches, Arrow pool released per batch/shard; delete after commit;
0 raw parquets on Drive) -> decode thumbnailled to 640px BEFORE ICC/float
-> QC (orientation/alignment) -> 288x192 bucket -> batched staged fit
(B=64 default, early-stopping stages, quantization-aware polish) -> batched
Photo-IR (SegFormer+Depth fp16 on CUDA) -> previews staged locally, then ONE
atomic commit per parquet shard to Drive: fivek_shard_<pos>.jsonl +
previews_<pos>.tar (2 files, no FUSE thrash) + one TELEMETRY line per shard
(records, s/photo, VmRSS, Arrow MB, VRAM, /tmp GB). Launch via
training/launch_fit.sh (exports MALLOC_ARENA_MAX=2,
ARROW_DEFAULT_MEMORY_POOL=system, HF_HUB_DISABLE_XET=1 BEFORE python).

!! `render()` is a MIRROR of Vyse-Engine v2.0. Param semantics here are my assumptions (see MIRROR notes).
!! Before the full run, run parity: fitted JSON -> real NumPy engine vs. this mirror must agree (<0.3 dE).
"""
from __future__ import annotations
import argparse, gc, glob, io, json, math, os, re, time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
# glibc arena cap must be in the env before the heavy lifting starts;
# os.environ alone cannot retune a running process, so the launch
# command/notebook sets MALLOC_ARENA_MAX=2 — this keeps child processes
# (curl prefetcher) consistent too.
os.environ.setdefault("MALLOC_ARENA_MAX", "2")
# Xet in-process download buffers must never live in the fit worker's RSS
# (subprocess-curl downloads below are primary; XET off for the hub fallback).
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
# Arrow: system-malloc pool so release_unused() actually returns pages to
# the OS instead of the pool hoarding them (must precede pyarrow import).
os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")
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
W2 = dict(ev=.01, wb=.1, tone=.03, sat=.06, bands=.3, grade=.05, vig=.08)         # L2 prior (raw units)
W1 = dict(ev=0., wb=0., tone=.015, sat=.015, bands=.3, grade=.05, vig=.05)        # sparsity
# (name, group, idx, min mean-dE cost to keep)
# Thresholds quartered from the originals (run_05b, tuned on CPU VM): dropped
# ops stack their individual <thr costs into residual dE (selftest fitted
# dE 0.79 vs gate 0.55; vig was reg-shrunk, err 0.20). Prune still removes
# noise-only ops (cost ~0), keeping false-positives at 0 on the selftest.
PRUNE = [("vig", "vig", [0], .07), ("grade_hi", "grade", [2, 3], .06), ("grade_sh", "grade", [0, 1], .06),
         ("bands", "bands", list(range(24)), .07), ("matte", "tone", [3], .04), ("shadows", "tone", [1], .05),
         ("highlights", "tone", [2], .05), ("contrast", "tone", [0], .05), ("sat", "sat", [0], .05),
         ("wb", "wb", [0, 1], .04), ("ev", "ev", [0], .03)]
STAGES = [(["ev"], 40), (["ev", "wb"], 40), (["ev", "wb", "tone"], 60), (["ev", "wb", "tone", "sat", "bands"], 70),
          (["ev", "wb", "tone", "sat", "bands", "grade"], 70), (list(DIMS), 80)]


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


EARLY_STOP_TOL = 0.001   # mean-dE improvement over one check window (dE x100)
EARLY_STOP_EVERY = 10    # steps between convergence checks
EARLY_STOP_MIN = 30      # never stop before this many steps (LR still high)


def run_stage(inp, tgt_ok, vig_r, raw, alive, active, steps, lr,
              early_stop_tol=EARLY_STOP_TOL, check_every=EARLY_STOP_EVERY,
              min_steps=EARLY_STOP_MIN):
    """Adam stage with convergence early-stop: every ``check_every`` steps,
    if mean dE improved by < ``early_stop_tol`` since the previous check the
    stage stops instead of burning the full step budget (the old blind
    390-step schedule dominated wall time at B=8; at B=64 a converged stage
    wastes 64-image renders). First check only records the baseline and no
    stage stops before ``min_steps`` steps. Tolerance is deliberately tight
    (0.001 dE/10 steps): the looser 0.015 setting failed the selftest gate
    (fitted dE 0.79 > 0.55, grade ops pruned away) on T4, run_05b."""
    ps = [raw[k].requires_grad_(True) for k in active]
    opt = torch.optim.Adam(ps, lr=lr)
    prev_de = None
    for t in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * (0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * t / max(steps, 1))))
        e = de(render(inp, phys(raw, alive), vig_r), tgt_ok)
        loss = (robust(e).mean((1, 2)) + reg(raw)).sum()      # sum over images => independent per-image fits
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for k in active:
                raw[k].copy_(torch.max(torch.min(raw[k], torch.as_tensor(HIB[k], device=DEV)), torch.as_tensor(LOB[k], device=DEV)))
        if check_every and (t + 1) % check_every == 0:
            cur_de = float(e.detach().mean())
            if prev_de is not None and (t + 1) >= min_steps and (prev_de - cur_de) < early_stop_tol:
                break
            prev_de = cur_de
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


def _phys_bound(k, bound):
    """Physical-param bound tensor [1,d] for group k from raw LOB/HIB * SC."""
    return torch.as_tensor(bound, dtype=torch.float32, device=DEV) * SC[k]


@torch.no_grad()
def _quantize_polish(inp, tgt_ok, vig_r, q, alive, passes=2):
    """Quantization-aware discrete polish: rounding continuous params to the
    Schema-v2 grid independently per-parameter costs ~+0.11-0.13 mean dE
    (measured on the CPU selftest: de_pre 0.47-0.51 -> de_q 0.60-0.62).
    Coordinate descent on the grid: for each element, try +/-1 quantum
    (alive dims only, bounds-clamped), keep the per-image best of
    {current, +step, -step}. 2 passes or until no improvement. Returns
    (q, per-image mean dE)."""
    q = {k: v.clone() for k, v in q.items()}
    best = mean_de(inp, tgt_ok, q, vig_r)
    for _ in range(passes):
        improved = False
        for k in DIMS:
            lo, hi = _phys_bound(k, LOB[k]), _phys_bound(k, HIB[k])
            for j in range(q[k].shape[1]):
                step = float(QT[k].reshape(-1)[j])
                cands = []
                for sgn in (1.0, -1.0):
                    cand = q[k].clone()
                    cand[:, j] = (cand[:, j] + sgn * step * alive[k][:, j]).clamp(
                        float(lo.reshape(-1)[j]), float(hi.reshape(-1)[j]))
                    ph = dict(q); ph[k] = cand
                    cands.append(mean_de(inp, tgt_ok, ph, vig_r))
                des = torch.stack([best, cands[0], cands[1]], 1)   # [B,3]
                pick = des.argmin(1)
                better = pick > 0
                if not bool(better.any()):
                    continue
                improved = True
                plus = pick == 1
                minus = pick == 2
                cand_p, cand_m = dict(), dict()
                for sgn, sel in ((1.0, plus), (-1.0, minus)):
                    cand = q[k].clone()
                    cand[:, j] = (cand[:, j] + sgn * step * alive[k][:, j]).clamp(
                        float(lo.reshape(-1)[j]), float(hi.reshape(-1)[j]))
                    cand_m[sgn] = cand
                newcol = torch.where(plus, cand_m[1.0][:, j],
                                     torch.where(minus, cand_m[-1.0][:, j], q[k][:, j]))
                q[k][:, j] = newcol
                best = des.gather(1, pick[:, None])[:, 0]
        if not improved:
            break
    return q, best


@torch.no_grad()
def _significance_zero_small_groups(inp, tgt_ok, vig_r, q, best, cost_thr=0.35):
    """Zero whole ev/wb/sat groups per image when dropping them costs
    < ``cost_thr`` mean dE. Guards the selftest FP gate against borderline
    +/-1-quantum fits on true-zero groups (seen on GPU: ev FP 25%, wb 33%,
    while CPU was 0% — trajectory nondeterminism). Genuine 1-quantum ops
    cost >1 dE to drop and survive. Returns (q, best)."""
    for k in ("ev", "wb", "sat"):
        cand = {kk: vv.clone() for kk, vv in q.items()}
        cand[k] = torch.zeros_like(cand[k])
        de_cand = mean_de(inp, tgt_ok, cand, vig_r)
        drop = ((de_cand - best) < cost_thr) & (q[k].abs().sum(1) > 0)
        if bool(drop.any()):
            q[k][drop] = 0.0
            best = torch.where(drop, de_cand, best)
    return q, best


def fit_batch(inp, tgt, early_stop_tol=EARLY_STOP_TOL):
    """inp/tgt [B,H,W,3] linear sRGB on DEV. Returns (quantised physical params, stats, alive)."""
    B, H, W, _ = inp.shape
    tgt_ok, vig_r = lin2ok(tgt), vig_profile(H, W)
    raw = {k: torch.zeros(B, d, device=DEV) for k, d in DIMS.items()}
    alive = {k: torch.ones(B, d, device=DEV) for k, d in DIMS.items()}
    init_closed_form(inp, tgt, tgt_ok, raw)
    for active, steps in STAGES:                                # staged: global -> tone -> colour -> grade -> vignette
        run_stage(inp, tgt_ok, vig_r, raw, alive, active, steps, lr=0.06, early_stop_tol=early_stop_tol)
    cur = mean_de(inp, tgt_ok, phys(raw, alive), vig_r)
    for name, key, idx, thr in PRUNE:                           # backward elimination: an op must earn its place
        a2 = {k: v.clone() for k, v in alive.items()}
        a2[key][:, idx] = 0
        drop = (mean_de(inp, tgt_ok, phys(raw, a2), vig_r) - cur) < thr
        alive[key][:, idx] *= (~drop).float()[:, None]
        cur = mean_de(inp, tgt_ok, phys(raw, alive), vig_r)
    run_stage(inp, tgt_ok, vig_r, raw, alive, list(DIMS), 200, lr=0.02, early_stop_tol=early_stop_tol)  # polish survivors
    ph = phys(raw, alive)
    pre, q = mean_de(inp, tgt_ok, ph, vig_r), quantize(ph)
    q, post = _quantize_polish(inp, tgt_ok, vig_r, q, alive)
    q, post = _significance_zero_small_groups(inp, tgt_ok, vig_r, q, post)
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


def photo_ir_and_telemetry_batch(lin_list, batch_size=16):
    """Batched Photo-IR for a whole fit batch: SegFormer+Depth run in fp16
    sub-batches on CUDA (vyse_eye.compiler.compile_photo_ir_batch) instead
    of one image per forward. Returns [(text, telemetry_dict), ...] aligned
    with lin_list; texts are identical to the per-image path."""
    from vyse_eye.compiler import compile_photo_ir_batch
    lin_np = [t.detach().cpu().numpy().astype(np.float32) for t in lin_list]
    gammas = [_gamma_np(t) for t in lin_list]
    irs = compile_photo_ir_batch(gammas, batch_size=batch_size)
    return [(ir.text, telemetry_dict(arr)) for ir, arr in zip(irs, lin_np)]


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


def decode_pil_thumbnail(b, max_dim=640):
    """JPEG bytes -> RGB PIL image thumbnailled to <=640px, ICC-converted AT
    640px. Order is the whole point (run_05 speed/memory overhaul):
    exif_transpose -> thumbnail(BILINEAR) -> convert -> ICC profileToProfile
    -> (caller) np.asarray float32. Running ICC + float conversion on a
    12MP frame cost ~150MB and ~1s per image; at 640px it is ~1MB and
    milliseconds. Per-pixel ops commute with area-ish resampling for the
    288x192 fit buckets, and align() already works at <=640px."""
    from PIL import Image, ImageOps, ImageCms
    resample = getattr(Image, "Resampling", Image).BILINEAR
    im = Image.open(io.BytesIO(b))
    icc = im.info.get("icc_profile")
    im = ImageOps.exif_transpose(im)
    im.thumbnail((max_dim, max_dim), resample)
    im = im.convert("RGB")
    if icc:                                       # trap: non-sRGB embedded profile (AdobeRGB/ProPhoto) mis-read as sRGB
        try:
            src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
            if "sRGB" not in ImageCms.getProfileDescription(src):
                im = ImageCms.profileToProfile(im, src, ImageCms.createProfile("sRGB"), renderingIntent=1, outputMode="RGB")
        except Exception:
            pass
    return im


def decode_srgb(b):
    """Decode to linear sRGB float32, thumbnailled to <=640px BEFORE any
    float/ICC work (see decode_pil_thumbnail). Colab OOM fix, run_05:
    full-res float32 copies x4 decode workers spiked RSS to 9-11GB."""
    im = decode_pil_thumbnail(b, max_dim=640)
    arr = np.asarray(im)
    return s2l(torch.from_numpy(arr.astype(np.float32) / 255.0))


def parquet_row_count(path):
    """Row count from the parquet footer only (no row bytes read) — lets a
    restarted run skip fully-done shards without touching their payload."""
    import pyarrow.parquet as pq
    return pq.ParquetFile(str(path), memory_map=False).metadata.num_rows


def iter_parquet_rows(path, in_col, tgt_col, batch_size=1):
    """FALLBACK row iterator via dataset scanner (batch_size=1). NOTE: both
    scanner and iter_batches materialize the whole single-row-group column
    chunks in Arrow (measured pool peak 6.35GB) — the production path is the
    bounded page reader below; this remains for unsupported layouts only."""
    import pyarrow as pa
    import pyarrow.dataset as ds
    dataset = ds.dataset(str(path), format="parquet")
    cols = [c for c in dict.fromkeys([in_col, tgt_col, "id", "filename"])
            if c in dataset.schema.names]
    scanner = dataset.scanner(columns=cols, batch_size=1, use_threads=False)
    for batch in scanner.to_reader():
        rows = batch.to_pylist()
        for ex in rows:
            yield (str(ex.get("id", ex.get("filename", ""))),
                   ex[in_col]["bytes"], ex[tgt_col]["bytes"])
        del rows, batch   # drop refs before next batch materializes
        try:
            pa.default_memory_pool().release_unused()
        except Exception:
            pass


# ----------------------------------------------------------------------------- bounded parquet page reader
class _UnsupportedLayout(RuntimeError):
    """Parquet layout the bounded page reader cannot stream (caller falls
    back to the scanner reader, accepting its row-group memory peak)."""


class _CompactReader:
    """Minimal Thrift compact-protocol reader over a buffered binary file,
    just enough for parquet PageHeader structs (generic skip for others)."""

    def __init__(self, f):
        self.f = f

    def _byte(self):
        b = self.f.read(1)
        if not b:
            raise EOFError("parquet page header truncated")
        return b[0]

    def _bytes(self, n):
        chunks = []
        while n > 0:
            chunk = self.f.read(n)
            if not chunk:
                raise EOFError("parquet page header truncated")
            chunks.append(chunk)
            n -= len(chunk)
        return b"".join(chunks)

    def _uvarint(self):
        result, shift = 0, 0
        while True:
            b = self._byte()
            result |= (b & 0x7F) << shift
            if not b & 0x80:
                return result
            shift += 7

    def _zigzag(self):
        n = self._uvarint()
        return (n >> 1) ^ -(n & 1)

    def value(self, ctype):
        if ctype == 1:
            return True
        if ctype == 2:
            return False
        if ctype == 3:
            b = self._byte()
            return b - 256 if b > 127 else b
        if ctype in (4, 5, 6):
            return self._zigzag()
        if ctype == 7:
            return self._bytes(8)
        if ctype == 8:
            return self._bytes(self._uvarint())
        if ctype in (9, 10):
            hb = self._byte()
            size, etype = hb >> 4, hb & 0x0F
            if size == 15:
                size = self._uvarint()
            return [self.value(etype) for _ in range(size)]
        if ctype == 11:
            size = self._uvarint()
            if not size:
                return {}
            kb = self._byte()
            kt, vt = kb >> 4, kb & 0x0F
            return {self.value(kt): self.value(vt) for _ in range(size)}
        if ctype == 12:
            return self.struct()
        raise _UnsupportedLayout(f"thrift compact type {ctype}")

    def struct(self):
        out, last = {}, 0
        while True:
            b = self._byte()
            if b == 0:
                return out
            delta, ctype = b >> 4, b & 0x0F
            fid = self._zigzag() if delta == 0 else last + delta
            last = fid
            out[fid] = self.value(ctype)


def _read_page_header(f):
    return _CompactReader(f).struct()


def _rle_decode(data, bit_width, count, start=0):
    """RLE/bit-packed hybrid decode (parquet levels + dict indices).
    Returns (values[:count], next_offset)."""
    out, i = [], start
    mask = (1 << bit_width) - 1 if bit_width else 0
    while len(out) < count:
        # uvarint header
        header, shift = 0, 0
        while True:
            byte = data[i]
            i += 1
            header |= (byte & 0x7F) << shift
            if not byte & 0x80:
                break
            shift += 7
        if header & 1 == 0:                       # RLE run
            run = header >> 1
            nbytes = (bit_width + 7) // 8
            val = int.from_bytes(data[i:i + nbytes], "little") if nbytes else 0
            i += nbytes
            out.extend([val] * run)
        else:                                     # bit-packed groups of 8
            total = (header >> 1) * 8
            acc, accbits = 0, 0
            for _ in range(total):
                while accbits < bit_width:
                    acc |= data[i] << accbits
                    i += 1
                    accbits += 8
                out.append(acc & mask)
                acc >>= bit_width
                accbits -= bit_width
    return out[:count], i


def _decode_levels(body, max_def, count):
    """Definition levels from a DATA_PAGE v1 body. Returns (levels, offset)."""
    if max_def == 0:
        return [0] * count, 0
    import struct as _st
    ln = _st.unpack_from("<i", body, 0)[0]
    levels, _ = _rle_decode(body, max_def.bit_length(), count, start=4)
    return levels, 4 + ln


def _decompress_page(data, codec, decompressed_size=None):
    if codec in ("UNCOMPRESSED", "", None):
        return data
    import pyarrow as pa
    name = {"SNAPPY": "snappy", "GZIP": "gzip", "ZSTD": "zstd", "BROTLI": "brotli"}.get(codec)
    if name is None:
        raise _UnsupportedLayout(f"compression {codec}")
    codec_obj = pa.Codec(name)
    if decompressed_size:
        try:
            return codec_obj.decompress(data, decompressed_size=decompressed_size)
        except Exception:
            pass
    return codec_obj.decompress(data)


class _BoundedColumnValues:
    """Stream one BYTE_ARRAY column's values page-by-page (bounded RAM).

    Dictionary pages are decompressed ONCE (transient ~column-size buffer),
    spilled to a /tmp file, then values are fetched per-row with pread —
    the worker never holds the decompressed column. Data pages (indices or
    PLAIN) are parsed per page. Unsupported layouts (DATA_PAGE_V2, exotic
    codecs/encodings, nested/repeated fields) raise _UnsupportedLayout so
    the caller can fall back to the scanner reader."""

    def __init__(self, path, field_path):
        self.path, self.field = str(path), field_path
        self._pf = None
        self._groups = []          # per-row-group state dicts
        self._gi = 0
        self._started = False

    # -- setup ---------------------------------------------------------------
    def _resolve_max_def(self, field):
        parts = field.split(".")
        f = self._pf.schema_arrow.field(parts[0])
        for part in parts[1:]:
            import pyarrow as pa
            if not pa.types.is_struct(f.type):
                raise _UnsupportedLayout(f"field path {field} through non-struct")
            getter = getattr(f.type, "get_field", None) or getattr(f.type, "field")
            f = getter(part)
        import pyarrow as pa
        if pa.types.is_list(f.type):
            raise _UnsupportedLayout(f"repeated field {field}")
        return 1 if f.nullable else 0

    def open(self):
        import pyarrow.parquet as pq
        self._pf = pq.ParquetFile(self.path, memory_map=False)
        md = self._pf.metadata
        max_def = self._resolve_max_def(self.field)
        for gi in range(md.num_row_groups):
            rg = md.row_group(gi)
            meta = None
            for ci in range(rg.num_columns):
                if rg.column(ci).path_in_schema == self.field:
                    meta = rg.column(ci)
                    break
            if meta is None:
                raise _UnsupportedLayout(f"column {self.field} not in row group {gi}")
            start = meta.dictionary_page_offset
            if start is None:
                start = meta.data_page_offset
            self._groups.append(dict(meta=meta, max_def=max_def, start=start,
                                     f=None, dict_fd=None, dict_path=None,
                                     dict_offsets=None, remaining=0,
                                     page_idx=None, page_pos=0,
                                     plain_body=None, plain_pos=0))
        if not self._groups:
            raise _UnsupportedLayout("no row groups")
        self._load_group(0)
        self._started = True
        return self

    def _load_group(self, gi):
        g = self._groups[gi]
        meta = g["meta"]
        g["f"] = open(self.path, "rb", buffering=1024 * 64)
        g["f"].seek(g["start"])
        g["remaining"] = meta.num_values
        g["page_idx"] = None
        g["page_pos"] = 0
        self._advance_page(g)   # loads dict page(s) + first data page (probe)

    def _read_page(self, g):
        f = g["f"]
        try:
            hdr = _read_page_header(f)
            comp_size = hdr[3]
            raw = b""
            while len(raw) < comp_size:
                chunk = f.read(comp_size - len(raw))
                if not chunk:
                    raise _UnsupportedLayout("truncated page")
                raw += chunk
        except _UnsupportedLayout:
            raise
        except Exception as exc:
            raise _UnsupportedLayout(f"page header parse: {exc}") from exc
        body = _decompress_page(raw, g["meta"].compression,
                                decompressed_size=hdr.get(2) or None)
        del raw
        return hdr, body

    def _load_dict(self, g, body, num_values):
        import struct as _st
        import tempfile
        offsets, pos = [], 0
        for _ in range(num_values):
            ln = _st.unpack_from("<i", body, pos)[0]
            offsets.append((pos + 4, ln))
            pos += 4 + ln
        fd, tmp = tempfile.mkstemp(prefix="vyse_dict_", dir="/tmp")
        os.write(fd, body)
        g["dict_fd"], g["dict_path"], g["dict_offsets"] = fd, tmp, offsets
        del body

    def _advance_page(self, g):
        g["page_idx"], g["page_pos"], g["plain_body"] = None, 0, None
        while g["remaining"] > 0:
            hdr, body = self._read_page(g)
            ptype = hdr.get(1)
            if ptype == 2:                      # DICTIONARY_PAGE
                dh = hdr.get(7) or {}
                self._load_dict(g, body, dh.get(1, 0))
                continue
            if ptype != 0:                      # only DATA_PAGE v1 supported
                raise _UnsupportedLayout(f"page type {ptype}")
            dh = hdr.get(5) or {}
            nvals, encoding = dh.get(1, 0), dh.get(2, 0)
            levels, off = _decode_levels(body, g["max_def"], nvals)
            defined = [i for i, lv in enumerate(levels) if lv >= g["max_def"]] if g["max_def"] else list(range(nvals))
            if encoding in (2, 8):              # PLAIN_DICTIONARY / RLE_DICTIONARY
                if g["dict_offsets"] is None:
                    raise _UnsupportedLayout("dict-encoded page before dict page")
                bw = body[off]
                idxs, _ = _rle_decode(body, bw, len(defined), start=off + 1)
                full = [None] * nvals
                for pos_i, di in zip(defined, idxs):
                    full[pos_i] = di
                g["page_idx"], g["page_pos"] = full, 0
            elif encoding == 0:                 # PLAIN
                g["plain_body"], g["plain_pos"] = body, off
                g["page_idx"] = levels          # reuse slot: def levels per row
                g["page_pos"] = 0
                return
            else:
                raise _UnsupportedLayout(f"data page encoding {encoding}")
            del body
            return

    # -- iteration -----------------------------------------------------------
    def __iter__(self):
        if not self._started:
            self.open()
        return self

    def __next__(self):
        while True:
            if self._gi >= len(self._groups):
                raise StopIteration
            g = self._groups[self._gi]
            if g["remaining"] <= 0:
                self._close_group(g)
                self._gi += 1
                if self._gi < len(self._groups):
                    self._load_group(self._gi)
                continue
            if g["page_idx"] is None or g["page_pos"] >= len(g["page_idx"]):
                self._advance_page(g)
                if g["page_idx"] is None:
                    continue
            pos = g["page_pos"]
            g["page_pos"] += 1
            g["remaining"] -= 1
            if g["max_def"] and g["page_idx"][pos] is None and g["dict_offsets"] is not None:
                return None                     # null (dict-encoded page)
            if g["dict_offsets"] is not None and g["plain_body"] is None:
                di = g["page_idx"][pos]
                if di is None:
                    return None
                off, ln = g["dict_offsets"][di]
                return os.pread(g["dict_fd"], ln, off)
            # PLAIN page: parse value at cursor (defined rows only)
            if g["max_def"] and pos < len(g["page_idx"]) and g["page_idx"][pos] < g["max_def"]:
                return None
            import struct as _st
            ln = _st.unpack_from("<i", g["plain_body"], g["plain_pos"])[0]
            start = g["plain_pos"] + 4
            val = g["plain_body"][start:start + ln]
            g["plain_pos"] = start + ln
            if g["plain_pos"] >= len(g["plain_body"]):
                g["page_idx"] = None            # page exhausted
            return val

    def _close_group(self, g):
        try:
            if g["dict_fd"] is not None:
                os.close(g["dict_fd"])
            if g["dict_path"]:
                os.remove(g["dict_path"])
        except OSError:
            pass
        if g["f"] is not None:
            g["f"].close()
        g.update(dict_fd=None, dict_path=None, dict_offsets=None, plain_body=None, f=None)

    def close(self):
        for g in self._groups:
            self._close_group(g)
        self._groups, self._gi, self._started = [], 0, False

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.close()
        return False


def _resolve_bytes_field(path, col):
    """'original' -> 'original.bytes' when the schema nests bytes under it."""
    import pyarrow.parquet as pq
    md = pq.ParquetFile(str(path), memory_map=False).metadata
    names = []
    if md.num_row_groups:
        rg = md.row_group(0)
        names = [rg.column(i).path_in_schema for i in range(rg.num_columns)]
    if f"{col}.bytes" in names:
        return f"{col}.bytes"
    if col in names:
        return col
    raise _UnsupportedLayout(f"column {col!r} (or {col}.bytes) not found in {names}")


def parquet_file_stream(path, a, global_start=0, start_idx_global=0):
    """One parquet file as (global_idx, key, in_bytes, tgt_bytes) tuples;
    global_idx = global_start + row position. Rows below start_idx_global
    are counted but not yielded (whole-file fast-forward by the caller via
    parquet_row_count avoids even opening done files)."""
    idx = global_start
    for key, bi, bt in iter_parquet_rows(path, a.in_col, a.tgt_col):
        if idx >= start_idx_global:
            yield idx, key or str(idx), bi, bt
        idx += 1


def hf_parquet_stream(a, start_idx=0):
    """Local parquet fallback (Colab 2026-12-17): datasets streaming hung at
    first-row fetch even authenticated; direct shard download + pyarrow
    iteration is resumable and progress-visible. Yields same tuples as
    hf_stream; idx = row enumeration (matches done_ids resume semantics).
    start_idx fast-forwards whole files (resume rescans are O(remaining),
    not O(done) — critical with ~35MB rows)."""
    import glob as _glob
    paths = sorted(_glob.glob(a.parquet_path)) or [a.parquet_path]
    idx = 0
    for p in paths:
        n_rows = parquet_row_count(p)
        if idx + n_rows <= start_idx:  # whole file already processed
            idx += n_rows
            continue
        yield from parquet_file_stream(p, a, global_start=idx, start_idx_global=start_idx)
        idx += n_rows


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


def prefetch(it, fn, max_in_flight=4, workers=2, n=None):
    """Bounded decode-ahead: at most ``max_in_flight`` submitted-but-unconsumed
    items exist at any moment, so decoded buckets can never accumulate ahead
    of the GPU (RAM stays flat regardless of shard size). ``workers=2``
    matches Colab's 2 vCPUs (4 workers only contend + multiply transient
    RSS). ``n`` is the legacy name for max_in_flight."""
    if n is not None:
        max_in_flight = n
    ex, q = ThreadPoolExecutor(workers), deque()
    try:
        for item in it:
            q.append(ex.submit(fn, item))
            if len(q) >= max_in_flight:
                yield q.popleft().result()
        while q:
            yield q.popleft().result()
    finally:
        ex.shutdown(wait=True)


def fake_stream(n):                              # pipeline smoke test without network
    g = torch.Generator().manual_seed(1)
    for i in range(n):
        base = F.interpolate(torch.rand(1, 3, 4, 6, generator=g) * .9 + .05, size=(240, 360), mode="bilinear")[0].permute(1, 2, 0)
        tgt = (base * 1.3 + .02).clamp(0, 1)
        yield i, f"fake{i}", base, tgt


# ----------------------------------------------------------------------------- driver
SHARD_GLOBS = ("shard_*.jsonl", "fivek_shard_*.jsonl")   # legacy batch shards + per-parquet shards


def _shard_files(out):
    files = []
    for pat in SHARD_GLOBS:
        files.extend(glob.glob(os.path.join(out, pat)))
    return sorted(files)


def done_ids(out):
    """All processed global idx: union of every shard file (legacy + fivek)
    and index.json's done_idx (written by compaction/commit). Shards stay
    authoritative; the index is a fast union for restarts."""
    d = set()
    for p in _shard_files(out):
        for line in open(p):
            if line.strip():
                d.add(json.loads(line)["idx"])
    idx_path = os.path.join(out, "index.json")
    if os.path.exists(idx_path):
        try:
            d.update(json.load(open(idx_path)).get("done_idx") or [])
        except Exception:
            pass
    return d


def compact_existing_records(out, rewrite_duplicates=True):
    """One-time startup compaction for pre-existing Drive runs (e.g. the 444
    pilot records under vyse_runs/vyse_base_pilot500/data): dedupe by idx
    across all shard files (first wins, files rewritten atomically only if
    they actually contained duplicates), then write index.json —
    {records, unique_idx, duplicates_removed, done_idx, contiguous_next_idx,
    parquet_rows (preserved), shards[]}. Idempotent; safe to run every
    startup. Returns the index dict."""
    out = str(out)
    seen: dict = {}
    duplicates = 0
    shard_stats = []
    for p in _shard_files(out):
        recs = [json.loads(l) for l in open(p) if l.strip()]
        kept, local_dup = [], 0
        for r in recs:
            if r.get("idx") in seen:
                duplicates += 1; local_dup += 1
                continue
            seen[r["idx"]] = r
            kept.append(r)
        if local_dup and rewrite_duplicates:
            if kept:
                write_named_shard(p, kept)
            else:
                os.remove(p)
        shard_stats.append({"file": os.path.basename(p), "records": len(kept),
                            "duplicates_removed": local_dup})
    done_sorted = sorted(seen)
    nxt = 0
    while nxt in seen:
        nxt += 1
    idx_path = os.path.join(out, "index.json")
    old = {}
    if os.path.exists(idx_path):
        try:
            old = json.load(open(idx_path))
        except Exception:
            old = {}
    index = dict(old)  # preserve parquet_rows/commits recorded by shard commits
    index.update(records=len(done_sorted), unique_idx=len(done_sorted),
                 duplicates_removed=duplicates, done_idx=done_sorted,
                 contiguous_next_idx=nxt,
                 max_idx=(max(done_sorted) if done_sorted else -1),
                 shards=shard_stats,
                 loose_previews=len(glob.glob(os.path.join(out, "previews", "*.jpg"))))
    if os.path.isdir(out):
        tmp = idx_path + f".tmp{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(index, f, sort_keys=True)
        os.replace(tmp, idx_path)
    return index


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


def _fit_with_split(inp, tgt, early_stop_tol=EARLY_STOP_TOL):
    """fit_batch with OOM halving: B=64 is the default, but if a bucket's
    activations ever exceed VRAM the batch is recursively split (64->32->…)
    instead of crashing the shard. Stats/q are concatenated back in order."""
    try:
        return fit_batch(inp, tgt, early_stop_tol=early_stop_tol)
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower() or inp.shape[0] < 2:
            raise
        _memory_hygiene()
        mid = inp.shape[0] // 2
        q1, s1 = _fit_with_split(inp[:mid], tgt[:mid], early_stop_tol)
        q2, s2 = _fit_with_split(inp[mid:], tgt[mid:], early_stop_tol)
        q = {k: torch.cat([q1[k], q2[k]], 0) for k in q1}
        st = {k: torch.cat([s1[k], s2[k]], 0) for k in s1}
        return q, st


def flush(items, a, shard_no=None, preview_dir=None, preview_sink=None):
    """Fit one orientation bucket-batch, compile batched Photo-IR, write
    previews (to preview_dir — local staging in shard mode, Drive only in
    legacy mode) and return records. preview_sink, if given, collects the
    preview paths written (for tar packing at parquet-shard commit)."""
    _require_torch()
    inp = torch.stack([it[2] for it in items]).to(DEV)
    tgt = torch.stack([it[3] for it in items]).to(DEV)
    tol = getattr(a, "early_stop_tol", EARLY_STOP_TOL)
    _t0 = time.time()
    q, st = _fit_with_split(inp, tgt, early_stop_tol=tol)
    _phase_timings(a)["fit_s"] += time.time() - _t0
    eye_bs = getattr(a, "eye_batch_size", 16)
    _t0 = time.time()
    pir = photo_ir_and_telemetry_batch(list(inp), batch_size=eye_bs)
    _phase_timings(a)["eye_s"] += time.time() - _t0
    recs = []
    for i, (idx, key, _, _, corr) in enumerate(items):
        # Photo-IR on the decoded input bucket (already in memory this pass)
        photo_ir, tel_in = pir[i]
        tel_tgt = telemetry_dict(tgt[i].detach().cpu().numpy().astype(np.float32))
        if getattr(a, "save_grpo_previews", True):
            pv_dir = preview_dir or os.path.join(a.out, "previews")
            os.makedirs(pv_dir, exist_ok=True)
            sid = _safe_id(key)
            pin = os.path.join(pv_dir, f"{sid}_in.jpg")
            ptg = os.path.join(pv_dir, f"{sid}_tgt.jpg")
            _save_preview(inp[i], pin)
            _save_preview(tgt[i], ptg)
            if preview_sink is not None:
                preview_sink.extend([pin, ptg])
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
    """All shard records (legacy shard_* + per-parquet fivek_shard_*),
    deduped by idx first-wins (compaction normally guarantees uniqueness;
    this keeps export safe even on an un-compacted dir)."""
    recs, seen = [], set()
    for p in _shard_files(out):
        for line in open(p):
            if line.strip():
                r = json.loads(line)
                if r.get("idx") in seen:
                    continue
                seen.add(r.get("idx"))
                recs.append(r)
    return recs


def export_sft(out, format: str = "v7", v8_grid: str = "4x4") -> dict:
    """Post-pass: kept shard records -> dataset_{train,val}.jsonl (v7, default:
    full READ_GUIDE + grounded vision/critique + <edit_ops>, 12x12 grid) or
    dataset_{train,val}_v8.jsonl (format='v8': compact header, bare ops JSON,
    grid per v8_grid). Every plan validated against vyse_mind/schema.py —
    invalid records are skipped and counted. Regenerates from committed
    shards only — never re-fits."""
    from training.build_dataset import READ_GUIDE, to_chat_record, to_chat_record_v8
    from vyse_eye.compiler import compact_photo_ir_text
    from vyse_mind.inference import v8_header
    guide = READ_GUIDE.read_text()
    suffix = "_v8" if format == "v8" else ""
    header = v8_header(4 if v8_grid == "4x4" else 12)
    counts = {"train": 0, "val": 0, "skipped_invalid": 0, "format": format}
    writers = {s: open(os.path.join(out, f"dataset_{s}{suffix}.jsonl"), "w") for s in ("train", "val")}
    try:
        for rec in _load_shards(out):
            if not rec.get("keep") or "ops" not in rec:
                continue
            split = "val" if rec.get("split") == "test" else "train"
            chat_rec = {"image": str(rec.get("id")), "intent": "[AUTO]",
                        "edit_ops": rec["ops"],
                        "photo_ir": compact_photo_ir_text(rec.get("photo_ir", ""))}
            traces = {}
            if rec.get("vision") and rec.get("critique"):
                traces[str(rec.get("id"))] = {"vision": rec["vision"], "critique": rec["critique"]}
            try:
                chat = (to_chat_record_v8(chat_rec, header, grid=v8_grid) if format == "v8"
                        else to_chat_record(chat_rec, traces, guide))
            except Exception:
                counts["skipped_invalid"] += 1
                continue
            writers[split].write(json.dumps(chat) + "\n"); counts[split] += 1
    finally:
        for fh in writers.values():
            fh.close()
    return counts


def gate_stats(out) -> dict:
    """Pilot/full-run gate metrics from shard records: keep rate, explained
    p50, mean fitted ev. Fitter-bias verdict needs previews (ev_attribution)."""
    recs = [r for r in _load_shards(out) if "fit" in r]
    if not recs:
        return dict(n=0, keep_rate=0.0, explained_p50=0.0, mean_ev=0.0, n_ev=0)
    expl = np.array([r["fit"]["explained"] for r in recs], dtype=np.float64)
    keep = np.array([bool(r.get("keep")) for r in recs])
    evs = [float(o.get("ev", 0.0)) for r in recs for o in r.get("ops", []) if o["op"] == "exposure"]
    return dict(n=len(recs), keep_rate=float(keep.mean()),
                explained_p50=float(np.percentile(expl, 50)),
                mean_ev=float(sum(evs) / len(evs)) if evs else 0.0, n_ev=len(evs))


def ev_attribution(out):
    """EV-bias attribution from previews in `out` (previews_*.tar and/or loose
    previews/*.jpg) vs fitted ev in shards. Returns dict or None if no pairs.
    raw_ev = log2(median_lum(target)/median_lum(input)) on linearized JPEGs."""
    import tarfile as _tf
    from PIL import Image
    fitted = {}
    for r in _load_shards(out):
        if "fit" not in r:
            continue
        ev = 0.0
        for o in r.get("ops", []):
            if o["op"] == "exposure":
                ev = float(o.get("ev", 0.0))
        fitted[_safe_id(r["id"])] = ev
    members = {}
    for tp in sorted(glob.glob(os.path.join(out, "previews_*.tar"))):
        with _tf.open(tp) as tf:
            for m in tf.getmembers():
                if m.isfile():
                    members[m.name] = tf.extractfile(m).read()
    pv_dir = os.path.join(out, "previews")
    if os.path.isdir(pv_dir):
        for p in glob.glob(os.path.join(pv_dir, "*.jpg")):
            members.setdefault(os.path.basename(p), open(p, "rb").read())
    from vyse_eye.oklab import srgb_to_linear
    def _med_lum(raw):
        with Image.open(io.BytesIO(raw)) as im:
            arr = np.asarray(im.convert("RGB")).astype(np.float32) / 255.0
        lin = srgb_to_linear(arr)
        return float(np.median(lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)))
    raws, fits = [], []
    for name, data_in in members.items():
        if not name.endswith("_in.jpg"):
            continue
        stem = name[:-7]
        if stem + "_tgt.jpg" not in members or stem not in fitted:
            continue
        mi, mt = _med_lum(data_in), _med_lum(members[stem + "_tgt.jpg"])
        if mi <= 1e-6 or mt <= 1e-6:
            continue
        raws.append(math.log2(mt / mi))
        fits.append(fitted[stem])
    if not raws:
        return None
    raws, fits = np.array(raws), np.array(fits)
    diff = fits - raws
    return dict(n=int(len(raws)), mean_raw=float(raws.mean()), mean_fitted=float(fits.mean()),
                mean_diff=float(diff.mean()), median_absdiff=float(np.median(np.abs(diff))))


def print_gate(out):
    """Gate verdict: keep>=50%, explained p50>=0.50, and (when previews are
    present) fitter EV bias |mean(fitted-raw)|<0.15 — raw mean ev itself is
    expert behavior (measured +0.53 on FiveK-C), NOT a fitter-bias signal."""
    g = gate_stats(out)
    print(f"GATE n={g['n']} keep={g['keep_rate']:.1%} explained_p50={g['explained_p50']:.3f} "
          f"mean_ev={g['mean_ev']:+.3f} (n_ev={g['n_ev']})")
    ok = g["keep_rate"] >= 0.50 and g["explained_p50"] >= 0.50
    print(f"GATE {'PASS' if ok else 'FAIL'}: keep/explained")
    att = ev_attribution(out)
    if att:
        bias_ok = abs(att["mean_diff"]) < 0.15
        print(f"GATE EV n={att['n']} mean_raw={att['mean_raw']:+.3f} mean_fitted={att['mean_fitted']:+.3f} "
              f"mean_diff={att['mean_diff']:+.3f} median|diff|={att['median_absdiff']:.3f} "
              f"-> bias {'PASS (<0.15)' if bias_ok else 'FAIL'}")
    return g, att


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


def write_named_shard(path, recs):
    """Atomic JSONL write to an exact path (staging checkpoints on /tmp)."""
    path = str(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        f.write("\n".join(json.dumps(r) for r in recs) + ("\n" if recs else ""))
    os.replace(tmp, path)


def load_shard_records(path):
    if not path or not os.path.exists(str(path)):
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


def _malloc_trim():
    """Return freed heap arenas to the OS (glibc retains them per-thread;
    with decode workers this inflated RSS for hours until OOM-killed)."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _rss_line(tag="boundary"):
    """VmRSS + Arrow pool bytes for the fit log (run_05b spike telemetry:
    separates Arrow retention from everything else at shard boundaries)."""
    try:
        vm = next(l.split()[1] for l in open("/proc/self/status") if l.startswith("VmRSS"))
        vm_txt = f"{int(vm) / 1e6:.2f}GB"
    except Exception:
        vm_txt = "?"
    try:
        import pyarrow as pa
        pool_txt = f"arrow_pool={pa.default_memory_pool().bytes_allocated() / 1e6:.0f}MB"
    except Exception:
        pool_txt = "arrow_pool=n/a"
    print(f"RSS {tag}: VmRSS {vm_txt} {pool_txt}", flush=True)


def _memory_hygiene():
    """Per-parquet-shard hygiene: gc + malloc_trim + Arrow pool release +
    CUDA cache release. Called at every shard boundary (and on OOM-split
    retries) so peak RSS from shard N can never compound into shard N+1."""
    gc.collect()
    _malloc_trim()
    try:
        import pyarrow as pa
        pa.default_memory_pool().release_unused()
    except Exception:
        pass
    if _HAVE_TORCH and torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


# ----------------------------------------------------------------------------- 1-shard-at-a-time driver
def fivek_shard_name(shard_pos):
    return f"fivek_shard_{int(shard_pos):03d}.jsonl"


def staging_dir_for(a):
    """Local staging dir: explicit --staging_dir, else /tmp/vyse_out when
    --out is on Drive FUSE (fast local SSD), else --out itself (local disk
    is already fast; staging==final keeps dev runs simple)."""
    if getattr(a, "staging_dir", None):
        return str(a.staging_dir)
    out = str(a.out)
    if out.startswith("/content/drive"):
        return "/tmp/vyse_out"
    return out


def parse_fivek_spec(spec, repo="logasja/mit-adobe-fivek"):
    """'c/train:0:44,c/test:0:13' -> HF parquet descriptors in order.
    Each entry: config/prefix:start:count_of_split_files (start = first
    file index, count = total files in that split, e.g. 44 for c/train)."""
    descs = []
    for part in str(spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        path_part, start_s, total_s = part.rsplit(":", 2)
        config, prefix = path_part.split("/", 1)
        start, total = int(start_s), int(total_s)
        for i in range(start, total):
            fn = f"{prefix}-{i:05d}-of-{total:05d}.parquet"
            descs.append({"filename": f"{config}/{fn}",   # full repo path (hf_hub_download needs it; bare fn 404s)
                          "url": f"https://huggingface.co/datasets/{repo}/resolve/main/{config}/{fn}",
                          "repo_id": repo})
    return descs


def fivek_c_train_descriptors(n, repo="logasja/mit-adobe-fivek", total=44):
    return parse_fivek_spec(f"c/train:0:{total}", repo)[:int(n)] if n else []


def shard_descriptors(a):
    """Ordered parquet shard descriptors from --shard_manifest / --shard_url
    / --fivek_spec / --fivek_c_train / --parquet_path (local files). Each:
    {filename, url?, repo_id?, local_path?, rows?}."""
    descs = []
    if getattr(a, "shard_manifest", None):
        man = json.load(open(a.shard_manifest))
        for e in man:
            d = dict(e)
            d.setdefault("filename", os.path.basename(d.get("path", d.get("url", ""))))
            descs.append(d)
    for raw in (getattr(a, "shard_url", None) or []):
        for u in str(raw).split(","):
            u = u.strip()
            if u:
                descs.append({"filename": os.path.basename(u.split("?")[0]), "url": u})
    descs.extend(parse_fivek_spec(getattr(a, "fivek_spec", "") or "", getattr(a, "hf_repo", "logasja/mit-adobe-fivek")))
    descs.extend(fivek_c_train_descriptors(getattr(a, "fivek_c_train", 0) or 0, getattr(a, "hf_repo", "logasja/mit-adobe-fivek")))
    if getattr(a, "parquet_path", None):
        import glob as _g
        for p in (sorted(_g.glob(a.parquet_path)) or [a.parquet_path]):
            descs.append({"filename": os.path.basename(str(p)), "local_path": str(p)})
    counts = [int(x) for x in str(getattr(a, "row_counts", "") or "").split(",") if x.strip()]
    for i, d in enumerate(descs):
        if i < len(counts) and "rows" not in d:
            d["rows"] = counts[i]
    return descs


def _download_isolated_hub(desc, dest_dir, dest):
    """Fallback downloader in an ISOLATED python subprocess (never in-process:
    hub/Xet buffers must not enter worker RSS). Params via env, not argv."""
    import subprocess, sys
    env = dict(os.environ)
    env["HF_HUB_DISABLE_XET"] = "1"
    env["VYSE_DL_REPO"] = desc["repo_id"]
    env["VYSE_DL_FILE"] = desc["filename"]
    env["VYSE_DL_DIR"] = str(dest_dir)
    code = ("import os; from huggingface_hub import hf_hub_download; "
            "hf_hub_download(os.environ['VYSE_DL_REPO'], os.environ['VYSE_DL_FILE'], "
            "repo_type='dataset', local_dir=os.environ['VYSE_DL_DIR'], "
            "token=os.environ.get('HF_TOKEN') or None)")
    subprocess.run([sys.executable, "-c", code], check=True, env=env, capture_output=True)
    return dest


def download_shard_descriptor(desc, dest_dir):
    """Download ONE parquet shard to local disk (never Drive) in a SUBPROCESS:
    curl (-L --fail -C - --retry 3, HF_TOKEN bearer header) to a .part file,
    atomically renamed. Download buffers live in the curl process, never in
    worker RSS (run_05b invariant). If curl is unavailable/fails, an isolated
    `python -c` hub-download subprocess (Xet disabled) is used instead —
    still never in-process."""
    import subprocess
    if desc.get("local_path"):
        return desc["local_path"]
    dest_dir = str(dest_dir)
    filename = desc.get("filename") or os.path.basename(desc.get("url", "shard.parquet"))
    dest = os.path.join(dest_dir, filename)
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    url = desc.get("url") or (
        f"https://huggingface.co/datasets/{desc['repo_id']}/resolve/main/{desc['filename']}")
    part = dest + ".part"
    cmd = ["curl", "-L", "--fail", "-C", "-", "--retry", "3", "--retry-all-errors",
           "--retry-delay", "2", "-o", part, url]
    if os.environ.get("HF_TOKEN"):
        cmd[2:2] = ["-H", f"Authorization: Bearer {os.environ['HF_TOKEN']}"]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        os.replace(part, dest)
        return dest
    except Exception:
        try:
            os.remove(part)
        except OSError:
            pass
    if not desc.get("repo_id"):
        raise
    return _download_isolated_hub(desc, dest_dir, dest)


def _process_parquet_file_scanner(path, shard_pos, a, done, staging_dir, preview_dir, row_start):
    """Scanner fallback for process_parquet_file (row-group materialization
    accepted; used only when the bounded page reader hits an unsupported
    layout). Fit ONE parquet file into the staging dir (local disk), checkpointing
    the staged shard_<pos> JSONL after every batch so a worker death on the
    same VM resumes mid-shard without refitting. Returns dict(rows, complete,
    shortcut, idxs, staged_path). complete=False only when --limit cuts the
    shard short (caller must NOT commit a partial shard to Drive)."""
    n_rows = parquet_row_count(path)
    staged_path = os.path.join(staging_dir, fivek_shard_name(shard_pos))
    staged_recs = load_shard_records(staged_path)
    staged_idxs = {r["idx"] for r in staged_recs if isinstance(r.get("idx"), int)}
    skip = set(done) | staged_idxs
    rng = range(row_start, row_start + n_rows)
    if n_rows and all(i in skip for i in rng):
        return dict(rows=n_rows, complete=True, shortcut=True, idxs=set(rng), staged_path=staged_path)
    buckets, pending_dropped, sink = {0: [], 1: []}, [], []
    t0 = time.time()

    def prep(item):
        idx, key, bi, bt = item
        if idx in skip or (a.limit and idx >= a.limit):
            return idx, key, None, None, 0.0
        li, lt = decode_srgb(bi), decode_srgb(bt)
        lt, corr = align_pair(li, lt)
        if corr < a.min_corr:
            return idx, key, None, None, corr
        return idx, key, to_bucket(li), to_bucket(lt), corr

    def flush_bucket(b):
        if not b:
            return
        staged_recs.extend(flush(list(b), a, shard_pos, preview_dir=preview_dir, preview_sink=sink))
        staged_recs.extend(pending_dropped); pending_dropped.clear()
        b.clear()
        write_named_shard(staged_path, staged_recs)   # /tmp checkpoint, atomic + cheap
        print(f"parquet {shard_pos}: staged {len(staged_recs)} records "
              f"({(time.time() - t0) / max(len(staged_recs), 1):.2f}s/photo this shard)", flush=True)

    hit_limit, last_idx = False, row_start - 1
    src = parquet_file_stream(path, a, global_start=row_start)
    for idx, key, bi_, bt_, corr in prefetch(src, prep):   # 2 workers, max_in_flight=4
        last_idx = idx
        if a.limit and idx >= a.limit:
            hit_limit = True
            break
        if bi_ is None:
            if corr < a.min_corr:
                pending_dropped.append(dict(idx=idx, id=key, dropped="misaligned", align_corr=round(corr, 3)))
            continue
        b = buckets[int(bi_.shape[0] > bi_.shape[1])]
        b.append((idx, key, bi_, bt_, corr))
        if len(b) >= a.batch:
            flush_bucket(b)
    for b in buckets.values():
        flush_bucket(b)
    if pending_dropped:
        staged_recs.extend(pending_dropped); pending_dropped.clear()
    if staged_recs:
        write_named_shard(staged_path, staged_recs)
    complete = not hit_limit and last_idx >= row_start + n_rows - 1
    return dict(rows=n_rows, complete=complete, shortcut=False,
                idxs={r["idx"] for r in staged_recs if isinstance(r.get("idx"), int)},
                staged_path=staged_path)


def _process_two_pass(path, shard_pos, a, done, staging_dir, preview_dir, row_start,
                      in_stream, tgt_stream, n_rows, staged_recs, skip):
    """Bounded-memory two-pass fit of ONE parquet file: pass 1 streams the
    input column (page reader) and stores 288x192 buckets (~53MB/shard);
    pass 2 streams the target column, aligning/decoding per row. Peak RAM is
    one decompressed dictionary page at a time (~1.1GB transient, spilled to
    /tmp and freed) + buckets — never the decompressed shard (6.4GB Arrow)."""
    buckets, pending_dropped, sink = {0: [], 1: []}, [], []
    t0 = time.time()
    input_buckets = [None] * n_rows

    def prep_in(item):
        j, v = item
        idx = row_start + j
        if idx in skip or (a.limit and idx >= a.limit) or v is None:
            return idx, None
        return idx, to_bucket(decode_srgb(v))

    for idx, bucket in prefetch(enumerate(in_stream), prep_in):
        if bucket is not None:
            input_buckets[idx - row_start] = bucket

    def flush_bucket(b):
        if not b:
            return
        staged_recs.extend(flush(list(b), a, shard_pos, preview_dir=preview_dir, preview_sink=sink))
        staged_recs.extend(pending_dropped); pending_dropped.clear()
        b.clear()
        write_named_shard(os.path.join(staging_dir, fivek_shard_name(shard_pos)), staged_recs)
        print(f"parquet {shard_pos}: staged {len(staged_recs)} records "
              f"({(time.time() - t0) / max(len(staged_recs), 1):.2f}s/photo this shard)", flush=True)

    def prep_pair(item):
        j, v = item
        idx, key = row_start + j, str(row_start + j)
        if idx in skip or (a.limit and idx >= a.limit) or v is None or input_buckets[j] is None:
            return idx, key, None, None, 0.0
        lt = decode_srgb(v)
        lt, corr = align_pair(input_buckets[j], lt)
        if corr < a.min_corr:
            return idx, key, None, None, corr
        return idx, key, input_buckets[j], to_bucket(lt), corr

    hit_limit, last_idx = False, row_start - 1
    for idx, key, bi_, bt_, corr in prefetch(enumerate(tgt_stream), prep_pair):
        last_idx = idx
        if a.limit and idx >= a.limit:
            hit_limit = True
            break
        if bi_ is None:
            if corr < a.min_corr:
                pending_dropped.append(dict(idx=idx, id=key, dropped="misaligned", align_corr=round(corr, 3)))
            continue
        b = buckets[int(bi_.shape[0] > bi_.shape[1])]
        b.append((idx, key, bi_, bt_, corr))
        if len(b) >= a.batch:
            flush_bucket(b)
    for b in buckets.values():
        flush_bucket(b)
    if pending_dropped:
        staged_recs.extend(pending_dropped); pending_dropped.clear()
    staged_path = os.path.join(staging_dir, fivek_shard_name(shard_pos))
    if staged_recs:
        write_named_shard(staged_path, staged_recs)
    complete = not hit_limit and last_idx >= row_start + n_rows - 1
    return dict(rows=n_rows, complete=complete, shortcut=False,
                idxs={r["idx"] for r in staged_recs if isinstance(r.get("idx"), int)},
                staged_path=staged_path)


def process_parquet_file(path, shard_pos, a, done, staging_dir, preview_dir, row_start):
    """Fit ONE parquet file (bounded page reader preferred, scanner fallback).

    The bounded reader is probed by opening both image-column streams
    (dictionary pages spilled to /tmp); any unsupported layout falls back
    to _process_parquet_file_scanner, which resumes correctly from the
    staged checkpoint either way."""
    n_rows = parquet_row_count(path)
    staged_path = os.path.join(staging_dir, fivek_shard_name(shard_pos))
    staged_recs = load_shard_records(staged_path)
    staged_idxs = {r["idx"] for r in staged_recs if isinstance(r.get("idx"), int)}
    skip = set(done) | staged_idxs
    if n_rows and all(i in skip for i in range(row_start, row_start + n_rows)):
        return dict(rows=n_rows, complete=True, shortcut=True,
                    idxs=set(range(row_start, row_start + n_rows)), staged_path=staged_path)
    streams = []
    try:
        s_in = _BoundedColumnValues(path, _resolve_bytes_field(path, a.in_col)).open()
        streams.append(s_in)
        s_tgt = _BoundedColumnValues(path, _resolve_bytes_field(path, a.tgt_col)).open()
        streams.append(s_tgt)
    except _UnsupportedLayout:
        for s in streams:
            s.close()
        return _process_parquet_file_scanner(path, shard_pos, a, done, staging_dir, preview_dir, row_start)
    try:
        return _process_two_pass(path, shard_pos, a, done, staging_dir, preview_dir,
                                 row_start, s_in, s_tgt, n_rows, staged_recs, skip)
    except _UnsupportedLayout:
        return _process_parquet_file_scanner(path, shard_pos, a, done, staging_dir, preview_dir, row_start)
    finally:
        for s in streams:
            s.close()


def _http_head_status(url, timeout=10):
    """Final HTTP status of a HEAD (redirects followed) via curl subprocess.
    Returns int status, or 0 on transport error."""
    import subprocess
    cmd = ["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", "-I", "-L",
           "--max-time", str(int(timeout)), url]
    if os.environ.get("HF_TOKEN"):
        cmd[2:2] = ["-H", f"Authorization: Bearer {os.environ['HF_TOKEN']}"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 5)
        return int((r.stdout or "0").strip()[-3:])
    except Exception:
        return 0


def _desc_url(desc):
    return desc.get("url") or (
        f"https://huggingface.co/datasets/{desc['repo_id']}/resolve/main/{desc['filename']}")


def preflight(a, descs, final_out):
    """Fast pre-flight gate (run_shard_driver start, BEFORE any ML weights):
    (a) Drive mount + >=3GB free when --out is on /content/drive; (b) HF_TOKEN
    present when any remote shard must be downloaded; (c) HTTP HEAD 200 for
    the FIRST and LAST remote shard URLs (catches wrong-path specs in <3s of
    network time instead of mid-run); (d) index.json resume integrity
    (parses, done_idx/parquet_rows well-typed). Any failure raises SystemExit
    with a PREFLIGHT FAIL message. Returns a small report dict."""
    final_out = str(final_out)
    if final_out.startswith("/content/drive"):
        probe = final_out
        while not os.path.exists(probe) and os.path.dirname(probe) != probe:
            probe = os.path.dirname(probe)
        if not os.path.exists(probe):
            raise SystemExit("PREFLIGHT FAIL: Drive mount not found at /content/drive — run colab drivemount first")
        import shutil
        free_gb = shutil.disk_usage(probe).free / 1e9
        if free_gb < 3.0:
            raise SystemExit(f"PREFLIGHT FAIL: only {free_gb:.2f}GB free at {final_out} (<3GB) — free space or change --out")
        print(f"PREFLIGHT drive ok: {free_gb:.1f}GB free", flush=True)
    remote = [d for d in (descs or []) if not d.get("local_path")]
    if remote:
        if not os.environ.get("HF_TOKEN"):
            raise SystemExit("PREFLIGHT FAIL: HF_TOKEN missing in worker env — launch via "
                             "training/launch_fit.sh (reads ~/.config/colab-cli/hf_token) "
                             "or export HF_TOKEN before starting python")
        for label, d in (("first", remote[0]), ("last", remote[-1])):
            url = _desc_url(d)
            status = _http_head_status(url)
            if status != 200:
                raise SystemExit(f"PREFLIGHT FAIL: {label} shard unreachable (HTTP {status}): {url}")
        print(f"PREFLIGHT HF ok: token present, first/last shard URLs reachable ({len(remote)} remote shards)", flush=True)
    idx_file = os.path.join(final_out, "index.json")
    report = {"records": 0, "parquet_rows": {}}
    if os.path.exists(idx_file):
        try:
            index = json.load(open(idx_file))
        except Exception as exc:
            raise SystemExit(f"PREFLIGHT FAIL: corrupt index.json ({type(exc).__name__}: {exc}) — inspect {idx_file}")
        done_idx = index.get("done_idx") or []
        if not all(isinstance(i, int) for i in done_idx):
            raise SystemExit("PREFLIGHT FAIL: index.json done_idx is not a list of ints")
        prow = index.get("parquet_rows") or {}
        if not all(str(k).isdigit() and isinstance(v, int) for k, v in prow.items()):
            raise SystemExit("PREFLIGHT FAIL: index.json parquet_rows malformed (expected {pos: rows})")
        report = {"records": len(done_idx), "parquet_rows": prow}
    print(f"PREFLIGHT resume ok: records={report['records']} parquet_rows={report['parquet_rows']}", flush=True)
    print("PREFLIGHT PASS", flush=True)
    return report


_GPU_STATS_TRIED = False
_GPU_STATS_VAL = ("?", "?")


def _parse_gpu_csv(text):
    """Parse 'nvidia-smi --query-gpu=temperature.gpu,clocks.sm' csv output."""
    try:
        parts = [p.strip() for p in str(text).split(",")]
        return int(float(parts[0])), int(float(parts[1]))
    except Exception:
        return ("?", "?")


def _gpu_stats():
    """(gpu_temp_C, gpu_clock_MHz) — one cheap read per shard boundary.
    pynvml if available, else a single nvidia-smi query; '?' when neither."""
    global _GPU_STATS_TRIED, _GPU_STATS_VAL
    if _GPU_STATS_TRIED:
        return _GPU_STATS_VAL
    _GPU_STATS_TRIED = True
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        _GPU_STATS_VAL = (pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU),
                          pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM))
        return _GPU_STATS_VAL
    except Exception:
        pass
    try:
        import subprocess as _sp
        r = _sp.run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm",
                     "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        _GPU_STATS_VAL = _parse_gpu_csv(r.stdout)
    except Exception:
        _GPU_STATS_VAL = ("?", "?")
    return _GPU_STATS_VAL


def _phase_timings(a):
    """Per-shard phase accumulator on the args namespace (fit_s/eye_s are
    incremented inside flush(); reset by the driver each shard)."""
    t = getattr(a, "_timings", None)
    if t is None:
        t = {"fit_s": 0.0, "eye_s": 0.0}
        try:
            a._timings = t
        except Exception:
            pass
    return t


def _telemetry_line(shard_id, records, seconds, tmp_dirs=(), phases=None):
    """One structured telemetry line per shard:
    shard=<id> records=<n> s/photo=<x> VmRSS_GB=<x> arrow_MB=<x> vram_GB=<x> tmp_GB=<x>
    dl_s=<download-blocked> dec_s=<decode+align+preview> eye_s=<batched Photo-IR>
    fit_s=<staged fit> commit_s=<Drive commit> gpu_C=<temp> gpu_MHz=<sm clock>"""
    try:
        vm = next(l.split()[1] for l in open("/proc/self/status") if l.startswith("VmRSS"))
        vm_txt = f"{int(vm) / 1e6:.2f}"   # VmRSS is in kB
    except Exception:
        vm_txt = "?"
    try:
        import pyarrow as pa
        arrow_txt = f"{pa.default_memory_pool().bytes_allocated() / 1e6:.0f}"
    except Exception:
        arrow_txt = "?"
    vram_txt = "0.00"
    if _HAVE_TORCH and torch.cuda.is_available():
        try:
            vram_txt = f"{torch.cuda.memory_reserved() / 1e9:.2f}"
        except Exception:
            pass
    tmp_bytes = 0
    for d in tmp_dirs:
        for root, _dirs, files in os.walk(str(d)):
            for fn in files:
                try:
                    tmp_bytes += os.path.getsize(os.path.join(root, fn))
                except OSError:
                    pass
    ph = phases or {}
    gc, gm = _gpu_stats()
    line = (f"TELEMETRY shard={shard_id} records={records} "
            f"s/photo={seconds / max(int(records), 1):.2f} VmRSS_GB={vm_txt} "
            f"arrow_MB={arrow_txt} vram_GB={vram_txt} tmp_GB={tmp_bytes / 1e9:.2f} "
            f"dl_s={float(ph.get('dl_s', 0)):.1f} dec_s={float(ph.get('dec_s', 0)):.1f} "
            f"eye_s={float(ph.get('eye_s', 0)):.1f} fit_s={float(ph.get('fit_s', 0)):.1f} "
            f"commit_s={float(ph.get('commit_s', 0)):.1f} gpu_C={gc} gpu_MHz={gm}")
    print(line, flush=True)
    return line


def run_shard_driver(a, descs, staging_dir):
    """Shard-prefetch driver: up to ``--prefetch_shards`` (default 1;
    downloads run ~4x faster than fitting) upcoming parquets download to
    /tmp/vyse_parquet/ in subprocesses (curl; buffers never enter worker
    RSS) while the GPU fits the current shard from /tmp/vyse_out staging;
    on completion exactly 2 files (jsonl + previews tar) are atomically
    copied to Drive and the parquet is deleted from /tmp. Bounded
    ahead-queue: at most ``prefetch_shards`` downloaded-but-unprocessed
    parquets exist (peak /tmp < ~7GB even at 2); Drive holds 0 raw
    parquets. Fully-done shards are skipped without
    download when their row count is known (index.json parquet_rows /
    manifest / --row_counts), and speculatively prefetched skippable shards
    are discarded + deleted."""
    from training.preview_store import commit_staged_shard, record_parquet_rows
    final_out, staging_dir = str(a.out), str(staging_dir)
    if not getattr(a, "skip_preflight", False):
        preflight(a, descs, final_out)
    drive_mode = os.path.abspath(staging_dir) != os.path.abspath(final_out)
    preview_dir = os.path.join(staging_dir, "previews")
    os.makedirs(preview_dir, exist_ok=True)
    os.makedirs(getattr(a, "tmp_parquet_dir", "/tmp/vyse_parquet"), exist_ok=True)
    done = done_ids(final_out)
    if drive_mode:
        done |= done_ids(staging_dir)
    index_rows = {}
    idx_file = os.path.join(final_out, "index.json")
    if os.path.exists(idx_file):
        try:
            index_rows = {int(k): int(v) for k, v in (json.load(open(idx_file)).get("parquet_rows") or {}).items()}
        except Exception:
            index_rows = {}

    def rows_known(pos, desc):
        return desc.get("rows") or index_rows.get(pos)

    def skippable(pos, desc, start):
        r = rows_known(pos, desc)
        return r is not None and all(i in done for i in range(start, start + int(r)))

    prefetch_k = max(0, int(getattr(a, "prefetch_shards", 1) or 0))
    row_start, pos = 0, 0
    dl_ex = ThreadPoolExecutor(2 if prefetch_k >= 2 else 1)   # subprocess-curl downloads per shard
    futures: dict = {}              # pos -> Future, bounded by prefetch_k ahead
    t0 = time.time()

    def _discard(p):
        fut = futures.pop(p, None)
        if fut is not None:
            try:
                os.remove(str(fut.result()))
            except Exception:
                pass

    def _ensure_ahead(from_pos, start_at_from):
        """Submit downloads for the next prefetch_k shards (bounded queue),
        skipping only shards provably done when the row-count chain from
        ``start_at_from`` is fully known."""
        nxt_start, p = start_at_from, from_pos
        submitted = 0
        while p < len(descs) and submitted < prefetch_k:
            if p in futures:
                submitted += 1; p += 1
                rk = rows_known(p - 1, descs[p - 1]) if nxt_start is not None else None
                nxt_start = nxt_start + int(rk) if (nxt_start is not None and rk) else None
                continue
            if nxt_start is not None and skippable(p, descs[p], nxt_start):
                rk = rows_known(p, descs[p]); nxt_start += int(rk); p += 1
                continue
            futures[p] = dl_ex.submit(download_shard_descriptor, descs[p], a.tmp_parquet_dir)
            submitted += 1; p += 1
            rk = rows_known(p - 1, descs[p - 1]) if nxt_start is not None else None
            nxt_start = nxt_start + int(rk) if (nxt_start is not None and rk) else None

    try:
        while pos < len(descs):
            desc = descs[pos]
            if skippable(pos, desc, row_start):
                r = int(rows_known(pos, desc))
                _discard(pos)  # prefetched speculatively: discard + delete
                print(f"parquet {pos}: skip download ({r} rows already done)", flush=True)
                row_start += r; pos += 1
                continue
            fut = futures.pop(pos, None)
            if fut is None:
                fut = dl_ex.submit(download_shard_descriptor, desc, a.tmp_parquet_dir)
            _dl_t0 = time.time()
            path = fut.result()
            dl_s = time.time() - _dl_t0
            _ensure_ahead(pos + 1, row_start + int(rows_known(pos, desc))
                          if rows_known(pos, desc) else None)
            a._timings = {"fit_s": 0.0, "eye_s": 0.0}
            shard_t0 = time.time()
            res = process_parquet_file(path, pos, a, done, staging_dir, preview_dir, row_start)
            shard_wall = time.time() - shard_t0
            _phases = dict(_phase_timings(a))
            _commit_t0 = time.time()
            done |= res["idxs"]
            if res["complete"] and res["shortcut"]:
                record_parquet_rows(final_out, pos, res["rows"])
                print(f"parquet {pos}: already done, recorded rows={res['rows']}", flush=True)
            elif res["complete"]:
                if drive_mode:
                    pvs = sorted(glob.glob(os.path.join(preview_dir, "*.jpg")))
                    commit_staged_shard(staging_dir, final_out, pos, pvs, rows=res["rows"])
                    print(f"parquet {pos}: committed fivek_shard_{pos:03d}.jsonl + "
                          f"previews_{pos:03d}.tar to Drive, parquet deleted from /tmp", flush=True)
                else:
                    record_parquet_rows(final_out, pos, res["rows"])
                    print(f"parquet {pos}: done ({res['rows']} rows, local out)", flush=True)
            else:
                print(f"parquet {pos}: PARTIAL (limit reached) — staged checkpoint kept at "
                      f"{res['staged_path']}, NOT committed; rerun resumes it", flush=True)
            if not desc.get("local_path") and getattr(a, "delete_downloaded_parquet", True):
                for p in (str(path), str(path) + ".part"):
                    try:
                        os.remove(p)
                    except OSError:
                        pass
            _phases["commit_s"] = time.time() - _commit_t0 if res["complete"] and not res["shortcut"] else 0.0
            _phases["dl_s"] = dl_s
            _phases["dec_s"] = max(0.0, shard_wall - _phases.get("fit_s", 0.0) - _phases.get("eye_s", 0.0))
            _memory_hygiene()
            _telemetry_line(pos, res["rows"] if res["shortcut"] else len(res["idxs"]),
                            time.time() - shard_t0,
                            tmp_dirs=[getattr(a, "tmp_parquet_dir", "/tmp/vyse_parquet"), staging_dir],
                            phases=_phases)
            row_start += res["rows"]
            pos += 1
            if not res["complete"]:
                break
            print(f"elapsed {(time.time() - t0) / 60:.1f} min, idx now {row_start}", flush=True)
    finally:
        for p in list(futures):     # partial-stop: delete prefetched parquets
            _discard(p)
        dl_ex.shutdown(wait=True, cancel_futures=True)
    print_summary(final_out)
    print_gate(final_out)
    if getattr(a, "export_sft", True):
        counts = export_sft(final_out, format=getattr(a, "format", "v7"),
                            v8_grid=getattr(a, "v8_grid", "4x4"))
        print(f"SFT export: {counts} -> {final_out}/dataset_train.jsonl + dataset_val.jsonl")


def _run_legacy_stream(a):
    """Pre-overhaul loop (fake smoke + HF streaming fallback): per-batch
    shards straight to --out. Kept for --fake and non-parquet HF streaming;
    the shard driver above is the production Colab path."""
    done, n_shard, buckets, dropped = done_ids(a.out), len(_shard_files(a.out)), {0: [], 1: []}, []
    _start = 0
    while _start in done:
        _start += 1
    src = fake_stream(a.fake) if a.fake else hf_stream(a)

    def prep(item):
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
        counts = export_sft(a.out, format=getattr(a, "format", "v7"),
                            v8_grid=getattr(a, "v8_grid", "4x4"))
        print(f"SFT export: {counts} -> {a.out}/dataset_train.jsonl + dataset_val.jsonl")


def run(a):
    os.makedirs(a.out, exist_ok=True)
    if getattr(a, "compact_on_start", True):
        index = compact_existing_records(a.out)
        print(f"compaction: records={index.get('records')} unique={index.get('unique_idx')} "
              f"duplicates_removed={index.get('duplicates_removed')} "
              f"contiguous_next={index.get('contiguous_next_idx')}", flush=True)
    descs = [] if a.fake else shard_descriptors(a)
    if descs:
        run_shard_driver(a, descs, staging_dir_for(a))
    else:
        _run_legacy_stream(a)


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
    max_fp = 0.0
    for k in DIMS:
        tz, fz = T[k].abs().sum(1) == 0, q[k].abs().sum(1) == 0
        fp = float(((~fz) & tz).float().sum() / tz.float().sum().clamp_min(1)); miss = float((fz & ~tz).float().sum() / (~tz).float().sum().clamp_min(1))
        err = float((q[k] - T[k]).abs()[~tz].mean()) if (~tz).any() else 0.
        max_fp = max(max_fp, fp)
        print(f"  {k:6s} false-pos {fp:4.0%}  missed {miss:4.0%}  mean|err| on true ops {err:.4f}")
    # early-stopping gate (run_05 overhaul): recovery must stay accurate
    # with zero false positives on every op group.
    gate_ok = float(st["de_q"].mean()) <= 0.55 and max_fp == 0.0
    print(f"SELFTEST GATE {'PASS' if gate_ok else 'FAIL'}: "
          f"mean fitted dE {float(st['de_q'].mean()):.2f} (<=0.55), max false-pos {max_fp:.0%} (0%)")
    if not gate_ok:
        raise SystemExit("SELFTEST GATE FAIL — do not launch the full fit; tune early_stop_tol/prune first")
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
    ap.add_argument("--batch", type=int, default=64,
                    help="fit batch per orientation bucket (64x192x288 float32 ~42MB VRAM; auto-halves on CUDA OOM)")
    ap.add_argument("--fake", type=int, default=0)
    ap.add_argument("--staging_dir", default=None,
                    help="local staging dir for shard JSONL+previews before Drive commit (default /tmp/vyse_out when --out is on Drive, else --out)")
    ap.add_argument("--tmp_parquet_dir", default="/tmp/vyse_parquet",
                    help="local SSD dir for the ONE downloaded parquet shard at a time (never Drive)")
    ap.add_argument("--shard_url", action="append", default=None,
                    help="repeatable/comma-separated parquet URL(s); downloaded 1 at a time to --tmp_parquet_dir, deleted after commit")
    ap.add_argument("--shard_manifest", default=None,
                    help="JSON list of {url|repo_id+filename, rows?} shard descriptors, processed in order")
    ap.add_argument("--fivek_spec", default="",
                    help="e.g. 'c/train:0:44,c/test:0:13,c/validation:0:7' — HF parquet shards in order")
    ap.add_argument("--fivek_c_train", type=int, default=0,
                    help="shorthand: first N shards of c/train-000xx-of-00044")
    ap.add_argument("--row_counts", default="",
                    help="comma-separated parquet row counts aligned with the shard list (enables download-free skip of done shards)")
    ap.add_argument("--prefetch_shards", type=int, default=1,
                    help="parquet shards to download ahead of the GPU (default 1: downloads run ~4x faster than fitting; 2 workers at >=2, peak /tmp <~7GB)")
    ap.add_argument("--keep-parquet", dest="delete_downloaded_parquet", action="store_false",
                    help="do not delete downloaded parquets from /tmp after commit (default: delete; local --parquet_path files are never deleted)")
    ap.add_argument("--no-preflight", dest="skip_preflight", action="store_true",
                    help="skip startup preflight (Drive space / HF_TOKEN / shard HEAD / index integrity)")
    ap.add_argument("--no-compact", dest="compact_on_start", action="store_false",
                    help="skip startup compaction/indexing of existing --out shards")
    ap.add_argument("--eye_batch_size", type=int, default=16,
                    help="SegFormer/Depth sub-batch for batched Photo-IR on CUDA fp16")
    ap.add_argument("--early_stop_tol", type=float, default=EARLY_STOP_TOL,
                    help="stop an Adam stage when mean dE improves < tol over 10 steps (default 0.001, min 30 steps)")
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
    ap.add_argument("--format", choices=["v7", "v8"], default="v7",
                    help="SFT export format (v8: compact header + bare ops JSON; v7 preserved for LoRA 2)")
    ap.add_argument("--v8-grid", choices=["4x4", "12x12"], default="4x4")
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
