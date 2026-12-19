"""Photometric bake-off: can frozen ViT / MobileNetV3 features predict
residual colour edits under a DIRECT differentiable render loss?

Both models predict a residual delta over the 5-fold OOF Vyse-Prior
(HistGB) vector for 15 core global params. The head's final layer is
zero-initialized, so at init every model reproduces the prior exactly
(HistGB ~7.41 mean dE on val). Training renders predictions through the
differentiable mirror (fit_fivek_v2.render) at 192x128 against the real
Expert-C _tgt preview: loss = mean Oklab dE x100 + 0.02 * L1(residual),
with 20% prior dropout (residual zeroed per-sample) so models cannot
ignore the image. No fitted-label regression anywhere -> the
shadows=-0.300 fitter rail cannot corrupt gradients.

Final evaluation renders predicted ops through the real vyse_engine on
425 val previews (same metric as scripts/audit_v9_prep.py) and writes
<data_dir>/photometric_bakeoff.json.

Usage (Colab T4):
  python training/photometric_bakeoff.py --data-dir <.../data> --workdir /tmp/bakeoff
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

# 15-param layout (ph-native): ev, wb_a, wb_b, contrast, shadows, highlights,
# matte, sat(all.s), sh_a, sh_b, hi_a, hi_b, mid_a, mid_b, vig
PARAM15 = ["ev", "wb_a", "wb_b", "contrast", "shadows", "highlights", "matte",
           "sat", "sh_a", "sh_b", "hi_a", "hi_b", "mid_a", "mid_b", "vig"]
# per-param residual scale (phys units at tanh(raw)=1)
SCALES15 = np.array([1.5, 0.15, 0.15, 0.3, 0.15, 0.15, 0.04, 0.5,
                     0.04, 0.04, 0.04, 0.04, 0.04, 0.04, 0.5], dtype=np.float64)
BOUNDS15 = [(-3, 3), (-0.3, 0.3), (-0.3, 0.3), (-0.6, 0.6), (-0.3, 0.3), (-0.3, 0.3),
            (0.0, 0.08), (-1, 1), (-0.08, 0.08), (-0.08, 0.08), (-0.08, 0.08), (-0.08, 0.08),
            (-0.08, 0.08), (-0.08, 0.08), (-3, 1)]


def apply_residual_np(prior: np.ndarray, raw: np.ndarray) -> np.ndarray:
    """NumPy mirror of the torch residual parameterization (for tests)."""
    return prior + SCALES15 * np.tanh(raw)


def _pt_to_ab(pt):
    if not pt:
        return 0.0, 0.0
    c, h = float(pt.get("c", 0.0)), math.radians(float(pt.get("h", 0.0)))
    return c * math.cos(h), c * math.sin(h)


def prior15_from_ops(ops) -> np.ndarray:
    """Schema ops (dicts) -> 15-param physical vector (mirror ph layout)."""
    v = np.zeros(15)
    for o in ops or []:
        k = o.get("op")
        if k == "exposure":
            v[0] = float(o.get("ev", 0.0))
        elif k == "oklab_wb":
            v[1], v[2] = float(o.get("delta_a", 0.0)), float(o.get("delta_b", 0.0))
        elif k == "tone_curve":
            v[3] = float(o.get("contrast", 0.0)); v[4] = float(o.get("shadows", 0.0))
            v[5] = float(o.get("highlights", 0.0)); v[6] = float(o.get("matte", 0.0))
        elif k == "hsl_shift":
            b = next((b for b in (o.get("bands") or []) if b.get("band") == "all"), None)
            if b:
                v[7] = float(b.get("s", 0.0))
        elif k == "grade":
            v[8], v[9] = _pt_to_ab(o.get("sh"))
            v[10], v[11] = _pt_to_ab(o.get("hi"))
            v[12], v[13] = _pt_to_ab(o.get("mid"))
        elif k == "vignette":
            v[14] = float(o.get("ev", 0.0))
    return v


def _ab_to_pt(a, b):
    return {"h": round(math.degrees(math.atan2(b, a)) % 360.0, 1),
            "c": round(min(0.08, math.hypot(a, b)), 3)}


def param15_to_ops(vec) -> list[dict]:
    """Physical 15-vector -> schema ops (clipped to schema bounds)."""
    from vyse_mind.schema import EditOp, ops_to_v8
    v = np.clip(np.asarray(vec, float), [b[0] for b in BOUNDS15], [b[1] for b in BOUNDS15])
    plan = [
        {"op": "exposure", "ev": float(v[0])},
        {"op": "oklab_wb", "delta_a": float(v[1]), "delta_b": float(v[2])},
        {"op": "tone_curve", "contrast": float(v[3]), "shadows": float(v[4]),
         "highlights": float(v[5]), "matte": float(v[6])},
        {"op": "hsl_shift", "bands": [{"band": "all", "h": 0.0, "s": float(v[7]), "l": 0.0}]},
        {"op": "grade", "sh": _ab_to_pt(v[8], v[9]), "hi": _ab_to_pt(v[10], v[11]),
         "mid": _ab_to_pt(v[12], v[13]), "bal": 0.0},
        {"op": "vignette", "ev": float(v[14])},
    ]
    valid = []
    for d in plan:
        try:
            valid.append(EditOp(**d).model_dump(by_alias=True, exclude_none=True))
        except Exception:
            pass
    return ops_to_v8(valid)


# --------------------------------------------------------------------------- #
# Torch training (T4). Kept in one function; data prep shared by both models.
# --------------------------------------------------------------------------- #
def _ph_from_phys(phys):
    import torch
    return {
        "ev": phys[:, 0:1], "wb": phys[:, 1:3], "tone": phys[:, 3:7],
        "sat": phys[:, 7:8], "bands": torch.zeros(phys.shape[0], 24, device=phys.device),
        "grade": phys[:, 8:12], "grade_mid": phys[:, 12:14],
        "bal": torch.zeros(phys.shape[0], 1, device=phys.device), "vig": phys[:, 14:15],
    }


def _load_all(data_dir: Path):
    from training.preview_store import load_preview_bytes, load_preview_linear
    from vyse_eye.image_io import downscale_area
    from PIL import Image
    import io

    def load_rows(name):
        return [json.loads(l) for l in (data_dir / name).read_text().splitlines() if l.strip()]
    train = load_rows("dataset_train_v8.jsonl")
    val = load_rows("dataset_val_v8.jsonl")
    prior = {}
    for l in (data_dir / "prior_oof.jsonl").read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            prior[(r["split"], r["image"])] = prior15_from_ops(r["ops"])
    out = []
    for split, rows in (("train", train), ("val", val)):
        for r in rows:
            img = r.get("image")
            lin_in = load_preview_linear(str(data_dir), img)
            if lin_in is None:
                continue
            tgt = None
            from training.eval_gate import load_target_linear
            tgt = load_target_linear(str(data_dir), img)
            raw = load_preview_bytes(str(data_dir), img)
            with Image.open(io.BytesIO(raw)) as im:
                pil = im.convert("RGB").copy()
            def _fit192(a):
                import cv2
                return cv2.resize(np.asarray(a, np.float32), (192, 128), interpolation=cv2.INTER_AREA)
            # store SMALL uint8 image (384x256 max) + fp16 linear: full PILs
            # x4,172 blew RSS past 5GB during load (abort threshold 9GB)
            _w, _h = pil.size
            pil_small = pil.resize((384, 256) if _w >= _h else (256, 384))
            out.append({
                "image": img, "split": split,
                "prior": prior.get((split, img), np.zeros(15)),
                "telemetry": None,  # filled by caller (needs messages)
                "messages": r["messages"],
                "lin_in": _fit192(lin_in).astype(np.float16),
                "lin_tgt": _fit192(tgt).astype(np.float16) if tgt is not None else None,
                "img_u8": np.asarray(pil_small),
            })
    return out


def _render_loss(phys, lin_in, lin_tgt, vig_r):
    from training.fit_fivek_v2 import render, lin2ok, de
    pred = render(lin_in, _ph_from_phys(phys), vig_r)
    return de(pred, lin2ok(lin_tgt)).mean()


def _eval425(records_val, phys_pred, data_dir: str):
    """Real-engine eval vs _tgt on 425 val (ladder-identical metric)."""
    from training.eval_gate import load_target_linear, mean_oklab_dist
    from training.preview_store import load_preview_linear
    from vyse_critic.physics import analyze_images
    from vyse_engine.renderer import apply_ops
    from vyse_eye.image_io import downscale_area
    dists, cleans, expl = [], [], []
    for r, phys in zip(records_val, phys_pred):
        before = load_preview_linear(data_dir, r["image"])
        if before is None:
            continue
        before = downscale_area(np.asarray(before, np.float32), 256)
        tgt = load_target_linear(data_dir, r["image"])
        tgt = downscale_area(np.asarray(tgt, np.float32), 256) if tgt is not None else before
        rend = apply_ops(before, param15_to_ops(phys))
        d = mean_oklab_dist(rend, tgt) * 100.0
        d0 = mean_oklab_dist(before, tgt) * 100.0
        dists.append(d)
        expl.append(1.0 - d / d0 if d0 > 1e-9 else 0.0)
        try:
            cleans.append(bool(analyze_images(before, rend).clean))
        except Exception:
            cleans.append(False)
    dists = np.asarray(dists)
    return {"mean_dE": round(float(dists.mean()), 4) if len(dists) else None,
            "median_dE": round(float(np.median(dists)), 4) if len(dists) else None,
            "explained_p50": round(float(np.median(expl)), 4) if expl else None,
            "critic_clean_pct": round(100.0 * float(np.mean(cleans)), 2) if cleans else None,
            "dists": [round(float(x), 3) for x in dists]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--workdir", default="/tmp/bakeoff")
    ap.add_argument("--vit-epochs", type=int, default=30)
    ap.add_argument("--mn-epochs", type=int, default=15)
    ap.add_argument("--skip-vit", action="store_true")
    ap.add_argument("--skip-mobilenet", action="store_true")
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    from training.fit_fivek_v2 import render, lin2ok, de, vig_profile
    from training.eval_baselines import numeric_features

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir = Path(args.data_dir)
    work = Path(args.workdir); work.mkdir(parents=True, exist_ok=True)
    recs = _load_all(data_dir)
    train_recs = [r for r in recs if r["split"] == "train"]
    val_recs = [r for r in recs if r["split"] == "val" and r["lin_tgt"] is not None]
    for r in recs:
        r["telemetry"] = numeric_features(r["messages"][1]["content"])
    print(f"loaded train={len(train_recs)} val={len(val_recs)} dev={dev}", flush=True)

    scales = torch.tensor(SCALES15, dtype=torch.float32, device=dev)
    vig_r = vig_profile(128, 192).to(dev)  # 192x128 renders: H=128,W=192

    def lin_stack(rows, key):
        return torch.stack([torch.tensor(r[key], dtype=torch.float32) for r in rows]).to(dev)

    def train_loop(model, get_delta, rows, epochs, bs, lr, tag):
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        lin_in_all = lin_stack(rows, "lin_in"); lin_tgt_all = lin_stack(rows, "lin_tgt")
        prior_all = torch.tensor(np.array([r["prior"] for r in rows]), dtype=torch.float32, device=dev)
        n = len(rows)
        for ep in range(epochs):
            perm = torch.randperm(n, device=dev)
            tot = 0.0
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                raw = get_delta(model, idx, rows)
                delta = scales * torch.tanh(raw)
                keep = (torch.rand(len(idx), 1, device=dev) > 0.20).float()  # prior dropout
                phys = prior_all[idx] + delta * keep
                loss = _render_loss_from_phys(phys, lin_in_all[idx], lin_tgt_all[idx], vig_r, de, lin2ok, render)
                loss = loss + 0.02 * torch.mean(torch.abs(torch.tanh(raw)))
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot += float(loss.detach())
            print(f"{tag} epoch {ep+1}/{epochs} loss={tot/max(1,n//bs):.4f}", flush=True)
        return model

    def _render_loss_from_phys(phys, lin_in, lin_tgt, vig, de_fn, lin2ok_fn, render_fn):
        pred = render_fn(lin_in, _ph_from_phys(phys), vig)
        return de_fn(pred, lin2ok_fn(lin_tgt)).mean()

    results = {}

    # ---- Model 1: frozen Qwen3-VL ViT features + MLP ----
    if not args.skip_vit:
        feats_path = work / "qwen3vl_vit_feats.pt"
        if feats_path.exists():
            cache = torch.load(feats_path, map_location="cpu", weights_only=True)
            feat_map = cache["feats"]
        else:
            from transformers import AutoProcessor
            proc = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-2B-Instruct")
            vl = None
            for cls_name in ("AutoModelForImageTextToText", "Qwen3VLForConditionalGeneration", "AutoModel"):
                try:
                    import transformers as _tf
                    cls = getattr(_tf, cls_name)
                    vl = cls.from_pretrained("Qwen/Qwen3-VL-2B-Instruct",
                                             torch_dtype=torch.float16, device_map="auto").eval()
                    print(f"VL loaded via {cls_name}", flush=True)
                    break
                except Exception as exc:
                    print(f"{cls_name} failed: {type(exc).__name__}: {exc}", flush=True)
            if vl is None:
                raise RuntimeError("could not load Qwen3-VL-2B with any AutoModel class")
            vision = None
            for cand in (getattr(getattr(vl, "model", None), "visual", None),
                         getattr(vl, "visual", None)):
                if cand is not None:
                    vision = cand; break
            if vision is None and hasattr(vl, "get_vision_tower"):
                vision = vl.get_vision_tower()
            if vision is None:
                raise RuntimeError("Qwen3-VL vision tower not found on model")
            feat_map = {}
            with torch.no_grad():
                for s in range(0, len(recs), 16):
                    chunk = recs[s:s + 16]
                    pilims = []
                    for r in chunk:
                        from PIL import Image as _PILImage
                        pilims.append(_PILImage.fromarray(r["img_u8"]))
                    inp = proc.image_processor(images=pilims, return_tensors="pt")
                    pv = inp["pixel_values"].to(dev)
                    thw = inp["image_grid_thw"].to(dev)
                    merge = int(getattr(proc.image_processor, "merge_size", 2))
                    vt = vision(pixel_values=pv, grid_thw=thw)
                    vt = vt[0] if isinstance(vt, (tuple, list)) else vt
                    off = 0
                    for r, g in zip(chunk, thw.tolist()):
                        t_, gh, gw = g
                        cnt = t_ * gh * gw // (merge * merge)
                        toks = vt[off:off + cnt].float(); off += cnt
                        pooled = torch.cat([toks.mean(0), toks.std(0), toks.amax(0)]).cpu()
                        feat_map[(r["split"], r["image"])] = pooled
                    if s % 1600 == 0:
                        print(f"vit feats {s}/{len(recs)}", flush=True)
            torch.save({"feats": feat_map}, feats_path)
            del vl
            torch.cuda.empty_cache()
        dim = next(iter(feat_map.values())).shape[0]
        print(f"vit pooled dim={dim}", flush=True)

        class VITMLP(nn.Module):
            def __init__(self, in_dim):
                super().__init__()
                self.net = nn.Sequential(nn.Linear(in_dim, 256), nn.GELU(),
                                         nn.Linear(256, 256), nn.GELU())
                self.out = nn.Linear(256, 15)
                nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

            def forward(self, feats, tele, prior):
                x = torch.cat([feats, tele, prior], dim=-1)
                return self.out(self.net(x))

        def vit_feats(rows):
            return torch.stack([feat_map[(r["split"], r["image"])] for r in rows]).to(dev)

        mlp = VITMLP(dim + 26 + 15).to(dev)
        feat_cache = {id(r): None for r in train_recs}
        train_feats = vit_feats(train_recs)
        tele_all = {r["image"] + r["split"]: torch.tensor(r["telemetry"], dtype=torch.float32, device=dev)
                    for r in recs}

        def get_delta_vit(model, idx, rows):
            f = train_feats[idx]
            t = torch.stack([tele_all[rows[i]["image"] + rows[i]["split"]] for i in idx.tolist()])
            p = torch.tensor(np.array([rows[i]["prior"] for i in idx.tolist()]), dtype=torch.float32, device=dev)
            return model(f, t, p)

        mlp = train_loop(mlp, get_delta_vit, train_recs, args.vit_epochs, 32, 1e-3, "vit-mlp")
        mlp.eval()
        with torch.no_grad():
            vf = vit_feats(val_recs)
            vt = torch.stack([tele_all[r["image"] + r["split"]] for r in val_recs])
            vp = torch.tensor(np.array([r["prior"] for r in val_recs]), dtype=torch.float32, device=dev)
            raw = mlp(vf, vt, vp)
            phys_val = vp + scales * torch.tanh(raw)
        results["vit_mlp"] = {"phys15": phys_val.cpu().numpy()}

    # ---- Model 2: MobileNetV3-Small end-to-end ----
    if not args.skip_mobilenet:
        import torchvision
        from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
        mn = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT).to(dev)
        mn.classifier = nn.Identity()

        class MNHead(nn.Module):
            def __init__(self, backbone):
                super().__init__()
                self.backbone = backbone
                self.head = nn.Sequential(nn.Linear(576 + 26 + 15, 128), nn.GELU())
                self.out = nn.Linear(128, 15)
                nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

            def forward(self, x, tele, prior):
                f = self.backbone(x)
                if isinstance(f, (tuple, list)):
                    f = f[0]
                f = torch.flatten(f, 1)
                return self.out(self.head(torch.cat([f, tele, prior], dim=-1)))

        def mn_input(rows_slice):
            from PIL import Image as _PILImage
            imgs = []
            for r in rows_slice:
                im = _PILImage.fromarray(r["img_u8"]).resize((256, 256))
                arr = np.asarray(im, dtype=np.float32) / 255.0
                arr = (arr - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
                imgs.append(torch.tensor(arr.transpose(2, 0, 1)))
            return torch.stack(imgs).to(dev)

        # monkey-patch train_loop's delta getter to use image batches: simpler inline loop
        head = MNHead(mn).to(dev)
        opt = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-4)
        lin_in_all = lin_stack(train_recs, "lin_in"); lin_tgt_all = lin_stack(train_recs, "lin_tgt")
        prior_all = torch.tensor(np.array([r["prior"] for r in train_recs]), dtype=torch.float32, device=dev)
        tele_all_t = torch.tensor(np.array([r["telemetry"] for r in train_recs]), dtype=torch.float32, device=dev)
        n = len(train_recs); bs = 16
        for ep in range(args.mn_epochs):
            perm = torch.randperm(n).tolist()
            tot = 0.0
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                rows_slice = [train_recs[j] for j in idx]
                x = mn_input(rows_slice)
                idx_t = torch.tensor(idx, device=dev)
                raw = head(x, tele_all_t[idx_t], prior_all[idx_t])
                delta = scales * torch.tanh(raw)
                keep = (torch.rand(len(idx), 1, device=dev) > 0.20).float()
                phys = prior_all[idx_t] + delta * keep
                loss = _render_loss_from_phys(phys, lin_in_all[idx_t], lin_tgt_all[idx_t], vig_r, de, lin2ok, render)
                loss = loss + 0.02 * torch.mean(torch.abs(torch.tanh(raw)))
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step(); tot += float(loss.detach())
            print(f"mobilenet epoch {ep+1}/{args.mn_epochs} loss={tot/max(1,n//bs):.4f}", flush=True)
        head.eval()
        preds_phys = []
        with torch.no_grad():
            for s in range(0, len(val_recs), 16):
                chunk = val_recs[s:s + 16]
                x = mn_input(chunk)
                t = torch.tensor(np.array([r["telemetry"] for r in chunk]), dtype=torch.float32, device=dev)
                p = torch.tensor(np.array([r["prior"] for r in chunk]), dtype=torch.float32, device=dev)
                raw = head(x, t, p)
                preds_phys.append((p + scales * torch.tanh(raw)).cpu().numpy())
        results["mobilenet"] = {"phys15": np.concatenate(preds_phys)}

    # ---- unified eval on 425 ----------
    def harm_buckets(cand, base):
        cand = np.asarray(cand, float); base = np.asarray(base, float)
        res = {"overall_pct_worse": round(100.0 * float(np.mean(cand > base)), 2)}
        for lo, hi in [(0, 6), (6, 9), (9, 12), (12, float("inf"))]:
            m = (base >= lo) & (base < hi)
            label = f"{lo:g}-{hi:g}" if hi != float("inf") else f"{lo:g}+"
            res[label] = round(100.0 * float(np.mean(cand[m] > base[m])), 2) if m.sum() else None
        return res

    out = {}
    prior_phys = np.array([r["prior"] for r in val_recs])
    ident_ev = _eval425(val_recs, np.zeros_like(prior_phys), str(data_dir))
    ident_dists = np.array(ident_ev.pop("dists"))
    out["identity"] = ident_ev
    hist_ev = _eval425(val_recs, prior_phys, str(data_dir))
    d_prior = np.array(hist_ev["dists"])
    hist_ev["harm_vs_identity"] = harm_buckets(d_prior, ident_dists)
    hist_ev.pop("dists", None)
    out["histgb_prior"] = hist_ev
    for name, res in results.items():
        phys = res["phys15"]
        ev = _eval425(val_recs, phys, str(data_dir))
        d_model = np.array(ev.pop("dists"))
        delta = np.abs(phys - prior_phys).max(axis=1)
        override = delta > 0.01
        ev["override_rate"] = round(float(override.mean()), 4)
        ev["override_win_rate"] = round(float(np.mean(d_model[override] < d_prior[override])), 4) if override.any() else None
        ev["harm_vs_identity"] = harm_buckets(d_model, ident_dists)
        ev["shadows_mean"] = round(float(np.mean(phys[:, 4])), 4)
        ev["pct_shadows_at_bound"] = round(100.0 * float(np.mean(np.abs(phys[:, 4] + 0.3) < 1e-6)), 2)
        out[name] = ev
    (data_dir / "photometric_bakeoff.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str), flush=True)
    print(f"saved -> {data_dir / 'photometric_bakeoff.json'}", flush=True)


if __name__ == "__main__":
    main()
