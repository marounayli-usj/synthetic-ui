"""Training. Stage 1 trains the dense heads; stage 2 trains the verifier on a
frozen detector. Both run on CPU (slowly) or any single GPU. No mosaic, no
anchor tuning, no matching - plain losses on infinite synthetic data.

Recipe (out/analysis/design_recipe.md): AdamW with weight decay excluding
biases/norm scales; linear warmup then cosine decay (stage 1: 250 steps,
2e-3 -> 4e-5; stage 2: 100 steps, 1e-3 -> 1e-5); ``--schedule flat`` falls
back to the original constant lr. Stage 2 mines ROIs from BOTH the synthetic
sampler and the live decode on predicted maps (hard negatives = real
frankenboxes/bands), uses predicted-map side scores by default, class-caps
positives and weights the CE by inverse-sqrt class frequency. Its default
objective is IoU regression (obj head = quality estimator + box-refinement
deltas, iteration 5); ``--objective binary`` restores the legacy TP@.5
target.

  python -m guidet.train --steps 3000 --batch 8 --width 1024 --height 640
  python -m guidet.train --stage verifier --ckpt runs/dense.pt --steps 1500
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from .data import make_loader
from .labels import make_targets
from .losses import total_loss
from .model import DEFAULT_ARCH, TinyGUIDetector
from .synth import CLASSES, gen_screen
from .verifier import (BAND_OBJ, VerifierV2, class_weights, geo_features,
                       label_decode_rois, load_verifier_state, mine_rois,
                       refine_target, verifier_loss, verifier_loss_iou)

VAL_SEED = 123_456

# per-stage schedule defaults (design_recipe.md §3); --lr/--warmup/
# --min-lr-frac override
STAGE_DEFAULTS = dict(dense=dict(lr=2e-3, warmup=250, min_lr_frac=0.02),
                      verifier=dict(lr=1e-3, warmup=100, min_lr_frac=0.01))


def stage_cfg(args, stage: str):
    d = STAGE_DEFAULTS[stage]
    return (args.lr if args.lr is not None else d["lr"],
            args.warmup if args.warmup is not None else d["warmup"],
            args.min_lr_frac if args.min_lr_frac is not None
            else d["min_lr_frac"])


def lr_at(step: int, total: int, peak: float, warmup: int, min_frac: float,
          schedule: str) -> float:
    if schedule == "flat":
        return peak
    if step <= warmup:
        return peak * step / max(1, warmup)
    t = (step - warmup) / max(1, total - warmup)
    return peak * (min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * t)))


def set_lr(opt, lr: float) -> None:
    for g in opt.param_groups:
        g["lr"] = lr


def param_groups(model, wd: float = 1e-4):
    """Weight decay excluding biases and norm scales (1-D params)."""
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim > 1]
    rest = [p for p in model.parameters() if p.requires_grad and p.ndim <= 1]
    return [dict(params=decay, weight_decay=wd),
            dict(params=rest, weight_decay=0.0)]


def _cycle(loader):
    """Re-iterate a finite DataLoader forever (step-based training loop)."""
    while True:
        yield from loader


def _save_ckpt(path: Path, **state) -> None:
    """Atomic save: a preemption mid-write must never corrupt the file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def _load_resume(path: Path, dev, what: str):
    """Checkpoint dict for --resume, or None to start fresh.

    Restores weights, optimizer state and the step counter. The DATA stream
    is not rewound: synthetic data is unseen-per-batch anyway (and the
    verifier stage re-derives its per-step screens from the step index, so
    stage 2 resumes on the exact same data)."""
    if not path.exists():
        print(f"--resume: no checkpoint at {path}, starting from scratch")
        return None
    ck = torch.load(path, map_location=dev)
    if "step" not in ck or "opt" not in ck:
        raise SystemExit(f"--resume: {path} is a final/legacy checkpoint "
                         f"without optimizer state; cannot resume {what}")
    print(f"--resume: continuing {what} from step {ck['step']} ({path})")
    return ck


def device_auto(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_progress(model: TinyGUIDetector, width: int, height: int,
                  out_dir: Path, step: int, device) -> None:
    from .viz import maps_panel
    img, _, _ = gen_screen(width, height, seed=VAL_SEED)
    x = torch.from_numpy(np.asarray(img, np.float32).transpose(2, 0, 1)
                         / 255.0)[None].to(device)
    model.eval()
    maps, _ = model.predict_maps(x)
    model.train()
    out_dir.mkdir(parents=True, exist_ok=True)
    maps_panel(maps).save(out_dir / f"progress_{step:06d}.png")


def train_dense(args) -> Path:
    dev = device_auto(args.device)
    model = TinyGUIDetector(args.arch).to(dev)
    print(f"detector params: {model.num_params:,} ({model.arch})  device: {dev}")
    peak, warmup, min_frac = stage_cfg(args, "dense")
    opt = torch.optim.AdamW(param_groups(model, 1e-4), lr=peak)
    if args.data_dir:  # fixed on-disk dataset (fair-comparison runs)
        from .data import make_folder_loader
        loader = _cycle(make_folder_loader(args.data_dir, "train", args.batch,
                                           workers=args.workers))
    else:  # infinite on-the-fly stream (default)
        loader = make_loader(args.width, args.height, args.batch,
                             workers=args.workers, seed=args.seed,
                             vary=not args.fixed_res,
                             nuisance=not args.no_nuisance)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    start = 0
    if getattr(args, "init", None):  # warm-start weights only (fine-tuning)
        ick = torch.load(args.init, map_location=dev)
        model.load_state_dict(ick["model"])
        print(f"--init: warm-started detector weights from {args.init} "
              f"(fresh optimizer, step 0)")
    if args.resume:
        ck = _load_resume(out, dev, "dense")
        if ck:
            if ck.get("arch", model.arch) != model.arch:
                raise SystemExit(f"--resume: checkpoint arch "
                                 f"{ck.get('arch')!r} != --arch {model.arch!r}")
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            start = ck["step"]
            if start >= args.steps:
                print(f"already at step {start} >= --steps {args.steps}")
                return out
    t0 = time.time()
    model.train()
    # --accum N: N micro-batches per optimizer step (same effective batch,
    # same lr, same FLOPs - design_recipe.md §3's 8GB-VRAM fallback for the
    # headline width: --batch 4 --accum 2)
    accum = max(1, args.accum)
    step = start
    micro = 0
    opt.zero_grad(set_to_none=True)
    for x, tgt in loader:
        if micro == 0:
            step += 1
            lr = lr_at(step, args.steps, peak, warmup, min_frac, args.schedule)
            set_lr(opt, lr)
        x = x.to(dev)
        tgt = {k: v.to(dev) for k, v in tgt.items()}
        parts = total_loss(model(x), tgt)
        (parts["total"] / accum).backward()
        micro += 1
        if micro < accum:
            continue
        micro = 0
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % args.log_every == 0 or step == start + 1:
            msg = " ".join(f"{k}={v.item():.3f}" for k, v in parts.items())
            print(f"[{step}/{args.steps}] {msg} lr={lr:.2e} "
                  f"({(time.time() - t0) / (step - start):.2f}s/step)")
        if args.viz_every and step % args.viz_every == 0:
            save_progress(model, args.width, args.height,
                          Path("out/progress"), step, dev)
        if step % args.ckpt_every == 0 and step < args.steps:
            _save_ckpt(out, model=model.state_dict(), opt=opt.state_dict(),
                       step=step, arch=model.arch)
        if step >= args.steps:
            break
    _save_ckpt(out, model=model.state_dict(), opt=opt.state_dict(),
               step=args.steps, arch=model.arch)
    print(f"saved {out}")
    return out


def train_verifier(args) -> Path:
    dev = device_auto(args.device)
    ck = torch.load(args.ckpt, map_location=dev)
    arch = ck.get("arch", DEFAULT_ARCH)
    model = TinyGUIDetector(arch).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    ver_cfg = {}
    if args.ver_r or args.ver_hidden:
        ver_cfg = dict(r=args.ver_r, hidden=args.ver_hidden)
        ver_cfg = {k: v for k, v in ver_cfg.items() if v}
    ver = VerifierV2(arch, objective=args.objective, **ver_cfg).to(dev)
    print(f"verifier params: {ver.num_params:,} (cfg {ver_cfg or 'arch default'}"
          f", objective {args.objective})")
    peak, warmup, min_frac = stage_cfg(args, "verifier")
    opt = torch.optim.AdamW(param_groups(ver, 1e-4), lr=peak)
    decode_cfg = {}
    if args.thresholds:
        from .grouping import load_decode_config
        decode_cfg = load_decode_config(args.thresholds)
        print(f"decode thresholds: {decode_cfg} ({args.thresholds})")
    out = Path(args.out_verifier)
    import random as _random

    from .data import SCALES
    from .grouping import detect_from_maps, integrals, side_scores
    ds = None
    if args.data_dir:  # same fixed on-disk dataset as stage 1
        from .data import FolderScreens
        ds = FolderScreens(args.data_dir, "train")
        order_rng = _random.Random(f"{args.seed}/verifier-order")
    cfg_rng = _random.Random(f"{args.seed}/verifier-cfg")
    start = 0
    if args.resume:
        ck = _load_resume(out, dev, "verifier")
        if ck:
            ck_obj = ck.get("objective", "binary")
            if ck_obj != args.objective:
                raise SystemExit(f"--resume: checkpoint objective {ck_obj!r} "
                                 f"!= --objective {args.objective!r}")
            if not any(k.startswith("refine.") for k in ck["model"]):
                raise SystemExit("--resume: pre-refinement-head checkpoint; "
                                 "its optimizer state cannot drive the new "
                                 "head - restart stage 2 (inference on such "
                                 "checkpoints still works)")
            load_verifier_state(ver, ck["model"])
            opt.load_state_dict(ck["opt"])
            start = ck["step"]
            if start >= args.steps:
                print(f"already at step {start} >= --steps {args.steps}")
                return out
            # fast-forward the sequential rng streams so resumed steps see
            # exactly the screens they would have seen in one unbroken run
            for _ in range(start):
                if ds is not None:
                    order_rng.randrange(len(ds))
                else:
                    cfg_rng.choices([s for s, _ in SCALES],
                                    [p for _, p in SCALES])
    out.parent.mkdir(parents=True, exist_ok=True)
    cls_counts = np.zeros(len(CLASSES), np.float64)
    if args.resume and start and "cls_counts" in (ck or {}):
        cls_counts = np.asarray(ck["cls_counts"], np.float64)
    # realized FLOPs-ledger term: the S2 cost is screens x (det fwd +
    # ROIs x verifier fwd x 3), so the MEAN trained-ROI count must be an
    # output of the run, not an estimate - logged each step and persisted
    # in the checkpoint (stored in the checkpoint)
    roi_n, roi_sum = 0, 0.0
    if args.resume and start and "roi_screens" in (ck or {}):
        roi_n = int(ck["roi_screens"])
        roi_sum = float(ck.get("roi_mean", 0.0)) * roi_n
    mine_rng = _random.Random(f"{args.seed}/verifier-mine/{start}")
    s = model.STRIDE
    for step in range(start + 1, args.steps + 1):
        if ds is not None:
            img, gt = ds.raw(order_rng.randrange(len(ds)))
            W, H = img.size
        else:
            # match the stage-1 input distribution: same DPI/nuisance sampling
            sc = cfg_rng.choices([s_ for s_, _ in SCALES],
                                 [p for _, p in SCALES])[0]
            sd = _random.Random(f"{args.seed}/verifier/{step}").getrandbits(63)
            img, gt, _ = gen_screen(args.width, args.height, seed=sd,
                                    scale=1.0 if args.fixed_res else sc,
                                    nuisance=not args.no_nuisance)
            W, H = args.width, args.height
        x = torch.from_numpy(np.asarray(img, np.float32).transpose(2, 0, 1)
                             / 255.0)[None].to(dev)
        with torch.no_grad():
            mout = model(x)
            sg = torch.sigmoid(mout["logits"])
            stack = torch.cat([mout["feat"], sg], dim=1)[0]
        p = sg[0].cpu().numpy()
        pred_maps = dict(tl=p[0], br=p[1], eh=p[2], ev=p[3], m=p[4], mx=p[5],
                         off=mout["off"][0].cpu().numpy(),
                         bex=mout["bex"][0].cpu().numpy())
        if args.sides == "pred":
            # side scores from the SAME forward the verifier crops come from
            # (no train/test mismatch; the GT-maps shortcut is gone)
            Sh, Sv = integrals(pred_maps["eh"], pred_maps["ev"])
            gh, gw = pred_maps["eh"].shape
        else:
            t = make_targets(gt, W, H)
            Sh, Sv = integrals(t["eh"], t["ev"])
            gh, gw = t["eh"].shape

        boxes, obj_t, cls_t, sides_t, iou_t, gtb_t = [], [], [], [], [], []
        if args.mine in ("synthetic", "both"):
            # synthetic floor: jittered-GT positives (class-capped) +
            # frankenboxes + random off-element boxes
            nf, nr = (8, 8) if args.mine == "both" else (24, 16)
            b, o, c, q, g = mine_rois(gt, W, H, n_franken=nf, n_random=nr,
                                      per_class_cap=6, max_pos=32)
            boxes += b
            obj_t += o.tolist()
            cls_t += c.tolist()
            sides_t += [None] * len(b)
            iou_t += q.tolist()
            gtb_t += g
        if args.mine in ("live", "both"):
            # hard negatives + quantized positives from the actual decode on
            # the predicted maps (the candidate distribution infer.py judges).
            # iou objective: keep the [.3,.5) band as soft targets (the live
            # regime the refinement head exists for) and sample positives at
            # random over all qualifying candidates, not the decode-score
            # prefix (per-source coverage - see label_decode_rois docstring)
            dets = detect_from_maps(pred_maps, stride=s, **decode_cfg)
            b, o, c, sd_, q, g = label_decode_rois(
                dets, gt, max_pos=32,
                keep_band=(args.objective == "iou"), rng=mine_rng)
            boxes += b
            obj_t += o.tolist()
            cls_t += c.tolist()
            sides_t += sd_
            iou_t += q.tolist()
            gtb_t += g
        if not boxes:
            continue
        # balance objectness supervision: negatives <= 2x positives. Band
        # candidates (obj == BAND_OBJ, iou objective only) are a third
        # bucket - they carry the iou-BCE + refine-L1 supervision for the
        # [.3,.5) live regime and never enter the binary pos/neg semantics - 
        # subsampled by the same 2x-positives rule so the per-screen ROI
        # count (the FLOPs-ledger term) stays bounded; the cap rarely binds.
        pos_i = [i for i, o in enumerate(obj_t) if o == 1.0]
        band_i = [i for i, o in enumerate(obj_t) if o == BAND_OBJ]
        neg_i = [i for i, o in enumerate(obj_t) if o == 0.0]
        if len(neg_i) > 2 * max(1, len(pos_i)):
            neg_i = mine_rng.sample(neg_i, 2 * max(1, len(pos_i)))
        if len(band_i) > 2 * max(1, len(pos_i)):
            band_i = mine_rng.sample(band_i, 2 * max(1, len(pos_i)))
        keep = sorted(pos_i + band_i + neg_i)
        boxes = [boxes[i] for i in keep]
        obj_t = np.array([obj_t[i] for i in keep], np.float32)
        cls_t = np.array([cls_t[i] for i in keep], np.int64)
        sides_t = [sides_t[i] for i in keep]
        iou_t = np.array([iou_t[i] for i in keep], np.float32)
        gtb_t = [gtb_t[i] for i in keep]
        roi_n += 1
        roi_sum += len(boxes)

        geo = []
        for b, sd_ in zip(boxes, sides_t):
            if sd_ is None:
                cx0 = int(np.clip(b[0] // s, 0, gw - 1))
                cy0 = int(np.clip(b[1] // s, 0, gh - 1))
                cx1 = int(np.clip(np.ceil(b[2] / s) - 1, cx0 + 1, gw - 1))
                cy1 = int(np.clip(np.ceil(b[3] / s) - 1, cy0 + 1, gh - 1))
                sd_ = side_scores(Sh, Sv, cx0, cy0, cx1, cy1)
            geo.append(geo_features(b, W, H, sd_))
        geo = torch.tensor(geo, dtype=torch.float32, device=dev)

        for e in gt.el:  # running class frequencies -> CE weights
            cls_counts[CLASSES.index(e["cls"])] += 1
        cw = torch.from_numpy(class_weights(cls_counts)).to(dev)

        lr = lr_at(step, args.steps, peak, warmup, min_frac, args.schedule)
        set_lr(opt, lr)
        obj_l, cls_l, deltas = ver(stack, boxes, geo, stride=s)
        if args.objective == "iou":
            # refinement targets: normalized per-side gaps to the matched GT
            # box, only where the match qualifies (iou_target >= REFINE_IOU)
            ref_t = [(refine_target(b, g) if g is not None else [0.0] * 4)
                     for b, g in zip(boxes, gtb_t)]
            ref_m = [g is not None for g in gtb_t]
            loss, lo, lc, lref = verifier_loss_iou(
                obj_l, cls_l, deltas,
                torch.from_numpy(iou_t).to(dev),
                torch.from_numpy(cls_t).to(dev),
                torch.tensor(ref_t, dtype=torch.float32, device=dev),
                torch.tensor(ref_m, dtype=torch.bool, device=dev),
                cls_weight=cw, refine_w=args.refine_weight)
        else:
            loss, lo, lc = verifier_loss(obj_l, cls_l,
                                         torch.from_numpy(obj_t).to(dev),
                                         torch.from_numpy(cls_t).to(dev),
                                         cls_weight=cw)
            lref, ref_m = None, []
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % args.log_every == 0 or step == start + 1:
            obj_log = (f"iou={lo.item():.3f} refine={lref.item():.3f}"
                       f"({sum(ref_m)})" if lref is not None
                       else f"obj={lo.item():.3f}")
            n_pos = int((obj_t == 1.0).sum())
            n_band = int((obj_t == BAND_OBJ).sum())
            print(f"[{step}/{args.steps}] loss={loss.item():.3f} "
                  f"{obj_log} cls={lc.item():.3f} lr={lr:.2e} "
                  f"rois={len(boxes)} (pos={n_pos} band={n_band}) "
                  f"roi_mean={roi_sum / max(1, roi_n):.1f}")
        if step % args.ckpt_every == 0 and step < args.steps:
            _save_ckpt(out, model=ver.state_dict(), opt=opt.state_dict(),
                       step=step, arch=arch, ver_cfg=ver_cfg,
                       objective=args.objective,
                       cls_counts=cls_counts.tolist(),
                       roi_mean=roi_sum / max(1, roi_n), roi_screens=roi_n)
    _save_ckpt(out, model=ver.state_dict(), opt=opt.state_dict(),
               step=args.steps, arch=arch, ver_cfg=ver_cfg,
               objective=args.objective, cls_counts=cls_counts.tolist(),
               roi_mean=roi_sum / max(1, roi_n), roi_screens=roi_n)
    print(f"saved {out}")
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["dense", "verifier"], default="dense")
    p.add_argument("--arch", default=DEFAULT_ARCH,
                   help="model config from guidet.model.ARCHS (dense stage; "
                        "the verifier stage reads it from --ckpt)")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--accum", type=int, default=1,
                   help="gradient-accumulation micro-batches per optimizer "
                        "step (dense stage; effective batch = batch*accum)")
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=640)
    p.add_argument("--lr", type=float, default=None,
                   help="peak lr (default: 2e-3 dense / 1e-3 verifier)")
    p.add_argument("--schedule", choices=["cosine", "flat"], default="cosine",
                   help="cosine = linear warmup then cosine decay to "
                        "min-lr-frac*peak; flat = original constant lr")
    p.add_argument("--warmup", type=int, default=None,
                   help="warmup steps (default: 250 dense / 100 verifier)")
    p.add_argument("--min-lr-frac", type=float, default=None,
                   help="cosine floor as a fraction of peak "
                        "(default: 0.02 dense / 0.01 verifier)")
    p.add_argument("--sides", choices=["pred", "gt"], default="pred",
                   help="verifier geo side scores from predicted maps "
                        "(default) or the old GT-maps shortcut")
    p.add_argument("--mine", choices=["both", "synthetic", "live"],
                   default="both",
                   help="verifier ROI source: synthetic sampler, live decode "
                        "on predicted maps (hard negatives), or both")
    p.add_argument("--thresholds", default=None,
                   help="tuned decode thresholds JSON "
                        "(scripts/tune_decode.py) for live mining")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--viz-every", type=int, default=500)
    p.add_argument("--out", default="runs/dense.pt")
    p.add_argument("--ckpt", default="runs/dense.pt",
                   help="detector checkpoint (verifier stage)")
    p.add_argument("--out-verifier", default="runs/verifier.pt")
    p.add_argument("--fixed-res", action="store_true",
                   help="disable per-batch resolution/aspect/DPI sampling")
    p.add_argument("--no-nuisance", action="store_true",
                   help="disable JPEG/photometric capture degradations")
    p.add_argument("--data-dir", default=None,
                   help="train on a fixed on-disk dataset from "
                        "scripts/gen_dataset.py instead of the infinite "
                        "stream (use for fair baseline comparisons)")
    p.add_argument("--resume", action="store_true",
                   help="continue from the checkpoint at --out/"
                        "--out-verifier (weights+optimizer+step; the data "
                        "stream is fresh for stage 1, exact for stage 2)")
    p.add_argument("--init", default=None,
                   help="warm-start dense weights from this checkpoint (fresh "
                        "optimizer, step 0); for fine-tuning on a new dataset")
    p.add_argument("--objective", choices=["iou", "binary"], default="iou",
                   help="verifier obj-head target: 'iou' = quality "
                        "estimation (soft-BCE toward best IoU vs GT, "
                        "trains the box-refinement head, detect() ranks by "
                        "predicted IoU); 'binary' = legacy TP@.5")
    p.add_argument("--refine-weight", type=float, default=1.0,
                   help="box-refinement L1 loss weight (objective=iou)")
    p.add_argument("--ver-r", type=int, default=None,
                   help="verifier reduce width override (A5 scaling)")
    p.add_argument("--ver-hidden", type=int, default=None,
                   help="verifier hidden width override (A5 scaling)")
    p.add_argument("--ckpt-every", type=int, default=500,
                   help="atomically checkpoint every N steps (preemption "
                        "safety on spot/interruptible instances)")
    return p


if __name__ == "__main__":
    a = build_parser().parse_args()
    train_dense(a) if a.stage == "dense" else train_verifier(a)
