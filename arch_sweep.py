#!/usr/bin/env python3
"""
arch_sweep.py
=============
Architecture sweep for soft shadow-matte prediction, all encoders/decoders
capped < 7M parameters. Trains each architecture on the same data with the
same proven matting loss (L1 + gradient + Laplacian) so results are directly
comparable. One best.pth + log.csv + sample grids per architecture, plus a
final leaderboard.

Loss (shadow-matting recipe — NO geometry/centroid/IoU terms, which collapse
the prediction into a solid silhouette "blob"):
    L1            per-pixel alpha accuracy
    gradient L1   shadow falloff slope (soft edges)
    laplacian L1  falloff curvature (mild)

Metric: quality = fg_mae + grad_mae   (lower = better)

Usage:
    python3 arch_sweep.py --data_dir 27k_combined_dataset --epochs 60
"""

import argparse
import csv
import gc
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

import segmentation_models_pytorch as smp

from dataset import ShadowBlendingDataset


# ── Architectures (all < 7M params) ────────────────────────────────────────────
# (tag, decoder_class, encoder_name)
ARCHITECTURES = [
    ("unet_mitb0",       "Unet",          "mit_b0"),           # 5.55M  baseline
    ("unet_effb0",       "Unet",          "efficientnet-b0"),  # 6.25M  CNN encoder
    ("fpn_mitb0",        "FPN",           "mit_b0"),           # 5.08M  pyramid fusion
    ("deeplabv3p_effb0", "DeepLabV3Plus", "efficientnet-b0"),  # 4.91M  ASPP big RF
    ("unetpp_effb0",     "UnetPlusPlus",  "efficientnet-b0"),  # 6.57M  dense skips
    ("unet_mnv3s",       "Unet",          "timm-mobilenetv3_small_100"),  # 3.59M  tiny mobile
]


# ── Helpers ────────────────────────────────────────────────────────────────────

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def green(t):  return f"\033[92m{t}\033[0m"
def blue(t):   return f"\033[94m{t}\033[0m"
def yellow(t): return f"\033[93m{t}\033[0m"
def bold(t):   return f"\033[1m{t}\033[0m"


def build_model(decoder: str, encoder: str, in_channels: int = 3, encoder_weights=None) -> nn.Module:
    net = getattr(smp, decoder)(encoder, encoder_weights=encoder_weights,
                                in_channels=in_channels, classes=1)

    class MatteWrap(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net
        def forward(self, x):
            return torch.sigmoid(self.net(x))

    return MatteWrap(net)


# ── Loss ────────────────────────────────────────────────────────────────────────

def _grads(t):
    gx = t[..., :, 1:] - t[..., :, :-1]
    gy = t[..., 1:, :] - t[..., :-1, :]
    return gx, gy

def _laplacian(t):
    return (t[..., 2:, 1:-1] + t[..., :-2, 1:-1]
            + t[..., 1:-1, 2:] + t[..., 1:-1, :-2]
            - 4 * t[..., 1:-1, 1:-1])

def matte_loss(pred, gt, edge_w=0.5, lap_w=0.1):
    """L1 + gradient + Laplacian — proven soft-matte recipe (no blob terms)."""
    l1 = F.l1_loss(pred, gt)
    pgx, pgy = _grads(pred); ggx, ggy = _grads(gt)
    edge = F.l1_loss(pgx, ggx) + F.l1_loss(pgy, ggy)
    lap  = F.l1_loss(_laplacian(pred), _laplacian(gt))
    return l1 + edge_w * edge + lap_w * lap


# ── Metrics ───────────────────────────────────────────────────────────────────

@torch.no_grad()
def eval_metrics(model, loader, device):
    model.eval()
    n = s_mae = s_fg = s_grad = fg_wsum = grad_elems = 0
    H = W = None
    for inp, gt in loader:
        inp, gt = inp.to(device), gt.to(device)
        pred = model(inp).float(); gt = gt.float()
        b = inp.size(0); n += b
        if H is None:
            H, W = gt.shape[-2], gt.shape[-1]
        s_mae += F.l1_loss(pred, gt, reduction="sum").item()
        w = gt + 0.05
        s_fg += (w * (pred - gt).abs()).sum().item(); fg_wsum += w.sum().item()
        pgx, pgy = _grads(pred); ggx, ggy = _grads(gt)
        s_grad += (pgx - ggx).abs().sum().item() + (pgy - ggy).abs().sum().item()
        grad_elems += b * (H * (W - 1) + (H - 1) * W)
    if n == 0:
        return {"val_mae": 0., "fg_mae": 0., "grad_mae": 0.}
    return {
        "val_mae":  s_mae  / max(n * H * W, 1),
        "fg_mae":   s_fg   / max(fg_wsum, 1),
        "grad_mae": s_grad / max(grad_elems, 1),
    }


@torch.no_grad()
def save_grid(model, batch, device, path, n=4):
    inp, gt = batch
    inp, gt = inp[:n].to(device), gt[:n]
    model.eval()
    pr = model(inp).cpu()
    inp = inp.cpu()
    def to_rgb(a):
        if a.ndim == 2: a = a[..., None]
        if a.shape[-1] == 1: a = np.repeat(a, 3, -1)   # 1-channel (grayscale) -> 3 for the grid
        return np.clip(a * 255, 0, 255).astype(np.uint8)
    rows = []
    for i in range(inp.shape[0]):
        im = inp[i].permute(1, 2, 0).numpy()
        g = gt[i, 0].numpy(); p = pr[i, 0].numpy()
        comp = im * (1.0 - p[..., None])
        rows.append(np.concatenate([to_rgb(im), to_rgb(g), to_rgb(p), to_rgb(comp)], axis=1))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(np.concatenate(rows, axis=0)).save(path)
    model.train()
    return path


# ── Train one architecture ───────────────────────────────────────────────────

def train_one(tag, decoder, encoder, train_loader, val_loader, fixed_batch, device, args):
    out_dir = os.path.join(args.out_dir, tag)
    os.makedirs(out_dir, exist_ok=True)
    history_path = os.path.join(out_dir, "history.json")
    if os.path.exists(history_path):
        with open(history_path) as f:
            print(f"\n  ↩  {tag} — already done, skipping.")
            return json.load(f)

    set_seed(args.seed)
    model = build_model(decoder, encoder,
                        in_channels=args.in_channels,
                        encoder_weights=args.encoder_weights).to(device)
    model = model.to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6

    print(f"\n{'='*70}")
    print(f"▶  {bold(tag)}   {decoder} + {encoder}   {green(f'{n_params:.2f}M params')}")
    print(f"{'='*70}")

    ckpt_path = os.path.join(out_dir, "best.pth")
    csv_path  = os.path.join(out_dir, "log.csv")
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_mae", "fg_mae", "grad_mae", "quality", "lr"])

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    # ── W&B ──────────────────────────────────────────────────────────────────
    wandb_run = None
    if args.wandb:
        import wandb
        wandb_run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=tag,
            reinit=True,
            config={
                "tag":          tag,
                "decoder":      decoder,
                "encoder":      encoder,
                "params_M":     round(n_params, 3),
                "input_res":    args.img_size,
                "epochs":       args.epochs,
                "batch_size":   args.batch_size,
                "lr":           args.lr,
                "edge_w":       args.edge_w,
                "lap_w":        args.lap_w,
                "weight_decay": args.weight_decay,
                "optimizer":    "AdamW",
                "scheduler":    "CosineAnnealingLR",
                "seed":         args.seed,
            },
        )
        print(f"  W&B run       : {green(wandb_run.name)}\n")

    best_q = float("inf"); best_metrics = {}; history = []
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train(); running = 0.0
        bar = tqdm(train_loader, desc=f"Ep {ep:02d}/{args.epochs} [{tag}]", leave=False)
        for inp, mask in bar:
            inp = inp.to(device, memory_format=torch.channels_last, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pred = model(inp)
                loss = matte_loss(pred, mask, edge_w=args.edge_w, lap_w=args.lap_w)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            running += loss.item()
            bar.set_postfix(loss=f"{loss.item():.4f}")
        sched.step()
        train_loss = running / len(train_loader)
        lr = sched.get_last_lr()[0]

        m = eval_metrics(model, val_loader, device)
        q = m["fg_mae"] + m["grad_mae"]
        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow([ep, round(train_loss, 5), round(m["val_mae"], 5),
                                    round(m["fg_mae"], 5), round(m["grad_mae"], 5),
                                    round(q, 5), round(lr, 8)])
        history.append({"epoch": ep, "train_loss": train_loss, **m, "quality": q})
        print(f"  Ep {ep:02d}  train={blue(f'{train_loss:.4f}')}  "
              f"val_mae={blue(f'{m['val_mae']:.4f}')}  fg={yellow(f'{m['fg_mae']:.4f}')}  "
              f"grad={yellow(f'{m['grad_mae']:.4f}')}  Q={green(f'{q:.4f}')}")

        sample_path = None
        if args.sample_every and (ep % args.sample_every == 0 or ep == args.epochs):
            sample_path = save_grid(model, fixed_batch, device,
                                    os.path.join(out_dir, f"samples_ep{ep:02d}.png"))

        if q < best_q:
            best_q = q
            best_metrics = {**m, "quality": round(q, 5)}
            torch.save(model.state_dict(), ckpt_path)
            print(f"    ✨ {green('saved')}  (Q={q:.4f})")

        if wandb_run is not None:
            log = {
                "epoch":        ep,
                "train_loss":   train_loss,
                "val_mae":      m["val_mae"],
                "fg_mae":       m["fg_mae"],
                "grad_mae":     m["grad_mae"],
                "quality":      q,
                "lr":           lr,
                "best_quality": best_q,
            }
            if sample_path is not None:
                import wandb
                log["samples"] = wandb.Image(
                    sample_path, caption=f"ep{ep:02d} | input | GT | pred | composite")
            wandb_run.log(log)

    train_time = time.perf_counter() - t0
    result = {
        "tag": tag, "decoder": decoder, "encoder": encoder,
        "params_M": round(n_params, 3),
        "best_quality": round(best_q, 5),
        "best_metrics": {k: round(v, 5) for k, v in best_metrics.items()},
        "train_time_s": round(train_time, 1),
        "sec_per_epoch": round(train_time / args.epochs, 2),
        "history": history,
    }
    with open(history_path, "w") as f:
        json.dump(result, f, indent=2)

    if wandb_run is not None:
        wandb_run.summary.update({
            "best_quality":   result["best_quality"],
            "best_fg_mae":    result["best_metrics"]["fg_mae"],
            "best_grad_mae":  result["best_metrics"]["grad_mae"],
            "best_val_mae":   result["best_metrics"]["val_mae"],
            "params_M":       result["params_M"],
            "sec_per_epoch":  result["sec_per_epoch"],
            "train_time_s":   result["train_time_s"],
        })
        wandb_run.finish()

    del model, opt, sched, scaler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def _log_leaderboard_wandb(results, args):
    import wandb
    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name="leaderboard",
        reinit=True,
        config={"num_architectures": len(results)},
    )
    cols = ["rank", "tag", "decoder", "encoder", "params_M",
            "best_quality", "fg_mae", "grad_mae", "val_mae", "sec_per_epoch"]
    table = wandb.Table(columns=cols)
    ranked = sorted(results, key=lambda r: r["best_quality"])
    for i, r in enumerate(ranked, 1):
        bm = r["best_metrics"]
        table.add_data(
            i, r["tag"], r["decoder"], r["encoder"], r["params_M"],
            r["best_quality"], bm["fg_mae"], bm["grad_mae"], bm["val_mae"],
            r["sec_per_epoch"],
        )
    run.log({"leaderboard": table})
    best = ranked[0]
    run.summary.update({
        "winner_tag":     best["tag"],
        "winner_quality": best["best_quality"],
        "winner_params":  best["params_M"],
    })
    run.finish()


def print_leaderboard(results):
    ranked = sorted(results, key=lambda r: r["best_quality"])
    print(f"\n{'='*78}")
    print(f"  {bold('ARCHITECTURE LEADERBOARD  (lower quality = better)')}")
    print(f"{'='*78}")
    print(f"  {'#':>2}  {'tag':<20} {'params':>8} {'Q':>9} {'fg_mae':>9} {'grad_mae':>10} {'s/ep':>7}")
    print(f"  {'-'*2}  {'-'*20} {'-'*8} {'-'*9} {'-'*9} {'-'*10} {'-'*7}")
    for i, r in enumerate(ranked, 1):
        bm = r["best_metrics"]; marker = green(" ◄ BEST") if i == 1 else ""
        print(f"  {i:>2}  {r['tag']:<20} {r['params_M']:>7.2f}M {r['best_quality']:>9.5f} "
              f"{bm['fg_mae']:>9.5f} {bm['grad_mae']:>10.5f} {r['sec_per_epoch']:>7.1f}{marker}")
    print(f"{'='*78}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir",     required=True)
    ap.add_argument("--out_dir",      default="arch_sweep_outputs")
    ap.add_argument("--epochs",       type=int, default=60)
    ap.add_argument("--batch_size",   type=int, default=32)
    ap.add_argument("--lr",           type=float, default=2e-4)
    ap.add_argument("--img_size",     type=int, default=512)
    ap.add_argument("--val_split",    type=float, default=0.1)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--num_workers",  type=int, default=12)
    ap.add_argument("--sample_every", type=int, default=5)
    ap.add_argument("--seed",         type=int, default=42)
    ap.add_argument("--edge_w",       type=float, default=0.5)
    ap.add_argument("--lap_w",        type=float, default=0.1)
    ap.add_argument("--in_channels",  type=int, default=3, help="1 = grayscale input, 3 = RGB")
    ap.add_argument("--encoder_weights", default=None,
                    help='None (from scratch) or "imagenet" for pretrained encoder')
    ap.add_argument("--only", default=None,
                    help="Comma-separated arch tags to run (default: all in ARCHITECTURES)")
    ap.add_argument("--wandb",         action="store_true")
    ap.add_argument("--wandb_project", default="shadow_arch_sweep")
    ap.add_argument("--wandb_entity",  default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    print(f"Device: {green(str(device).upper())}")
    os.makedirs(args.out_dir, exist_ok=True)

    full = ShadowBlendingDataset(data_dir=args.data_dir, img_size=args.img_size)
    if len(full) == 0:
        raise SystemExit("No data found.")
    n_val = max(1, int(len(full) * args.val_split)); n_train = len(full) - n_val
    g = torch.Generator().manual_seed(args.seed)
    train_set, val_set = random_split(full, [n_train, n_val], generator=g)
    print(f"Dataset: {len(full)} → {n_train} train / {n_val} val")

    pin = device.type == "cuda"
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=pin, drop_last=True,
                              persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=pin,
                            persistent_workers=args.num_workers > 0)
    fixed_batch = next(iter(val_loader))

    archs = ARCHITECTURES
    if args.only:
        wanted = {t.strip() for t in args.only.split(",")}
        archs = [a for a in ARCHITECTURES if a[0] in wanted]
        if not archs:
            raise SystemExit(f"--only '{args.only}' matched no architectures.")
        print(f"Running only: {[a[0] for a in archs]}")

    results = []
    for tag, dec, enc in archs:
        results.append(train_one(tag, dec, enc, train_loader, val_loader, fixed_batch, device, args))

    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(args.out_dir, "summary.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["tag", "decoder", "encoder", "params_M", "best_quality",
                     "fg_mae", "grad_mae", "val_mae", "sec_per_epoch"])
        for r in results:
            bm = r["best_metrics"]
            wr.writerow([r["tag"], r["decoder"], r["encoder"], r["params_M"],
                         r["best_quality"], bm["fg_mae"], bm["grad_mae"],
                         bm["val_mae"], r["sec_per_epoch"]])
    print_leaderboard(results)

    if args.wandb:
        try:
            _log_leaderboard_wandb(results, args)
            print(f"W&B leaderboard → project: {args.wandb_project}\n")
        except Exception as e:
            print(f"  W&B leaderboard upload failed: {e}")


if __name__ == "__main__":
    main()
