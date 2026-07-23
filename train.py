#!/usr/bin/env python3
"""
train.py
========
Training for the finalized soft shadow-matte model: Unet decoder + mit_b0
encoder (unet_mitb0, 5.55M params) — picked as the winner after an
architecture sweep across Unet/FPN/DeepLabV3+/UNet++ x mit_b0/efficientnet-b0/
mobilenetv3-small. This script trains that one architecture only.

Loss (shadow-matting recipe — NO geometry/centroid/IoU terms, which collapse
the prediction into a solid silhouette "blob"):
    L1            per-pixel alpha accuracy
    gradient L1   shadow falloff slope (soft edges)
    laplacian L1  falloff curvature (mild)

Metric: quality = fg_mae + grad_mae   (lower = better)

Usage:
    python3 train.py --data_dir 27k_combined_dataset --epochs 120 \
        --in_channels 1 --encoder_weights imagenet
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


# ── Finalized architecture ───────────────────────────────────────────────────
TAG     = "unet_mitb0"
DECODER = "Unet"
ENCODER = "mit_b0"


# ── Helpers ────────────────────────────────────────────────────────────────────

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def green(t):  return f"\033[92m{t}\033[0m"
def blue(t):   return f"\033[94m{t}\033[0m"
def yellow(t): return f"\033[93m{t}\033[0m"
def bold(t):   return f"\033[1m{t}\033[0m"


def build_model(in_channels: int = 3, encoder_weights=None) -> nn.Module:
    net = getattr(smp, DECODER)(ENCODER, encoder_weights=encoder_weights,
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


# ── Train ─────────────────────────────────────────────────────────────────────

def train(train_loader, val_loader, fixed_batch, device, args):
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    history_path = os.path.join(out_dir, "history.json")
    if os.path.exists(history_path):
        with open(history_path) as f:
            print(f"\n  ↩  {TAG} — already done, skipping.")
            return json.load(f)

    set_seed(args.seed)
    model = build_model(in_channels=args.in_channels,
                        encoder_weights=args.encoder_weights).to(device)
    model = model.to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6

    print(f"\n{'='*70}")
    print(f"▶  {bold(TAG)}   {DECODER} + {ENCODER}   {green(f'{n_params:.2f}M params')}")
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
            name=TAG,
            reinit=True,
            config={
                "tag":          TAG,
                "decoder":      DECODER,
                "encoder":      ENCODER,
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
        bar = tqdm(train_loader, desc=f"Ep {ep:02d}/{args.epochs} [{TAG}]", leave=False)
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
        val_mae, fg_mae, grad_mae = m["val_mae"], m["fg_mae"], m["grad_mae"]
        print(f"  Ep {ep:02d}  train={blue(f'{train_loss:.4f}')}  "
              f"val_mae={blue(f'{val_mae:.4f}')}  fg={yellow(f'{fg_mae:.4f}')}  "
              f"grad={yellow(f'{grad_mae:.4f}')}  Q={green(f'{q:.4f}')}")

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
        "tag": TAG, "decoder": DECODER, "encoder": ENCODER,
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


def print_summary(result):
    bm = result["best_metrics"]
    print(f"\n{'='*60}")
    print(f"  {bold(TAG)}   {result['params_M']:.2f}M params")
    best_quality = result["best_quality"]
    print(f"  best_quality={green(f'{best_quality:.5f}')}  "
          f"fg_mae={bm['fg_mae']:.5f}  grad_mae={bm['grad_mae']:.5f}  val_mae={bm['val_mae']:.5f}")
    print(f"  {result['sec_per_epoch']:.1f} s/epoch, {result['train_time_s']:.1f} s total")
    print(f"{'='*60}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir",     required=True)
    ap.add_argument("--out_dir",      default="training_output")
    ap.add_argument("--epochs",       type=int, default=120)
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
    ap.add_argument("--in_channels",  type=int, default=1, help="1 = grayscale input, 3 = RGB")
    ap.add_argument("--encoder_weights", default="imagenet",
                    help='None (from scratch) or "imagenet" for pretrained encoder')
    ap.add_argument("--wandb",         action="store_true")
    ap.add_argument("--wandb_project", default="shadow_matte_unet_mitb0")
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

    result = train(train_loader, val_loader, fixed_batch, device, args)
    print_summary(result)


if __name__ == "__main__":
    main()
