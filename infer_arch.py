#!/usr/bin/env python3
"""
infer_arch.py
=============
Inference for arch_sweep.py models (MatteWrap(smp.<decoder>) trained at native
512). Loads a checkpoint, runs each image (composited on white, resized to the
training scale), and saves the predicted shadow matte + a white-bg shadow
composite.

Usage:
    python3 infer_arch.py --input inference_images \
        --ckpt arch_sweep_outputs/unet_mitb0/best.pth \
        --decoder Unet --encoder mit_b0 --out_dir infer_arch_unet_mitb0
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from arch_sweep import build_model

Image.MAX_IMAGE_PIXELS = None
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def pad32(x):
    _, _, h, w = x.shape
    ph = (32 - h % 32) % 32
    pw = (32 - w % 32) % 32
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    return x, h, w


@torch.no_grad()
def predict(model, rgba, device, infer_size=512, gray=False):
    """Composite on white, resize long side to infer_size, predict, upscale matte.
    gray=True -> feed a single luminance channel (for in_channels=1 models). The
    matte is still returned the same way; only the MODEL INPUT is grayscale."""
    orig_w, orig_h = rgba.size
    white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    white.paste(rgba, mask=rgba.split()[3])
    rgb = white.convert("RGB")

    s = infer_size / max(orig_w, orig_h)
    rw, rh = max(1, int(orig_w * s)), max(1, int(orig_h * s))
    rgb_small = rgb.resize((rw, rh), Image.LANCZOS)

    if gray:
        arr = np.array(rgb_small.convert("L")).astype(np.float32) / 255.0   # H x W
        x = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)      # 1 x 1 x H x W
    else:
        x = torch.from_numpy(np.array(rgb_small).astype(np.float32) / 255.0)
        x = x.permute(2, 0, 1).unsqueeze(0).to(device)                      # 1 x 3 x H x W
    x_pad, h, w = pad32(x)
    pred = model(x_pad)[:, :, :h, :w]
    matte = pred[0, 0].cpu().numpy()

    # upscale matte back to original resolution
    matte_img = Image.fromarray((matte * 255).clip(0, 255).astype(np.uint8), "L")
    matte_img = matte_img.resize((orig_w, orig_h), Image.LANCZOS)
    return np.array(matte_img).astype(np.float32) / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input",   required=True)
    ap.add_argument("--ckpt",    required=True)
    ap.add_argument("--decoder", default="Unet")
    ap.add_argument("--encoder", default="mit_b0")
    ap.add_argument("--out_dir", default="infer_arch_out")
    ap.add_argument("--infer_size", type=int, default=512)
    ap.add_argument("--in_channels", type=int, default=3, help="1 = grayscale-input model")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device  : {device}")

    model = build_model(args.decoder, args.encoder, in_channels=args.in_channels).to(device).eval()
    model.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=True))
    n = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model   : {args.decoder} + {args.encoder}  ({n:.2f}M)  ← {args.ckpt}")

    out = Path(args.out_dir)
    (out / "mask").mkdir(parents=True, exist_ok=True)
    (out / "composite").mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in Path(args.input).iterdir()
                    if p.suffix.lower() in IMG_EXTS and not p.name.startswith("."))
    print(f"Images  : {len(images)}\n")

    for img_path in images:
        rgba = Image.open(img_path).convert("RGBA")
        matte = predict(model, rgba, device, infer_size=args.infer_size,
                        gray=(args.in_channels == 1))

        # save grayscale matte
        Image.fromarray((matte * 255).clip(0, 255).astype(np.uint8), "L").save(
            out / "mask" / f"{img_path.stem}.png")

        # white-bg shadow composite: darken white by matte, paste subject on top
        white = np.ones((*matte.shape, 3), dtype=np.float32)
        shadowed = (white * (1.0 - matte[..., None]) * 255).clip(0, 255).astype(np.uint8)
        comp = Image.fromarray(shadowed).convert("RGBA")
        comp.paste(rgba, mask=rgba.split()[3])
        comp.convert("RGB").save(out / "composite" / f"{img_path.stem}.jpg", "JPEG", quality=92)

        print(f"  {img_path.name}  matte[{matte.min():.3f},{matte.max():.3f}]")

    print(f"\nDone — masks + composites in {out.resolve()}/")


if __name__ == "__main__":
    main()
