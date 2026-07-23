#!/usr/bin/env python3
"""
Offline Dataset Preprocessor
============================
Pre-bakes the on-the-fly transforms from dataset.py to disk so training is I/O-fast
(no per-epoch resize / white-bg compositing / alpha extraction).

For each matched pair (same filename in subjects_dir & shadows_dir) it writes:
  output_dir/inputs/<name>.png  -> subject on white bg, RGB, img_size x img_size
  output_dir/masks/<name>.png   -> shadow soft alpha matte, L (1-ch), img_size x img_size

Runs in parallel across CPU cores and skips already-processed pairs (resumable).

Usage:
  python3 preprocess_dataset.py \
    --subjects_dir /path/to/subjects \
    --shadows_dir  /path/to/shadows \
    --output_dir   /path/to/processed \
    --img_size 512 --workers 8
"""

import os
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from PIL import Image


def resize_and_pad(img, max_size):
    """Resize preserving aspect ratio and center-pad onto a transparent max_size canvas."""
    w, h = img.size
    scale = max_size / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (max_size, max_size), (0, 0, 0, 0))
    canvas.paste(resized, ((max_size - new_w) // 2, (max_size - new_h) // 2), resized)
    return canvas


def process_one(args):
    subj_path, shadow_path, in_out, mask_out, img_size = args
    try:
        if in_out.exists() and mask_out.exists():
            return ("skip", subj_path.name)

        subj = resize_and_pad(Image.open(subj_path).convert("RGBA"), img_size)
        shadow = resize_and_pad(Image.open(shadow_path).convert("RGBA"), img_size)

        # INPUT: subject on solid white background -> RGB
        white = Image.new("RGBA", (img_size, img_size), (255, 255, 255, 255))
        input_rgb = Image.alpha_composite(white, subj).convert("RGB")

        # GT MASK: shadow alpha channel -> single-channel L
        mask = shadow.split()[3]

        input_rgb.save(in_out, "PNG")
        mask.save(mask_out, "PNG")
        return ("ok", subj_path.name)
    except Exception as e:
        return ("error", f"{subj_path.name}: {e}")


def main():
    ap = argparse.ArgumentParser(description="Pre-bake shadow-matting training tensors to disk.")
    ap.add_argument("--subjects_dir", required=True)
    ap.add_argument("--shadows_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--img_size", type=int, default=512)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    args = ap.parse_args()

    subjects_dir = Path(args.subjects_dir)
    shadows_dir = Path(args.shadows_dir)
    out_inputs = Path(args.output_dir) / "inputs"
    out_masks = Path(args.output_dir) / "masks"
    out_inputs.mkdir(parents=True, exist_ok=True)
    out_masks.mkdir(parents=True, exist_ok=True)

    # Match pairs by identical filename (shadow is the GT side)
    shadow_files = sorted(
        f for f in os.listdir(shadows_dir)
        if f.lower().endswith(".png") and not f.startswith(".")
    )
    tasks = []
    for sf in shadow_files:
        subj_path = subjects_dir / sf
        if subj_path.exists():
            stem = Path(sf).stem
            tasks.append((
                subj_path, shadows_dir / sf,
                out_inputs / f"{stem}.png", out_masks / f"{stem}.png",
                args.img_size,
            ))

    total = len(tasks)
    print(f"📁 Matched pairs: {total} | workers: {args.workers} | size: {args.img_size}")
    if total == 0:
        print("❌ No matching pairs found. Check the directories.")
        return

    ok = skip = err = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(process_one, t) for t in tasks]
        for i, fut in enumerate(as_completed(futures), 1):
            status, msg = fut.result()
            if status == "ok": ok += 1
            elif status == "skip": skip += 1
            else:
                err += 1
                print(f"  ❌ {msg}")
            if i % 200 == 0 or i == total:
                print(f"  [{i}/{total}] ok={ok} skip={skip} err={err}")

    print(f"\n✅ Done. Processed={ok} | Skipped(existing)={skip} | Errors={err}")
    print(f"📂 Inputs: {out_inputs}\n📂 Masks:  {out_masks}")


if __name__ == "__main__":
    main()
