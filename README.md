# shadow-matte-unet-mitb0

Training pipeline for a soft shadow-matte prediction model (subject → grayscale
alpha matte of its shadow). `unet_mitb0` (Unet decoder + `mit_b0` encoder,
5.55M params) was picked as the final architecture after an earlier sweep
across Unet/FPN/DeepLabV3+/UNet++ x mit_b0/efficientnet-b0/mobilenetv3-small,
so `train.py` only trains this one architecture.

## Tracked run

- **Architecture:** `unet_mitb0` (Unet + mit_b0, 5.55M params)
- **Input:** 1-channel grayscale (`--in_channels 1`), ImageNet-pretrained encoder
- **Data:** 27k combined shadow dataset (paired subject/shadow images, preprocessed
  to `inputs/` + `masks/` via `preprocess_dataset.py`)
- **Epochs:** 120
- **Best result:** `quality=0.0165` (`fg_mae=0.0155`, `grad_mae=0.001`, `val_mae=0.00391`)
- **Checkpoint:** [`checkpoints/unet_mitb0_gray1ch_best.pth`](checkpoints/unet_mitb0_gray1ch_best.pth)
  (full training curve in `checkpoints/unet_mitb0_gray1ch_history.json` / `_log.csv`)

## Loss

L1 + gradient L1 + Laplacian L1 on the predicted alpha matte (no geometry/IoU
terms — those collapse the prediction into a solid blob instead of a soft
shadow falloff). See `matte_loss` in `train.py`.

## Usage

```bash
pip install -r requirements.txt

# 1. Pre-bake a dataset (subject on white bg + shadow alpha matte, matched by filename)
python3 preprocess_dataset.py \
    --subjects_dir /path/to/subjects \
    --shadows_dir  /path/to/shadows \
    --output_dir   /path/to/processed \
    --img_size 512

# 2. Train (grayscale, 1-channel input — this is the default)
python3 train.py \
    --data_dir /path/to/processed \
    --epochs 120

# 3. Inference with a trained checkpoint
python3 infer.py \
    --input inference_images \
    --ckpt checkpoints/unet_mitb0_gray1ch_best.pth \
    --out_dir infer_out
```
