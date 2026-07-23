# shadow-matte-unet-mitb0

Training pipeline for a soft shadow-matte prediction model (subject → grayscale
alpha matte of its shadow), architecture-swept in `arch_sweep.py` and
tracked here as the reference training setup for the `unet_mitb0` (Unet
decoder + `mit_b0` encoder, <7M params) run.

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
shadow falloff). See `matte_loss` in `arch_sweep.py`.

## Usage

```bash
pip install -r requirements.txt

# 1. Pre-bake a dataset (subject on white bg + shadow alpha matte, matched by filename)
python3 preprocess_dataset.py \
    --subjects_dir /path/to/subjects \
    --shadows_dir  /path/to/shadows \
    --output_dir   /path/to/processed \
    --img_size 512

# 2. Train (grayscale, 1-channel input, unet_mitb0 only)
python3 arch_sweep.py \
    --data_dir /path/to/processed \
    --only unet_mitb0 \
    --in_channels 1 \
    --encoder_weights imagenet \
    --epochs 120

# 3. Inference with a trained checkpoint
python3 infer_arch.py \
    --input inference_images \
    --ckpt checkpoints/unet_mitb0_gray1ch_best.pth \
    --decoder Unet --encoder mit_b0 --in_channels 1 \
    --out_dir infer_out
```

`arch_sweep.py` also supports sweeping other architectures in the same run
(`fpn_mitb0`, `deeplabv3p_effb0`, `unetpp_effb0`, `unet_effb0`, `unet_mnv3s`) —
drop `--only` to run all of them and get a leaderboard.
