import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


class ShadowBlendingDataset(Dataset):
    """Loads pre-baked shadow-matting tensors produced by preprocess_dataset.py.

    Expects the preprocessed layout:
        data_dir/inputs/<name>.png  -> subject on white bg, RGB
        data_dir/masks/<name>.png   -> shadow soft alpha matte, L (1-ch)

    All resizing / white-bg compositing / alpha extraction was done offline, so
    here we just read + to-tensor (I/O bound, fast per epoch).

    Returns:
        input_tensor : 3 x H x W RGB in [0, 1]
        mask_tensor  : 1 x H x W     in [0, 1]
    """

    def __init__(self, data_dir, img_size=512):
        self.img_size = img_size
        self.inputs_dir = Path(data_dir) / "inputs"
        self.masks_dir = Path(data_dir) / "masks"

        if not self.inputs_dir.exists() or not self.masks_dir.exists():
            raise FileNotFoundError(
                f"Expected '{self.inputs_dir}' and '{self.masks_dir}'. "
                "Run preprocess_dataset.py first to generate them."
            )

        self.names = sorted(
            f for f in os.listdir(self.inputs_dir)
            if f.lower().endswith(".png") and (self.masks_dir / f).exists()
        )
        print(f"📁 Dataset Loader: {len(self.names)} preprocessed samples from {data_dir}")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        input_rgb = Image.open(self.inputs_dir / name).convert("RGB")
        mask = Image.open(self.masks_dir / name).convert("L")

        # GRAYSCALE modes (env-gated):
        #   "1ch" -> single luminance channel  -> tensor [1,H,W]  (for in_channels=1 models)
        #   "3ch" -> luminance replicated to 3 -> tensor [3,H,W]  (keeps in_channels=3)
        #   ""    -> normal RGB
        gmode = os.environ.get("GRAYSCALE_INPUT", "")
        if gmode == "1ch":
            gray = np.array(input_rgb.convert("L"), dtype=np.float32)          # H x W
            input_tensor = torch.from_numpy(gray).unsqueeze(0) / 255.0          # 1 x H x W
        else:
            if gmode == "3ch":
                input_rgb = input_rgb.convert("L").convert("RGB")
            input_tensor = torch.from_numpy(np.array(input_rgb)).float().permute(2, 0, 1) / 255.0

        mask_tensor = torch.from_numpy(np.array(mask)).float().unsqueeze(0) / 255.0
        return input_tensor, mask_tensor
