"""Shared helpers for the article scripts: test data, generators, colors, preprocessing.

Assumptions about the existing code (adapt here if something differs):
  * Pix2PixSteelDataset(split_csv, images_root, masks_root, horizontal_flip_prob)
    returns a dict with "mask" (4,H,W one-hot, classes 1-4, background = all zeros)
    and "image" (3,H,W in [-1, 1]).
  * Row i of <splits_dir>/test.csv corresponds to dataset item i
    (the CSV has an "image_id" column).
  * Both generators map a mask tensor (B,4,H,W) -> image tensor (B,3,H,W) in [-1, 1].
  * src.gans.pix2pix.generator.build_generator() takes no arguments;
    src.gans.spade.generator.build_generator(ngf=...) accepts ngf.
"""

import numpy as np
import pandas as pd
import torch

from src.gans.pix2pix.dataset import Pix2PixSteelDataset

CLASS_IDS = (1, 2, 3, 4)

# Okabe-Ito colour-blind-safe palette (RGB, 0-255); index = label id (0 = background)
PALETTE = {
    0: (240, 240, 240),
    1: (230, 159, 0),
    2: (86, 180, 233),
    3: (0, 158, 115),
    4: (204, 121, 167),
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_test_dataset(splits_dir: str, raw_images_dir: str, processed_dir: str):
    """Deterministic test dataset (no flips) + list of image ids in dataset order."""
    csv_path = f"{splits_dir}/test.csv"
    ds = Pix2PixSteelDataset(
        split_csv=csv_path,
        images_root=raw_images_dir,
        masks_root=processed_dir,
        horizontal_flip_prob=0.0,
    )
    ids = pd.read_csv(csv_path)["image_id"].tolist()
    assert len(ids) == len(ds), "test.csv rows and dataset length differ"
    return ds, ids


def onehot_to_label(mask: torch.Tensor) -> torch.Tensor:
    """(..., 4, H, W) one-hot -> (..., H, W) label map with values 0-4."""
    present = mask.sum(dim=-3) > 0.5
    label = mask.argmax(dim=-3) + 1
    return torch.where(present, label, torch.zeros_like(label)).long()


def load_generator(model: str, checkpoint: str, device, ngf: int = 32):
    """Build a generator and keep it in train() mode (Dropout active), as in compute_fid.py."""
    if model == "pix2pix":
        from src.gans.pix2pix.generator import build_generator
        generator = build_generator()
    elif model == "spade":
        from src.gans.spade.generator import build_generator
        generator = build_generator(ngf=ngf)
    else:
        raise ValueError(f"Unknown model: {model}")
    generator.load_state_dict(torch.load(checkpoint, map_location=device))
    generator.to(device).train()
    return generator


@torch.no_grad()
def generate(generator, masks: torch.Tensor, seed: int, use_amp: bool = False) -> torch.Tensor:
    """Stochastic generation (Dropout active) with a fixed seed. Output in [-1, 1], float32."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
        out = generator(masks)
    return out.float().clamp(-1, 1)


def to_uint8_rgb(image: torch.Tensor) -> np.ndarray:
    """(3,H,W) in [-1,1] -> (H,W,3) uint8 RGB."""
    arr = ((image.clamp(-1, 1) + 1) / 2 * 255).round().byte()
    return arr.permute(1, 2, 0).cpu().numpy()


def colorize_label(label: np.ndarray) -> np.ndarray:
    """(H,W) label map 0-4 -> (H,W,3) uint8 RGB using PALETTE."""
    out = np.zeros(label.shape + (3,), dtype=np.uint8)
    for cid, rgb in PALETTE.items():
        out[label == cid] = rgb
    return out


def unet_input(image_m11: torch.Tensor, device) -> torch.Tensor:
    """GAN-space image in [-1,1] -> segmentation-space (ImageNet mean/std normalisation)."""
    x = (image_m11 + 1) / 2
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return (x - mean) / std