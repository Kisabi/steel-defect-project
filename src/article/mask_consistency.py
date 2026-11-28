"""Mask-consistency: does the generated defect actually match the conditioning mask?

For every test mask: generate an image with each GAN, segment it with the FROZEN baseline
U-Net, and compare the prediction to the ORIGINAL mask. Per-class IoU uses the corrected
dataset-level convention (accumulate tp/fp/fn/tn over the whole test set, divide once) -
identical to src/segmentation/evaluate.py.

Reference row: the same U-Net on the REAL test images (should reproduce the corrected
baseline: class_1 0.4329, class_2 0.4887, class_3 0.6283, class_4 0.6454, mIoU 0.6336 -
if it does not, the preprocessing differs from evaluate.py and the GAN rows are not comparable).

Also prints/saves row-normalised confusion matrices (what the U-Net predicts where the mask says class i).

Generation is repeated for --n-seeds seeds; mean +- std over seeds is reported
(this covers generation randomness only, not training randomness: one trained model per GAN).

Usage:
    python -m src.article.mask_consistency \
        --unet-ckpt experiments/checkpoints/unet_baseline/best.pth \
        --pix2pix-ckpt experiments/checkpoints/pix2pix/generator_last.pth \
        --spade-ckpt experiments/checkpoints/spade/generator_epoch0100.pth
"""

import argparse
import json
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader

from src.article.common import (
    generate, get_device, load_generator, load_test_dataset, onehot_to_label, unet_input,
)
from src.segmentation.train import NUM_CLASSES, build_model

CLASS_NAMES = ["background", "class_1", "class_2", "class_3", "class_4"]


class StatsAccumulator:
    """Accumulates tp/fp/fn/tn over the whole test set; IoU is computed once from the totals."""

    def __init__(self):
        self.tp = torch.zeros(NUM_CLASSES, dtype=torch.int64)
        self.fp = torch.zeros_like(self.tp)
        self.fn = torch.zeros_like(self.tp)
        self.tn = torch.zeros_like(self.tp)
        self.cm = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.int64)  # rows: mask class, cols: predicted

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        tp, fp, fn, tn = smp.metrics.get_stats(preds, target, mode="multiclass", num_classes=NUM_CLASSES)
        self.tp += tp.sum(dim=0).cpu()
        self.fp += fp.sum(dim=0).cpu()
        self.fn += fn.sum(dim=0).cpu()
        self.tn += tn.sum(dim=0).cpu()
        pair = (target * NUM_CLASSES + preds).flatten().cpu()
        self.cm += torch.bincount(pair, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)

    def cm_row_normalized(self) -> np.ndarray:
        """Each row sums to 1: what the U-Net predicts in pixels where the MASK says class i."""
        cm = self.cm.double()
        return (cm / cm.sum(dim=1, keepdim=True).clamp(min=1)).numpy()

    def iou(self) -> np.ndarray:
        return smp.metrics.iou_score(
            self.tp[None], self.fp[None], self.fn[None], self.tn[None], reduction=None
        ).squeeze(0).numpy()


@torch.no_grad()
def segment(unet, image_m11: torch.Tensor, device) -> torch.Tensor:
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        logits = unet(unet_input(image_m11, device))
    return logits.argmax(dim=1)


@torch.no_grad()
def run_pass(loader, device, unet, generator=None, seed=0, amp_gen=False):
    acc = StatsAccumulator()
    for b, batch in enumerate(loader):
        masks = batch["mask"].to(device)
        target = onehot_to_label(masks)
        if generator is None:
            image = batch["image"].to(device)  # real reference
        else:
            image = generate(generator, masks, seed=seed + b, use_amp=amp_gen)
        acc.update(segment(unet, image, device), target)
    iou = acc.iou()
    # last element of the IoU vector = mIoU over 5 classes (incl. background)
    return np.append(iou, iou.mean()), acc.cm_row_normalized()


def print_confusion(title: str, cm: np.ndarray):
    print(f"\n{title}  (rows: mask class, cols: U-Net prediction, % of mask pixels)")
    print(" " * 15 + " | ".join(f"{n:>10}" for n in CLASS_NAMES))
    for name, row in zip(CLASS_NAMES, cm):
        print(f"{name:>12} | " + " | ".join(f"{100 * v:10.1f}" for v in row))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--unet-ckpt", required=True)
    parser.add_argument("--pix2pix-ckpt", required=True)
    parser.add_argument("--spade-ckpt", required=True)
    parser.add_argument("--spade-ngf", type=int, default=32)
    parser.add_argument("--n-seeds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--amp-gen", action="store_true", help="fp16 autocast for generation (default fp32)")
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--raw-images-dir", default="data/raw/severstal-steel-defect-detection")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--out", default="experiments/article/mask_consistency.json")
    args = parser.parse_args()

    device = get_device()
    ds, _ = load_test_dataset(args.splits_dir, args.raw_images_dir, args.processed_dir)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    unet = build_model().to(device)
    unet.load_state_dict(torch.load(args.unet_ckpt, map_location=device))
    unet.eval()

    real_iou, real_cm = run_pass(loader, device, unet)
    results = {"real_reference": real_iou.tolist(), "real_confusion_row_norm": real_cm.tolist()}
    print("Real-image reference (must match the corrected baseline):")
    for name, v in zip(CLASS_NAMES + ["mIoU"], results["real_reference"]):
        print(f"  {name}: {v:.4f}")

    for model, ckpt in (("pix2pix", args.pix2pix_ckpt), ("spade", args.spade_ckpt)):
        generator = load_generator(model, ckpt, device, ngf=args.spade_ngf)
        passes = [
            run_pass(loader, device, unet, generator, seed=args.seed + s * 100_000, amp_gen=args.amp_gen)
            for s in range(args.n_seeds)
        ]
        runs = np.stack([p[0] for p in passes])
        cms = np.stack([p[1] for p in passes])
        results[model] = {
            "runs": runs.tolist(), "mean": runs.mean(0).tolist(), "std": runs.std(0).tolist(),
            "confusion_row_norm_mean": cms.mean(0).tolist(),
        }
        del generator
        torch.cuda.empty_cache()

    ref = np.array(results["real_reference"])
    header = ["", *CLASS_NAMES, "mIoU"]
    print("\n" + " | ".join(f"{h:>12}" for h in header))
    print(" | ".join([f"{'real':>12}"] + [f"{v:12.4f}" for v in ref]))
    for model in ("pix2pix", "spade"):
        mean, std = np.array(results[model]["mean"]), np.array(results[model]["std"])
        print(" | ".join([f"{model:>12}"] + [f"{m:6.4f}±{s:5.4f}" for m, s in zip(mean, std)]))
        print(" | ".join([f"{'  / real':>12}"] + [f"{m / r:12.2f}" for m, r in zip(mean, ref)]))

    print_confusion("REAL images", real_cm)
    for model in ("pix2pix", "spade"):
        print_confusion(model.upper(), np.array(results[model]["confusion_row_norm_mean"]))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"class_names": CLASS_NAMES + ["mIoU"], **results}, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()