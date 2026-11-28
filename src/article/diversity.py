"""Quantify sample diversity: how much do K stochastic samples for ONE mask differ from each other?

For each selected test mask (first --n-masks test images that contain --class-id) generate K samples
in one batch (independent Dropout masks per sample) and report, per model:
  * pairwise L1 between samples (pixel range [0,1]) - diversity;
  * mean per-pixel std across samples, inside the defect region and outside it;
  * L1 between each sample and the real image - fidelity, as a scale for the diversity numbers.
If diversity is tiny compared with the real-image L1, the model largely ignores its noise
(a known cGAN behaviour) and effectively returns one image per mask.

Usage:
    python -m src.article.diversity \
        --pix2pix-ckpt experiments/checkpoints/pix2pix/generator_last.pth \
        --spade-ckpt experiments/checkpoints/spade/generator_epoch0100.pth \
        --class-id 2 --n-masks 40 --k 5
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from src.article.common import generate, get_device, load_generator, load_test_dataset, onehot_to_label


def select_indices(ds, class_id: int, n: int):
    chosen = []
    for i in range(len(ds)):
        if ds[i]["mask"][class_id - 1].sum() > 0:
            chosen.append(i)
            if len(chosen) == n:
                break
    return chosen


@torch.no_grad()
def measure(generator, ds, indices, k, seed, device, amp_gen):
    pair_l1, std_in, std_out, real_l1 = [], [], [], []
    for n, i in enumerate(indices):
        item = ds[i]
        mask = item["mask"].unsqueeze(0).to(device).repeat(k, 1, 1, 1)
        real = ((item["image"].to(device) + 1) / 2)[None]
        defect = (onehot_to_label(item["mask"]) > 0).to(device)  # (H, W)

        fakes = (generate(generator, mask, seed=seed + n, use_amp=amp_gen) + 1) / 2  # (k,3,H,W)
        pair_l1.append(np.mean([(fakes[a] - fakes[b]).abs().mean().item()
                                for a, b in itertools.combinations(range(k), 2)]))
        std_map = fakes.std(dim=0).mean(dim=0)  # (H, W)
        std_in.append(std_map[defect].mean().item() if defect.any() else float("nan"))
        std_out.append(std_map[~defect].mean().item())
        real_l1.append((fakes - real).abs().mean().item())
    return {
        "pairwise_l1_between_samples": float(np.mean(pair_l1)),
        "pixel_std_inside_defect": float(np.nanmean(std_in)),
        "pixel_std_outside_defect": float(np.mean(std_out)),
        "l1_sample_vs_real": float(np.mean(real_l1)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pix2pix-ckpt", required=True)
    parser.add_argument("--spade-ckpt", required=True)
    parser.add_argument("--spade-ngf", type=int, default=32)
    parser.add_argument("--class-id", type=int, default=2)
    parser.add_argument("--n-masks", type=int, default=40)
    parser.add_argument("--k", type=int, default=5, help="samples per mask (lower it if you run out of VRAM)")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--amp-gen", action="store_true")
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--raw-images-dir", default="data/raw/severstal-steel-defect-detection")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--out", default="experiments/article/diversity.json")
    args = parser.parse_args()

    device = get_device()
    ds, _ = load_test_dataset(args.splits_dir, args.raw_images_dir, args.processed_dir)
    indices = select_indices(ds, args.class_id, args.n_masks)
    print(f"{len(indices)} test masks containing class_{args.class_id}, k={args.k}")

    results = {}
    for model, ckpt in (("pix2pix", args.pix2pix_ckpt), ("spade", args.spade_ckpt)):
        generator = load_generator(model, ckpt, device, ngf=args.spade_ngf)
        results[model] = measure(generator, ds, indices, args.k, args.seed, device, args.amp_gen)
        r = results[model]
        r["diversity_relative_to_real_l1"] = r["pairwise_l1_between_samples"] / r["l1_sample_vs_real"]
        print(f"\n{model}:")
        for key, val in r.items():
            print(f"  {key}: {val:.4f}")
        del generator
        torch.cuda.empty_cache()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"class_id": args.class_id, "n_masks": len(indices), "k": args.k, **results}, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()