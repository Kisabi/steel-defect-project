"""Generate and save samples for the chosen figure cases (both models, K seeds each).

Output layout under --out-dir:
    real/<stem>.png, labels/<stem>.png (values 0-4),
    pix2pix/<stem>_s<k>.png, spade/<stem>_s<k>.png

Samples are produced one image at a time (batch size 1) with seed = --seed + k,
so each file is reproducible independently of the other cases.

Usage:
    python -m src.article.generate_samples \
        --pix2pix-ckpt experiments/checkpoints/pix2pix/generator_last.pth \
        --spade-ckpt experiments/checkpoints/spade/generator_epoch0100.pth
"""

import argparse
import json
from pathlib import Path

import cv2
import torch

from src.article.common import (
    generate, get_device, load_generator, load_test_dataset, onehot_to_label, to_uint8_rgb,
)


def write_rgb(path: Path, rgb):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="experiments/article/figure_cases.json")
    parser.add_argument("--pix2pix-ckpt", required=True)
    parser.add_argument("--spade-ckpt", required=True)
    parser.add_argument("--spade-ngf", type=int, default=32)
    parser.add_argument("--n-samples", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--include-extra", action="store_true", help="also generate the appendix cases")
    parser.add_argument("--out-dir", default="experiments/article/samples")
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--raw-images-dir", default="data/raw/severstal-steel-defect-detection")
    parser.add_argument("--processed-dir", default="data/processed")
    args = parser.parse_args()

    device = get_device()
    out_dir = Path(args.out_dir)
    spec = json.loads(Path(args.cases).read_text())
    cases = spec["cases"] + (spec["extra"] if args.include_extra else [])

    ds, _ = load_test_dataset(args.splits_dir, args.raw_images_dir, args.processed_dir)

    # real images and label maps (once)
    for case in cases:
        item = ds[case["index"]]
        stem = Path(case["image_id"]).stem
        write_rgb(out_dir / "real" / f"{stem}.png", to_uint8_rgb(item["image"]))
        label = onehot_to_label(item["mask"]).numpy().astype("uint8")
        (out_dir / "labels").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / "labels" / f"{stem}.png"), label)

    for model, ckpt in (("pix2pix", args.pix2pix_ckpt), ("spade", args.spade_ckpt)):
        generator = load_generator(model, ckpt, device, ngf=args.spade_ngf)
        for case in cases:
            stem = Path(case["image_id"]).stem
            mask = ds[case["index"]]["mask"].unsqueeze(0).to(device)
            for k in range(args.n_samples):
                fake = generate(generator, mask, seed=args.seed + k)[0]
                write_rgb(out_dir / model / f"{stem}_s{k}.png", to_uint8_rgb(fake))
        print(f"{model}: {len(cases)} cases x {args.n_samples} samples done")
        del generator
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()