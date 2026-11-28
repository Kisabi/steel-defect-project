"""Empirically check what target_fraction means in build_class_weighted_sampler.

Prints, for the train split:
  * how many train images contain the target class and their natural share under uniform sampling;
  * the share of target-class images among the indices the weighted sampler actually yields
    (averaged over several passes), and how many distinct target images are drawn per pass.

Usage (inside the container, from /workspace):
    python -m src.article.check_sampler --class-id 2 --target-fraction 0.15
"""

import argparse
from pathlib import Path

import pandas as pd

from src.gans.pix2pix.dataset import Pix2PixSteelDataset, build_class_weighted_sampler, get_class_image_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--class-id", type=int, default=2)
    parser.add_argument("--target-fraction", type=float, default=0.15)
    parser.add_argument("--n-passes", type=int, default=10)
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--raw-images-dir", default="data/raw/severstal-steel-defect-detection")
    parser.add_argument("--processed-dir", default="data/processed")
    args = parser.parse_args()

    csv_path = f"{args.splits_dir}/train.csv"
    ds = Pix2PixSteelDataset(split_csv=csv_path, images_root=args.raw_images_dir, masks_root=args.processed_dir)
    stems = [Path(str(i)).stem for i in pd.read_csv(csv_path)["image_id"]]
    assert len(stems) == len(ds)

    target_ids = get_class_image_ids(f"{args.raw_images_dir}/train.csv", class_id=args.class_id)
    target = {Path(str(i)).stem for i in target_ids}
    is_target = [s in target for s in stems]

    n_target = sum(is_target)
    print(f"train images: {len(ds)}, containing class_{args.class_id}: {n_target} "
          f"-> natural share under uniform sampling: {n_target / len(ds):.4f}")

    sampler = build_class_weighted_sampler(
        ds, target_ids, target_fraction=args.target_fraction, class_label=f"class_{args.class_id}"
    )
    shares, distinct = [], []
    for _ in range(args.n_passes):
        idx = list(sampler)
        shares.append(sum(is_target[i] for i in idx) / len(idx))
        distinct.append(len({i for i in idx if is_target[i]}))
    print(f"sampler yields {len(idx)} indices per pass")
    print(f"empirical share of class_{args.class_id} images per pass (mean of {args.n_passes}): "
          f"{sum(shares) / len(shares):.4f}  (requested target_fraction={args.target_fraction})")
    print(f"distinct class_{args.class_id} images drawn per pass: {sum(distinct) / len(distinct):.1f} of {n_target}")


if __name__ == "__main__":
    main()