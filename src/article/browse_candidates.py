"""Contact sheets for MANUAL case selection: candidates per class, real vs Pix2Pix vs SPADE.

For every class, N random test images that pass the visibility filter (class visible in a 256-px
window, and - unless --any-dominance - dominant among defect classes) are shown as 256x256 crops:
rows = real / Pix2Pix / SPADE (thin ring around the mask region), columns = candidates.
Each column is labelled with the test index and image id; use those ids with set_cases.py.

The generated sample shown here uses --sample-seed (default 1234), which is exactly what
generate_samples.py produces for sample 0 with its default seed, so the final figure will look
the same as the chosen column.

Disclose in the paper that the illustrative cases were picked manually from N candidates;
all quantitative metrics are computed on the full test split and do not depend on this choice.

Usage:
    python -m src.article.browse_candidates \
        --pix2pix-ckpt experiments/checkpoints/pix2pix/generator_last.pth \
        --spade-ckpt experiments/checkpoints/spade/generator_epoch0100.pth \
        --n-per-class 8 --seed 7
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.article.common import (  # noqa: E402
    CLASS_IDS, generate, get_device, load_generator, load_test_dataset, onehot_to_label, to_uint8_rgb,
)
from src.article.make_figures import CROP, draw_ring, window_x0  # noqa: E402


def scan(ds):
    """Per-class total pixels and pixels inside the best CROP-wide window, for every test image."""
    counts = np.zeros((len(ds), 4), dtype=np.int64)
    win = np.zeros((len(ds), 4), dtype=np.int64)
    for i in range(len(ds)):
        mask = ds[i]["mask"]
        counts[i] = mask.sum(dim=(1, 2)).long().numpy()
        cols = mask.sum(dim=1).long().numpy()
        cs = np.concatenate([np.zeros((4, 1), dtype=np.int64), np.cumsum(cols, axis=1)], axis=1)
        win[i] = (cs[:, CROP:] - cs[:, :-CROP]).max(axis=1)
    return counts, win


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pix2pix-ckpt", required=True)
    parser.add_argument("--spade-ckpt", required=True)
    parser.add_argument("--spade-ngf", type=int, default=32)
    parser.add_argument("--class-ids", type=int, nargs="+", default=list(CLASS_IDS))
    parser.add_argument("--n-per-class", type=int, default=8)
    parser.add_argument("--min-window-px", type=int, default=1500)
    parser.add_argument("--any-dominance", action="store_true",
                        help="do not require the class to be the dominant defect class of the image")
    parser.add_argument("--seed", type=int, default=7, help="seed of the candidate draw (change for new candidates)")
    parser.add_argument("--sample-seed", type=int, default=1234)
    parser.add_argument("--out-dir", default="experiments/article/candidates")
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--raw-images-dir", default="data/raw/severstal-steel-defect-detection")
    parser.add_argument("--processed-dir", default="data/processed")
    args = parser.parse_args()

    device = get_device()
    ds, ids = load_test_dataset(args.splits_dir, args.raw_images_dir, args.processed_dir)
    counts, win = scan(ds)
    rng = np.random.default_rng(args.seed)
    generators = {
        "pix2pix": load_generator("pix2pix", args.pix2pix_ckpt, device),
        "spade": load_generator("spade", args.spade_ckpt, device, ngf=args.spade_ngf),
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for c in args.class_ids:
        col, wcol = counts[:, c - 1], win[:, c - 1]
        ok = wcol >= args.min_window_px
        if not args.any_dominance:
            ok &= (col > 0) & (col == counts.max(axis=1))
        pool = np.where(ok)[0]
        if len(pool) == 0:
            print(f"class_{c}: no candidates (try --any-dominance or lower --min-window-px)")
            continue
        picks = sorted(int(i) for i in rng.choice(pool, size=min(args.n_per_class, len(pool)), replace=False))

        n = len(picks)
        fig, axes = plt.subplots(3, n, figsize=(1.7 * n + 0.7, 1.7 * 3 + 0.5), squeeze=False)
        print(f"\nclass_{c}: {len(pool)} eligible, showing {n}")
        for j, idx in enumerate(picks):
            item = ds[idx]
            label = onehot_to_label(item["mask"]).numpy().astype(np.uint8)
            x0 = window_x0(label, c)
            mask = item["mask"].unsqueeze(0).to(device)
            panels = [to_uint8_rgb(item["image"])]
            for model in ("pix2pix", "spade"):
                panels.append(to_uint8_rgb(generate(generators[model], mask, seed=args.sample_seed)[0]))
            for r, img in enumerate(panels):
                ax = axes[r, j]
                ax.imshow(draw_ring(img, label)[:, x0:x0 + CROP])
                ax.set_xticks([])
                ax.set_yticks([])
            axes[0, j].set_title(f"#{idx}\n{Path(ids[idx]).stem}", fontsize=5)
            print(f"  #{idx}: {ids[idx]}  window_px={int(wcol[idx])}")
        for r, name in enumerate(("Реальне", "Pix2Pix", "SPADE")):
            axes[r, 0].set_ylabel(name, fontsize=7)
        fig.subplots_adjust(wspace=0.03, hspace=0.03)
        path = out_dir / f"candidates_class_{c}.png"
        fig.savefig(path, dpi=220, bbox_inches="tight")
        plt.close(fig)
        print(f"  saved {path}")


if __name__ == "__main__":
    main()