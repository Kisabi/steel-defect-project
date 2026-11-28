"""Data-driven figures for chapters 2 and 3 that are not plain charts.

  python make_figures_2_3.py fig2_2     # Fig. 2.2: real images with their masks, one example per class
  python make_figures_2_3.py fig3_2     # Fig. 3.2: one mask -> (real) / Pix2Pix / SPADE / StyleGAN2-ADA

Run from /workspace inside the container (paths below are the project defaults).
Fig. 2.7 needs no code: take a sheet from data/synthetic/masks_v1/preview/pXXXXXX.png
(top = recipient mask, bottom = result, old pixels dimmed, pasted ones bright).
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

# same colours as the mask-pool previews (class id -> RGB)
PALETTE = np.array([[0, 0, 0], [255, 0, 0], [0, 255, 0], [0, 128, 255], [255, 255, 0]], dtype=np.uint8)
CLASS_NAMES = ["фон", "клас 1", "клас 2", "клас 3", "клас 4"]


def colour(mask):
    return PALETTE[mask]


def overlay(img_gray, mask, alpha=0.6):
    rgb = np.stack([img_gray] * 3, axis=-1).astype(np.float32)
    col = PALETTE[mask].astype(np.float32)
    m = (mask > 0)[..., None]
    return np.where(m, (1 - alpha) * rgb + alpha * col, rgb).astype(np.uint8)


# ------------------------------------------------------------------ Fig 2.2
def fig2_2(a):
    df = pd.read_csv(Path(a.splits_dir) / f"{a.split}.csv").head(a.scan_n)
    raw, proc = Path(a.raw_images_dir), Path(a.processed_dir)
    cand = {c: [] for c in range(1, 5)}
    for _, r in df.iterrows():
        m = np.array(Image.open(proc / r["mask_path"]))
        present = [c for c in range(1, 5) if (m == c).any()]
        if len(present) == 1:  # an image with a single defect class is the clearest example
            cand[present[0]].append((int((m == present[0]).sum()), r))
    fig, axes = plt.subplots(8, 1, figsize=(9, 11))
    for k, c in enumerate(range(1, 5)):
        if not cand[c]:
            raise SystemExit(f"no single-class example for class {c} in the first {a.scan_n} rows; raise --scan-n")
        cand[c].sort(key=lambda t: t[0])
        r = cand[c][len(cand[c]) // 2][1]  # median-sized defect
        img = np.array(Image.open(raw / r["image_path"]).convert("L"))
        m = np.array(Image.open(proc / r["mask_path"]))
        axes[2 * k].imshow(img, cmap="gray", aspect="auto", vmin=0, vmax=255)
        axes[2 * k].set_ylabel(f"{CLASS_NAMES[c]}\nзображення", fontsize=8)
        axes[2 * k + 1].imshow(colour(m), aspect="auto")
        axes[2 * k + 1].set_ylabel("маска", fontsize=8)
        print(f"class {c}: {r['image_id']}")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    handles = [plt.Rectangle((0, 0), 1, 1, color=PALETTE[c] / 255) for c in range(5)]
    fig.legend(handles, CLASS_NAMES, loc="lower center", ncol=5, fontsize=8)
    plt.tight_layout(rect=(0, 0.03, 1, 1)); plt.savefig("fig2_2.png", dpi=300)


# ------------------------------------------------------------------ Fig 3.2
def fig3_2(a):
    gans = [("Pix2Pix", a.pix2pix_dir), ("SPADE", a.spade_dir), ("StyleGAN2-ADA", a.stylegan_dir)]
    gdirs = {n: Path(p) for n, p in gans}
    cfg = json.loads((gdirs["Pix2Pix"] / "config.json").read_text())
    masks_dir = Path(cfg["masks_dir"])
    mm = pd.read_csv(masks_dir / "manifest.csv")
    mm = mm[mm["variant"] == a.variant].sort_values("rank")
    # rows: one mask with class_2, one with class_3 only (override with --ranks)
    if a.ranks:
        rows = [mm[mm["rank"] == int(r)].iloc[0] for r in a.ranks]
    else:
        rows = [mm[mm["has_c2"] == 1].iloc[a.skip], mm[(mm["has_c2"] == 0) & (mm["has_c3"] == 1)].iloc[a.skip]]
    gm = {n: pd.read_csv(p / "manifest.csv").set_index("mask_id") for n, p in gdirs.items()}
    show_real = a.variant == "orig"
    if show_real:
        tr = pd.read_csv(Path(a.splits_dir) / "train.csv").set_index("image_id")
    ncol = 5 if show_real else 4
    fig, axes = plt.subplots(len(rows), ncol, figsize=(2.6 * ncol, 2.0 * len(rows)), squeeze=False)
    for i, r in enumerate(rows):
        mid = r["mask_id"]
        mask = np.array(Image.open(masks_dir / r["mask_path"]))
        xs = np.where((mask > 0).any(axis=0))[0]
        cx = int(xs.mean()) if len(xs) else mask.shape[1] // 2
        x0 = int(np.clip(cx - a.crop // 2, 0, mask.shape[1] - a.crop)); sl = slice(x0, x0 + a.crop)
        panels = [("маска", colour(mask)[:, sl])]
        if show_real:
            p = Path(a.raw_images_dir) / tr.loc[r["recipient_image_id"], "image_path"]
            panels.append(("реальне", np.array(Image.open(p).convert("L"))[:, sl]))
        for n, gd in gdirs.items():
            im = np.array(Image.open(gd / gm[n].loc[mid, "image_path"]).convert("L"))
            panels.append((n, im[:, sl]))
        for j, (t, im) in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(im, cmap=None if im.ndim == 3 else "gray", vmin=0, vmax=255)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(t, fontsize=9)
    plt.tight_layout(); plt.savefig("fig3_2.png", dpi=300)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["fig2_2", "fig3_2"])
    ap.add_argument("--splits-dir", default="data/splits")
    ap.add_argument("--raw-images-dir", default="data/raw/severstal-steel-defect-detection")
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--split", default="train")
    ap.add_argument("--scan-n", type=int, default=1500, help="fig2_2: how many manifest rows to scan")
    ap.add_argument("--pix2pix-dir", default="data/synthetic/pix2pix")
    ap.add_argument("--spade-dir", default="data/synthetic/spade")
    ap.add_argument("--stylegan-dir", default="data/synthetic/stylegan2_ada")
    ap.add_argument("--variant", choices=["orig", "paste"], default="paste",
                    help="paste = new mask layouts the GANs never saw (no real image); orig = training masks + real image")
    ap.add_argument("--ranks", nargs="*", help="fig3_2: explicit mask ranks (one row each)")
    ap.add_argument("--skip", type=int, default=0, help="fig3_2: take the N-th matching mask instead of the first")
    ap.add_argument("--crop", type=int, default=400, help="fig3_2: window width around the defect, px")
    args = ap.parse_args()
    {"fig2_2": fig2_2, "fig3_2": fig3_2}[args.which](args)