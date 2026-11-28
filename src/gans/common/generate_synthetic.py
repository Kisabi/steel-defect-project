"""
Generates the synthetic image set of ONE GAN from the shared mask pool
(see src/datasets/make_synthetic_masks.py). One sample per pool mask,
saved as grayscale (R=G=B) PNGs, resumable.

Decisions (see progress_log.md / design discussion):
- Final checkpoints: Pix2Pix generator_last.pth (epoch 100), SPADE
  generator_epoch0100.pth (--ngf 32), StyleGAN2-ADA generator_epoch0055.pth (EMA).
- Inference mode is the same as in compute_fid.py / mask_consistency.py, so the
  images match what FID and mask-consistency evaluated: Pix2Pix and SPADE in
  .train() (Dropout is their only source of diversity), StyleGAN2-ADA in .eval()
  with z drawn inside the generator; fp16 autocast.
- Image conversion: [-1, 1] -> uint8 with the same truncating .byte() as
  compute_fid.py, then RGB -> gray (cv2 luma 0.299/0.587/0.114), saved as 'L' PNG.
  Real Severstal images are exactly gray; SeverstalDataset reads 'L' PNGs as
  3 identical channels, so it needs no change.
- Batch size 1 and a per-mask seed derived from (--seed, variant, rank): the
  Dropout / z / noise draws of a mask do not depend on batching or on which
  other masks were already generated, so an interrupted run can simply be
  restarted (existing files are skipped). Caveats: GPU kernels are not
  guaranteed bit-exact, and SPADE in .train() runs a spectral-norm power
  iteration on every forward (same as in compute_fid.py), so tiny differences
  between runs are possible.
- --limit N takes a NESTED subset: N//3 original masks + the rest paste masks,
  both by increasing `rank` (the same prefix rule that will be used for the
  25/50/75% ratios), useful for a speed test / dry run.

Output (--out-dir, default data/synthetic/<gan>):
    images/<mask_id>.png, manifest.csv, config.json, preview/
manifest.csv = pool manifest rows + image_path (relative to --out-dir),
mask_path (relative to the MASK POOL dir, see config.json "masks_dir"), gan, seed.

Usage (inside the container, from /workspace):
    python -m src.gans.common.generate_synthetic --gan pix2pix --limit 50
    python -m src.gans.common.generate_synthetic --gan pix2pix
    python -m src.gans.common.generate_synthetic --gan spade
    python -m src.gans.common.generate_synthetic --gan stylegan2_ada
"""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

NUM_CLASSES = 4
DEFAULT_CHECKPOINTS = {
    "pix2pix": "experiments/checkpoints/pix2pix/generator_last.pth",
    "spade": "experiments/checkpoints/spade/generator_epoch0100.pth",
    "stylegan2_ada": "experiments/checkpoints/stylegan2_ada/generator_epoch0055.pth",
}
# BGR colours for previews, index = class id (0 = background)
PALETTE = np.array([[0, 0, 0], [0, 0, 255], [0, 255, 0], [255, 128, 0], [0, 255, 255]], dtype=np.uint8)


def get_git_commit_hash() -> str:
    """Short git hash (+ '-dirty' if uncommitted changes), 'unknown' outside a repo."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
        dirty = subprocess.call(["git", "diff", "--quiet"], stderr=subprocess.DEVNULL) != 0
        return f"{commit}-dirty" if dirty else commit
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def load_generator(gan: str, checkpoint: str, ngf: int, device: torch.device) -> torch.nn.Module:
    if gan == "pix2pix":
        from src.gans.pix2pix.generator import build_generator
        generator = build_generator()
    elif gan == "spade":
        from src.gans.spade.generator import build_generator
        generator = build_generator(ngf=ngf)  # must match the checkpoint (trained with ngf=32)
    elif gan == "stylegan2_ada":
        from src.gans.stylegan2_ada.generator import build_generator
        generator = build_generator()
    else:
        raise ValueError(f"Unknown GAN: {gan}")
    generator = generator.to(device)
    generator.load_state_dict(torch.load(checkpoint, map_location=device))
    if gan in ("pix2pix", "spade"):
        generator.train()  # keep Dropout active - their only source of diversity
    else:
        generator.eval()  # StyleGAN2-ADA: diversity comes from z and per-pixel noise
    return generator


def load_mask_onehot(path: Path) -> torch.Tensor:
    """(H, W) label map 0..4 -> (4, H, W) float one-hot of classes 1..4 (same as the GAN datasets)."""
    label_map = np.array(Image.open(path))
    channels = [(label_map == c).astype(np.float32) for c in range(1, NUM_CLASSES + 1)]
    return torch.from_numpy(np.stack(channels, axis=0))


def mask_seed(global_seed: int, variant: str, rank: int) -> int:
    key = (0 if variant == "orig" else 1) * 10_000_000 + int(rank)
    return global_seed * 1_000_000_007 + key


@torch.no_grad()
def generate_gray(generator, mask: torch.Tensor, device: torch.device, seed: int) -> np.ndarray:
    """One sample for one mask -> (H, W) uint8 gray image."""
    torch.manual_seed(seed)  # seeds CPU and all CUDA generators (Dropout / z / noise)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
        fake = generator(mask.unsqueeze(0).to(device))
    # same conversion as compute_fid.py: clamp, scale, truncating .byte()
    rgb = ((fake[0].float().clamp(-1, 1) + 1) / 2 * 255.0).byte().permute(1, 2, 0).cpu().numpy()
    return cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY)


def save_png_atomic(array: np.ndarray, path: Path):
    """Write via a temp file + rename, so an interrupted run never leaves a half-written PNG."""
    tmp = path.with_name(path.stem + ".tmp.png")
    Image.fromarray(array, mode="L").save(tmp)
    os.replace(tmp, path)


def select_rows(pool: pd.DataFrame, limit: int | None) -> pd.DataFrame:
    orig = pool[pool["variant"] == "orig"].sort_values("rank")
    paste = pool[pool["variant"] == "paste"].sort_values("rank")
    if limit is not None:
        n_orig = limit // 3
        orig, paste = orig.head(n_orig), paste.head(limit - n_orig)
    return pd.concat([orig, paste], ignore_index=True)


def save_preview(path: Path, mask_path: Path, image_path: Path):
    """Top: mask (class colours). Bottom: generated gray image."""
    label_map = np.array(Image.open(mask_path))
    img = cv2.imread(str(image_path))  # gray PNG -> 3 identical channels
    sheet = np.concatenate([PALETTE[label_map], np.full((6, img.shape[1], 3), 128, np.uint8), img], axis=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), sheet)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gan", type=str, required=True, choices=sorted(DEFAULT_CHECKPOINTS))
    p.add_argument("--checkpoint", type=str, default=None, help="Default: the final checkpoint of the chosen GAN.")
    p.add_argument("--ngf", type=int, default=32, help="SPADE only; must match the checkpoint.")
    p.add_argument("--masks-dir", type=str, default="data/synthetic/masks_v1")
    p.add_argument("--out-dir", type=str, default=None, help="Default: data/synthetic/<gan>")
    p.add_argument("--limit", type=int, default=None,
                   help="Nested subset of N masks (N//3 orig + rest paste, by rank) - for dry runs.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--preview-n", type=int, default=8, help="Mask|sample preview sheets for the first N masks.")
    args = p.parse_args()

    masks_dir = Path(args.masks_dir)
    out_dir = Path(args.out_dir or f"data/synthetic/{args.gan}")
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.checkpoint or DEFAULT_CHECKPOINTS[args.gan]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    pool = pd.read_csv(masks_dir / "manifest.csv")
    rows = select_rows(pool, args.limit)
    print(f"Pool: {len(pool)} masks | selected: {len(rows)} "
          f"({(rows['variant'] == 'orig').sum()} orig + {(rows['variant'] == 'paste').sum()} paste)")

    generator = load_generator(args.gan, checkpoint, args.ngf, device)
    print(f"Loaded {args.gan} generator: {checkpoint}")

    seeds = [mask_seed(args.seed, r.variant, r.rank) for r in rows.itertuples()]
    n_new = n_skipped = 0
    t0 = time.time()
    for i, row in enumerate(rows.itertuples()):
        out_path = images_dir / f"{row.mask_id}.png"
        if out_path.exists() and out_path.stat().st_size > 0:
            n_skipped += 1
            continue
        mask = load_mask_onehot(masks_dir / row.mask_path)
        save_png_atomic(generate_gray(generator, mask, device, seeds[i]), out_path)
        n_new += 1
        if n_new % 200 == 0:
            speed = n_new / (time.time() - t0)
            left = len(rows) - n_skipped - n_new
            print(f"  {n_new} generated ({n_skipped} skipped) | {speed:.2f} img/s | ETA {left / speed / 60:.1f} min")
    elapsed = time.time() - t0
    speed = n_new / elapsed if n_new else 0.0
    print(f"Done: {n_new} generated, {n_skipped} skipped, {elapsed / 60:.1f} min"
          + (f" ({speed:.2f} img/s)" if n_new else ""))

    # manifest only lists images that really exist (an interrupted run can be completed by re-running)
    exists = [(images_dir / f"{m}.png").exists() for m in rows["mask_id"]]
    out_rows = rows.copy()
    out_rows["image_path"] = [f"images/{m}.png" for m in rows["mask_id"]]
    out_rows["gan"] = args.gan
    out_rows["seed"] = seeds
    missing = len(out_rows) - sum(exists)
    if missing:
        print(f"WARNING: {missing} selected masks have no image yet - re-run to finish")
    out_rows = out_rows[exists]
    out_rows.to_csv(out_dir / "manifest.csv", index=False)

    for row in rows.head(args.preview_n).itertuples():
        if (images_dir / f"{row.mask_id}.png").exists():
            save_preview(out_dir / "preview" / f"{row.mask_id}.png", masks_dir / row.mask_path,
                         images_dir / f"{row.mask_id}.png")

    cfg_path = out_dir / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {"runs": []}
    cfg.update({
        "gan": args.gan, "checkpoint": checkpoint, "ngf": args.ngf if args.gan == "spade" else None,
        "masks_dir": str(masks_dir), "seed": args.seed, "git_commit": get_git_commit_hash(),
        "n_images": int(len(out_rows)),
    })
    cfg["runs"].append({"limit": args.limit, "n_generated": n_new, "n_skipped": n_skipped,
                        "seconds": round(elapsed, 1), "img_per_s": round(speed, 3)})
    cfg_path.write_text(json.dumps(cfg, indent=2))
    print(f"Wrote {out_dir / 'manifest.csv'} ({len(out_rows)} rows)")


if __name__ == "__main__":
    main()