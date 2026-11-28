"""
Scores every synthetic image of one or more GAN folders with the frozen baseline
U-Net ("judge"): how well does the generated image agree with the mask it was
generated from, plus a few image statistics. Nothing is filtered here - this only
writes the numbers the later quantile filter will use.

Judge input = the gray PNGs exactly as saved to disk (ImageNet normalisation,
fp16 autocast, same as evaluate.py). The U-Net is built with
encoder_weights=None (the checkpoint contains all weights), so no download is needed.

Per image (scores.csv, keyed by mask_id; the manifest is not touched):
  rec_c1..rec_c4  tolerant recall at d px: share of the mask's class-c pixels that
                  have a predicted class-c pixel within d px (empty if class c is
                  not in the mask)
  rec_any         the same for "any defect class" (class identity ignored)
  prec_any        share of predicted defect pixels within d px of a mask defect pixel
                  (empty if nothing was predicted) - catches invented defects
  score_macro     mean of rec_c over the classes present in the mask. Intended
                  filter score: rec_any is pixel-weighted and dominated by large
                  class_3/class_4 regions, so thin class_2 lines would barely count.
  mean_gray, std_gray, frac_dark (share of pixels < 20)
  mean_far        mean gray further than --far px from any mask defect
  defect_contrast mean gray inside the mask minus mean gray in the ring
                  (5 px < distance <= --far px), signed

scores_summary.json: means per class and quantiles of score_macro for
all / orig / paste / has_c2 groups, plus the settings used.

Caveat for interpretation: the GANs were trained on these exact train image-mask
pairs, so orig-vs-paste differences mix memorisation and novelty of the mask
composition.

Usage (inside the container, from /workspace):
    python -m src.gans.common.score_synthetic \
        --gan-dirs data/synthetic/pix2pix data/synthetic/spade data/synthetic/stylegan2_ada
    python -m src.gans.common.score_synthetic --gan-dirs data/synthetic/pix2pix --limit 200   # dry run
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

NUM_CLASSES_SEG = 5  # background + 4 defect classes (must match the baseline U-Net)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32) * 255.0
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32) * 255.0
SCORE_COLUMNS = [
    "rec_c1", "rec_c2", "rec_c3", "rec_c4", "rec_any", "prec_any", "score_macro",
    "mean_gray", "std_gray", "frac_dark", "mean_far", "defect_contrast",
]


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


def dist_to(mask_bool: np.ndarray):
    """Distance (px) from every pixel to the nearest True pixel; None if there is none."""
    if not mask_bool.any():
        return None
    return cv2.distanceTransform((~mask_bool).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5)


def compute_scores(pred: np.ndarray, label: np.ndarray, gray: np.ndarray,
                   d: float = 10, far: float = 25, ring_near: float = 5) -> dict:
    """pred/label: (H, W) class ids 0..4 (prediction / generating mask); gray: (H, W) uint8."""
    out = {}
    recs = []
    for c in range(1, NUM_CLASSES_SEG):
        gt_c = label == c
        if not gt_c.any():
            out[f"rec_c{c}"] = np.nan
            continue
        dist = dist_to(pred == c)
        rec = 0.0 if dist is None else float((dist[gt_c] <= d).mean())
        out[f"rec_c{c}"] = rec
        recs.append(rec)
    out["score_macro"] = float(np.mean(recs)) if recs else np.nan

    gt_any, pred_any = label > 0, pred > 0
    dist_pred = dist_to(pred_any)
    dist_gt = dist_to(gt_any)
    if dist_gt is None:  # mask without defects (not expected in the pool)
        out["rec_any"] = out["prec_any"] = np.nan
    else:
        out["rec_any"] = 0.0 if dist_pred is None else float((dist_pred[gt_any] <= d).mean())
        out["prec_any"] = np.nan if dist_pred is None else float((dist_gt[pred_any] <= d).mean())

    g = gray.astype(np.float32)
    out["mean_gray"] = float(g.mean())
    out["std_gray"] = float(g.std())
    out["frac_dark"] = float((gray < 20).mean())
    out["mean_far"] = out["defect_contrast"] = np.nan
    if dist_gt is not None:
        far_region = dist_gt > far
        if far_region.any():
            out["mean_far"] = float(g[far_region].mean())
        ring = (dist_gt > ring_near) & (dist_gt <= far)
        if ring.any():
            out["defect_contrast"] = float(g[gt_any].mean() - g[ring].mean())
    return out


class ScoreDataset(Dataset):
    def __init__(self, image_paths, mask_paths):
        self.image_paths = image_paths
        self.mask_paths = mask_paths

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imread(str(self.image_paths[i])), cv2.COLOR_BGR2RGB)
        label = np.array(Image.open(self.mask_paths[i]))
        gray = img[..., 0].copy()  # saved images are gray (R=G=B)
        x = ((img.astype(np.float32) - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)
        return torch.from_numpy(x), torch.from_numpy(label), torch.from_numpy(gray)


def load_judge(checkpoint: str, device: torch.device) -> torch.nn.Module:
    model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=NUM_CLASSES_SEG)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    return model.to(device).eval()


def r4(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 4)


def summarize_group(df: pd.DataFrame) -> dict:
    out = {"n": int(len(df))}
    if len(df) == 0:
        return out
    q = df["score_macro"].quantile([0.1, 0.25, 0.5, 0.75, 0.9])
    out["score_macro_mean"] = r4(df["score_macro"].mean())
    out["score_macro_quantiles"] = {str(k): r4(v) for k, v in q.items()}
    out["rec_any_mean"] = r4(df["rec_any"].mean())
    out["prec_any_mean"] = r4(df["prec_any"].mean())
    for c in range(1, NUM_CLASSES_SEG):
        col = df[f"rec_c{c}"].dropna()
        out[f"class_{c}"] = {
            "n_masks": int(len(col)),
            "rec_mean": r4(col.mean()) if len(col) else None,
            "frac_rec_ge_0.5": r4((col >= 0.5).mean()) if len(col) else None,
        }
    for k in ("mean_gray", "std_gray", "frac_dark", "mean_far", "defect_contrast"):
        out[k] = r4(df[k].mean())
    return out


def score_gan_dir(gan_dir: Path, model, device, args) -> dict:
    cfg = json.loads((gan_dir / "config.json").read_text())
    masks_dir = Path(cfg["masks_dir"])
    manifest = pd.read_csv(gan_dir / "manifest.csv")
    if args.limit is not None:
        manifest = manifest.head(args.limit)
    print(f"\n=== {cfg['gan']}: scoring {len(manifest)} images ({gan_dir}) ===")

    ds = ScoreDataset([gan_dir / p for p in manifest["image_path"]], [masks_dir / p for p in manifest["mask_path"]])
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                        pin_memory=device.type == "cuda")
    rows = []
    t0 = time.time()
    with torch.no_grad():
        for x, label, gray in loader:
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(x.to(device))
            preds = logits.argmax(dim=1).cpu().numpy()
            for b in range(len(preds)):
                rows.append(compute_scores(preds[b], label[b].numpy(), gray[b].numpy(), args.d, args.far))
            if len(rows) % 2000 < args.batch_size:
                print(f"  {len(rows)}/{len(manifest)} ({len(rows) / (time.time() - t0):.1f} img/s)")

    scores = pd.DataFrame(rows, columns=SCORE_COLUMNS)  # loader order == manifest order (shuffle=False)
    scores.insert(0, "variant", manifest["variant"].to_numpy())
    scores.insert(0, "mask_id", manifest["mask_id"].to_numpy())
    scores.to_csv(gan_dir / "scores.csv", index=False)

    merged = scores.copy()
    merged["has_c2"] = manifest["has_c2"].to_numpy()
    groups = {
        "all": merged,
        "orig": merged[merged["variant"] == "orig"],
        "paste": merged[merged["variant"] == "paste"],
        "has_c2": merged[merged["has_c2"] == 1],
    }
    summary = {
        "meta": {"gan": cfg["gan"], "unet_checkpoint": args.unet_checkpoint, "d": args.d, "far": args.far,
                 "n_scored": int(len(scores)), "git_commit": get_git_commit_hash()},
        **{k: summarize_group(v) for k, v in groups.items()},
    }
    (gan_dir / "scores_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"  done in {(time.time() - t0) / 60:.1f} min -> {gan_dir / 'scores.csv'}")
    print(f"  {'group':7s} {'n':>6s} {'macro':>6s} {'c1':>6s} {'c2':>6s} {'c3':>6s} {'c4':>6s} "
          f"{'any':>6s} {'prec':>6s} {'gray':>6s} {'far':>6s} {'contr':>6s}")
    fmt = lambda v: "   n/a" if v is None else f"{v:6.3f}"
    for name in groups:
        s = summary[name]
        if s["n"] == 0:
            continue
        print(f"  {name:7s} {s['n']:6d} {fmt(s['score_macro_mean'])} "
              + " ".join(fmt(s[f'class_{c}']['rec_mean']) for c in range(1, 5))
              + f" {fmt(s['rec_any_mean'])} {fmt(s['prec_any_mean'])} {fmt(s['mean_gray'])[:6]:>6s} "
              f"{fmt(s['mean_far'])[:6]:>6s} {fmt(s['defect_contrast'])[:6]:>6s}")
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gan-dirs", type=str, nargs="+", required=True,
                   help="Synthetic folders made by generate_synthetic.py, e.g. data/synthetic/pix2pix")
    p.add_argument("--unet-checkpoint", type=str, default="experiments/checkpoints/unet_baseline/best.pth")
    p.add_argument("--d", type=float, default=10, help="Tolerance in px for recall/precision")
    p.add_argument("--far", type=float, default=25, help="Distance (px) from defects counted as 'far' / ring outer edge")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=None, help="Score only the first N manifest rows (dry run)")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model = load_judge(args.unet_checkpoint, device)
    print(f"Loaded judge: {args.unet_checkpoint}")
    for gan_dir in args.gan_dirs:
        score_gan_dir(Path(gan_dir), model, device, args)


if __name__ == "__main__":
    main()