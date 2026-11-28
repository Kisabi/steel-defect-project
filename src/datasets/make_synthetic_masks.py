"""
Builds the pool of conditioning masks used to generate synthetic steel-defect
images (one shared pool for all three GANs, so GAN comparisons run on the
same masks).

Pool = original TRAIN masks (copied as-is) + cut-paste augmented masks:
defect instances are cut out of donor train masks and pasted into other train
masks (recipients). Only train masks are ever used (no val/test leakage).

Why cut-paste (see progress_log.md): synthetic images from the plain train
masks would be near-copies of what the GANs memorised, and several samples of
one mask are near-duplicates (low per-mask diversity of Pix2Pix/SPADE). New
masks add new defect placements/co-occurrences. Note that this does NOT add
new defect SHAPES: class_2 has only ~160 donor images in train.

Pasting rules
- Instances: 8-connected components of one class; fragments closer than
  --merge-gap px are merged into one instance (a defect is often split).
  Instances smaller than --min-area px are dropped.
- 1..--max-pasted instances per recipient. With probability q (calibrated so
  that --class2-share of the WHOLE pool contains class_2) the first pasted
  instance is a class_2 one; all other pasted instances are class 1/3/4,
  drawn proportionally to their instance counts among donors.
- Position: x uniform over the full width, y = donor's y +- --y-jitter
  (the vertical position is tied to the strip edges, so it is kept).
  Instance is mirrored horizontally with p=0.5 (the GANs were trained with
  hflip, vertical flip would be out of distribution).
- No overlap: pasted pixels must stay --margin px away from any existing
  defect pixel (so the "higher class id wins" rule never has to fire).
- Safeguard: total defect area of a mask <= 99th percentile of real train masks.
- Donor image != recipient image. If no valid placement is found within
  --max-tries, the whole mask is re-drawn (new recipient), up to
  --max-mask-attempts times.

Determinism: paste mask #i uses its own RNG seeded with (seed, i), so the pool
can be extended later (--extend) without changing any existing mask.
Strata for nested subsets (25% in 50% in 75%): take a prefix by `rank` inside
each variant (orig: 1/3, paste: 2/3 of any subset).

Output (--out-dir):
    config.json, manifest.csv, stats.json, masks/{o,p}XXXXXX.png, preview/

Usage (inside the container, from /workspace):
    python -m src.datasets.make_synthetic_masks
    python -m src.datasets.make_synthetic_masks --n-paste 200 --preview-n 4 --out-dir /tmp/masks_test
    python -m src.datasets.make_synthetic_masks --extend --n-paste 4000   # append more paste masks
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

NUM_CLASSES = 4
# generation parameters that must stay identical when a pool is extended
GEN_KEYS = [
    "seed", "class2_share", "max_pasted", "min_area", "merge_gap",
    "margin", "y_jitter", "max_tries", "max_mask_attempts",
]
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


def load_label_map(path: Path) -> np.ndarray:
    """(H, W) uint8 label map with values 0..4."""
    return np.array(Image.open(path))


def odd_kernel(size: int) -> np.ndarray:
    size = max(3, int(size) | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def extract_instances(label_map: np.ndarray, image_id: str, merge_gap: int, min_area: int) -> list[dict]:
    """Cut every defect instance (merged fragments of one class) out of a label map."""
    instances = []
    kernel = odd_kernel(merge_gap)
    for c in range(1, NUM_CLASSES + 1):
        binary = label_map == c
        if not binary.any():
            continue
        # dilation is used only to GROUP nearby fragments; pixels stay the original ones
        grouped = cv2.dilate(binary.astype(np.uint8), kernel)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
        for g in range(1, n):
            x, y, w, h = (int(v) for v in stats[g, :4])
            sub = binary[y:y + h, x:x + w] & (labels[y:y + h, x:x + w] == g)
            area = int(sub.sum())
            if area < min_area:
                continue
            ys, xs = np.nonzero(sub)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            instances.append({
                "image_id": image_id,
                "cls": c,
                "y0": y + int(y0),
                "x0": x + int(x0),
                "crop": sub[y0:y1, x0:x1].copy(),
                "area": area,
            })
    return instances


def scan_train(df: pd.DataFrame, processed_dir: Path, merge_gap: int, min_area: int):
    """Pass over all train masks: per-class areas + donor instance library."""
    donors = {c: [] for c in range(1, NUM_CLASSES + 1)}
    areas = np.zeros((len(df), NUM_CLASSES), dtype=np.int64)
    shape = None
    for i, row in enumerate(df.itertuples(index=False)):
        lm = load_label_map(processed_dir / row.mask_path)
        if shape is None:
            shape = lm.shape
        elif lm.shape != shape:
            raise ValueError(f"Mask {row.mask_path} has shape {lm.shape}, expected {shape}")
        areas[i] = np.bincount(lm.ravel(), minlength=NUM_CLASSES + 1)[1:NUM_CLASSES + 1]
        for inst in extract_instances(lm, row.image_id, merge_gap, min_area):
            donors[inst["cls"]].append(inst)
        if (i + 1) % 1000 == 0:
            print(f"  scanned {i + 1}/{len(df)} train masks")
    return donors, areas, shape


class Context:
    """Everything the per-mask generator needs (read-only after construction)."""

    def __init__(self, args, df, processed_dir, donors, shape, area_cap, q):
        self.args = args
        self.df = df
        self.processed_dir = processed_dir
        self.donors = donors
        self.shape = shape
        self.area_cap = area_cap
        self.q = q
        self.margin_kernel = odd_kernel(2 * args.margin + 1)
        # classes pasted besides the forced class_2: proportional to donor instance counts
        self.other_classes = [c for c in (1, 3, 4) if len(donors[c]) > 0]
        counts = np.array([len(donors[c]) for c in self.other_classes], dtype=np.float64)
        self.other_p = counts / counts.sum()


def try_place(out: np.ndarray, cls: int, recipient_id: str, rng, ctx: Context):
    """Paste one random donor instance of class `cls` into `out` (in place). None if no valid spot."""
    a = ctx.args
    H, W = ctx.shape
    pool = ctx.donors[cls]
    if not pool:
        return None
    defect = out > 0
    forbidden = cv2.dilate(defect.astype(np.uint8), ctx.margin_kernel).astype(bool)
    total_area = int(defect.sum())

    for _ in range(a.max_tries):
        inst = pool[int(rng.integers(len(pool)))]
        if inst["image_id"] == recipient_id:
            continue
        flip = bool(rng.random() < 0.5)
        crop = inst["crop"][:, ::-1] if flip else inst["crop"]
        h, w = crop.shape
        if h > H or w > W:
            continue
        x = int(rng.integers(0, W - w + 1))
        y = int(np.clip(inst["y0"] + int(rng.integers(-a.y_jitter, a.y_jitter + 1)), 0, H - h))
        if (forbidden[y:y + h, x:x + w] & crop).any():
            continue
        if total_area + inst["area"] > ctx.area_cap:
            continue
        region = out[y:y + h, x:x + w]  # view into `out`
        region[crop] = np.maximum(region[crop], cls)
        return {"donor": inst["image_id"], "cls": cls, "x": x, "y": y, "flip": flip}
    return None


def generate_paste_mask(index: int, ctx: Context):
    """Deterministic (seed, index) -> (mask, recipient_mask, manifest record)."""
    a = ctx.args
    rng = np.random.default_rng([a.seed, 1, index])
    mask_retries = 0
    inst_failures = 0

    for _ in range(a.max_mask_attempts):
        rec_row = ctx.df.iloc[int(rng.integers(len(ctx.df)))]
        recipient = load_label_map(ctx.processed_dir / rec_row["mask_path"])
        force_c2 = bool(rng.random() < ctx.q)
        n_target = int(rng.integers(1, a.max_pasted + 1))
        classes = [2] if force_c2 else []
        while len(classes) < n_target:
            classes.append(int(rng.choice(ctx.other_classes, p=ctx.other_p)))

        out = recipient.copy()
        placed = []
        for c in classes:
            res = try_place(out, c, rec_row["image_id"], rng, ctx)
            if res is None:
                inst_failures += 1
            else:
                placed.append(res)

        if placed and (not force_c2 or any(p["cls"] == 2 for p in placed)):
            record = {
                "recipient_image_id": rec_row["image_id"],
                "n_pasted": len(placed),
                "pasted_classes": ",".join(str(p["cls"]) for p in placed),
                "donors": json.dumps(placed),
                "mask_retries": mask_retries,
                "instance_failures": inst_failures,
            }
            return out, recipient, record
        mask_retries += 1

    raise RuntimeError(f"paste mask {index}: no valid placement after {a.max_mask_attempts} attempts")


def class_stats(mask: np.ndarray) -> dict:
    areas = np.bincount(mask.ravel(), minlength=NUM_CLASSES + 1)[1:NUM_CLASSES + 1]
    rec = {}
    for c in range(1, NUM_CLASSES + 1):
        rec[f"has_c{c}"] = int(areas[c - 1] > 0)
        rec[f"area_c{c}"] = int(areas[c - 1])
    return rec


def save_preview(path: Path, recipient: np.ndarray, result: np.ndarray):
    """Top: recipient mask. Bottom: result; old pixels dimmed, pasted pixels bright."""
    top = PALETTE[recipient]
    bottom = PALETTE[result].astype(np.float32)
    old = (result == recipient) & (result > 0)
    bottom[old] *= 0.45
    sheet = np.concatenate([top, np.full((6, top.shape[1], 3), 128, np.uint8), bottom.astype(np.uint8)], axis=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), sheet)


def summarize(df_m: pd.DataFrame, hw: tuple) -> dict:
    out = {"n": int(len(df_m))}
    total = np.zeros(len(df_m))
    for c in range(1, NUM_CLASSES + 1):
        area = df_m[f"area_c{c}"].to_numpy()
        total += area
        out[f"frac_masks_with_class_{c}"] = round(float((area > 0).mean()), 4)
        out[f"mean_area_share_class_{c}"] = round(float(area.mean() / (hw[0] * hw[1])), 5)
    out["mean_defect_area_share"] = round(float(total.mean() / (hw[0] * hw[1])), 5)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--splits-dir", type=str, default="data/splits")
    p.add_argument("--processed-dir", type=str, default="data/processed")
    p.add_argument("--out-dir", type=str, default="data/synthetic/masks_v1")
    p.add_argument("--n-paste", type=int, default=None,
                   help="Number of cut-paste masks. Default (first run): 2 x number of train masks "
                        "(= 1/3 orig + 2/3 paste, enough for the 25:75 ratio). Required with --extend.")
    p.add_argument("--extend", action="store_true", help="Append --n-paste more paste masks to an existing pool.")
    p.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing pool (first run only).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--class2-share", type=float, default=0.30,
                   help="Target share of masks containing class_2 over the WHOLE pool (orig + paste).")
    p.add_argument("--max-pasted", type=int, default=2)
    p.add_argument("--min-area", type=int, default=30)
    p.add_argument("--merge-gap", type=int, default=15)
    p.add_argument("--margin", type=int, default=8)
    p.add_argument("--y-jitter", type=int, default=8)
    p.add_argument("--max-tries", type=int, default=20)
    p.add_argument("--max-mask-attempts", type=int, default=10)
    p.add_argument("--preview-n", type=int, default=16, help="Number of paste masks to save previews for.")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    masks_dir = out_dir / "masks"
    cfg_path = out_dir / "config.json"
    manifest_path = out_dir / "manifest.csv"
    processed_dir = Path(args.processed_dir)

    cfg = None
    if args.extend:
        if not (cfg_path.exists() and manifest_path.exists()):
            raise SystemExit(f"--extend needs an existing pool in {out_dir}")
        if args.n_paste is None:
            raise SystemExit("--extend needs --n-paste")
        cfg = json.loads(cfg_path.read_text())
        for k in GEN_KEYS:  # generation parameters must not change within a pool
            setattr(args, k, cfg["args"][k])
    elif manifest_path.exists() and not args.overwrite:
        raise SystemExit(f"{manifest_path} exists - use --extend to add masks or --overwrite to start over")

    df = pd.read_csv(Path(args.splits_dir) / "train.csv").reset_index(drop=True)
    print(f"Scanning {len(df)} train masks for donor instances ...")
    donors, areas, shape = scan_train(df, processed_dir, args.merge_gap, args.min_area)
    H, W = shape
    n_orig = len(df)
    print("Donor instances per class:", {c: len(v) for c, v in donors.items()},
          "| images:", {c: len({i['image_id'] for i in v}) for c, v in donors.items()})
    if not donors[2]:
        raise SystemExit("No class_2 donor instances found - cannot oversample class_2")

    area_cap = float(np.percentile(areas.sum(axis=1), 99))
    print(f"Area cap (99th percentile of real train defect area): {area_cap:.0f} px")

    manifest_old = pd.read_csv(manifest_path) if args.extend else None
    if args.extend:
        paste_start = int((manifest_old["variant"] == "paste").sum())
        n_paste = args.n_paste
        q = float(cfg["class2_force_prob"])
    else:
        paste_start = 0
        n_paste = args.n_paste if args.n_paste is not None else 2 * n_orig
        # calibrate q: P(paste mask has class_2) = q + (1 - q) * r, r = natural class_2 share of recipients
        c2_orig = int((areas[:, 1] > 0).sum())
        r = c2_orig / n_orig
        s_paste = (args.class2_share * (n_orig + n_paste) - c2_orig) / n_paste
        q = float(np.clip((s_paste - r) / (1.0 - r), 0.0, 1.0))
        print(f"class_2 calibration: natural share {r:.3f}, needed share in paste masks {s_paste:.3f} "
              f"-> force probability q={q:.3f}")
        if s_paste < r:
            print("  WARNING: target class2-share is below what the natural share already gives (q=0)")

    ctx = Context(args, df, processed_dir, donors, shape, area_cap, q)
    masks_dir.mkdir(parents=True, exist_ok=True)

    records = []
    if not args.extend:
        # original masks: random order fixes the `rank` used for nested subsets
        order = np.random.default_rng([args.seed, 0]).permutation(n_orig)
        for rank, idx in enumerate(order):
            row = df.iloc[int(idx)]
            mask_id = f"o{rank:06d}"
            shutil.copyfile(processed_dir / row["mask_path"], masks_dir / f"{mask_id}.png")
            rec = {
                "mask_id": mask_id, "variant": "orig", "rank": rank,
                "recipient_image_id": row["image_id"], "n_pasted": 0, "pasted_classes": "",
                "donors": "[]", "mask_retries": 0, "instance_failures": 0,
                "mask_path": f"masks/{mask_id}.png",
            }
            for c in range(1, NUM_CLASSES + 1):
                rec[f"has_c{c}"] = int(areas[int(idx), c - 1] > 0)
                rec[f"area_c{c}"] = int(areas[int(idx), c - 1])
            records.append(rec)
        print(f"Copied {n_orig} original masks")

    print(f"Generating {n_paste} paste masks (indices {paste_start}..{paste_start + n_paste - 1}) ...")
    for k in range(n_paste):
        index = paste_start + k
        mask, recipient, rec_part = generate_paste_mask(index, ctx)
        mask_id = f"p{index:06d}"
        Image.fromarray(mask, mode="L").save(masks_dir / f"{mask_id}.png")
        rec = {"mask_id": mask_id, "variant": "paste", "rank": index, **rec_part,
               "mask_path": f"masks/{mask_id}.png", **class_stats(mask)}
        records.append(rec)
        if k < args.preview_n:
            save_preview(out_dir / "preview" / f"{mask_id}.png", recipient, mask)
        if (k + 1) % 1000 == 0:
            print(f"  generated {k + 1}/{n_paste}")

    cols = ["mask_id", "variant", "rank", "recipient_image_id", "n_pasted", "pasted_classes", "donors",
            "has_c1", "has_c2", "has_c3", "has_c4", "area_c1", "area_c2", "area_c3", "area_c4",
            "mask_retries", "instance_failures", "mask_path"]
    manifest = pd.DataFrame(records)[cols]
    if args.extend:
        manifest = pd.concat([manifest_old[cols], manifest], ignore_index=True)
    manifest.to_csv(manifest_path, index=False)

    # ---- stats: real train vs the pool, all derived from the manifest ----
    real_df = pd.DataFrame({f"area_c{c}": areas[:, c - 1] for c in range(1, NUM_CLASSES + 1)})
    paste_df = manifest[manifest["variant"] == "paste"]
    pasted_cls = paste_df["pasted_classes"].fillna("").str.split(",").explode()
    stats = {
        "real_train": summarize(real_df, shape),
        "pool_all": summarize(manifest, shape),
        "pool_orig": summarize(manifest[manifest["variant"] == "orig"], shape),
        "pool_paste": summarize(paste_df, shape),
        "paste_details": {
            "n_pasted_distribution": {str(k): int(v) for k, v in paste_df["n_pasted"].value_counts().sort_index().items()},
            "pasted_instances_per_class": {str(k): int(v) for k, v in pasted_cls[pasted_cls != ""].value_counts().sort_index().items()},
            "mask_retries_mean": round(float(paste_df["mask_retries"].mean()), 3),
            "mask_retries_max": int(paste_df["mask_retries"].max()),
            "instance_failures_total": int(paste_df["instance_failures"].sum()),
        },
        "donors": {str(c): {"instances": len(v), "images": len({i['image_id'] for i in v})} for c, v in donors.items()},
        "area_cap_px": area_cap,
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))

    cfg_new = cfg or {
        "args": {k: getattr(args, k) for k in GEN_KEYS},
        "class2_force_prob": q,
        "n_train_masks": n_orig,
        "mask_shape": [int(H), int(W)],
        "extensions": [],
    }
    cfg_new["git_commit"] = get_git_commit_hash()
    cfg_new["extensions"].append({"paste_start": paste_start, "n_paste": n_paste, "extend": bool(args.extend)})
    cfg_path.write_text(json.dumps(cfg_new, indent=2))

    print("\n=== pool summary ===")
    for key in ("real_train", "pool_all", "pool_orig", "pool_paste"):
        s = stats[key]
        print(f"{key:11s} n={s['n']:6d} | masks with class 1/2/3/4: "
              + " / ".join(f"{s[f'frac_masks_with_class_{c}']:.3f}" for c in range(1, 5)))
    print(f"class_2 share in pool (target {args.class2_share:.2f}): "
          f"{stats['pool_all']['frac_masks_with_class_2']:.3f}")
    print(f"Wrote {manifest_path} ({len(manifest)} rows), stats.json, config.json")


if __name__ == "__main__":
    main()