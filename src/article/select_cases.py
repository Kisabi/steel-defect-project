"""Select figure cases from the TEST split with a fixed, pre-declared rule (no cherry-picking).

Rule (written into the output JSON):
  * visibility filter (based on the MASK only, never on how the generated images look):
    class c must have at least --min-window-px pixels inside its best 256-px-wide window,
    so the defect is actually visible in a 256x256 crop;
  * among visible images where c has the largest pixel area among defect classes, take the one
    whose in-window pixel count is closest to the median ("typical" case); --selection random
    picks uniformly instead; fallbacks (flagged in the JSON): relax dominance, then any presence;
  * one random defect-free image (if the split has any) and N random extra images.

Usage (inside the container, from /workspace):
    python -m src.article.select_cases --seed 42
"""

import argparse
import json
from pathlib import Path

import numpy as np

from src.article.common import CLASS_IDS, load_test_dataset

WINDOW = 256  # crop width used in the figures

RULE_TEMPLATE = (
    "Test split only. For each class c in 1..4: among images where c has >= {min_px} pixels inside its best "
    "{window}-px-wide window and the largest area among defect classes, the image whose in-window pixel count is "
    "{how}. Fallbacks flagged per case. Plus one random defect-free image (if any) and N random extra images. "
    "Fixed numpy seed."
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-extra", type=int, default=8)
    parser.add_argument("--selection", choices=["median", "random"], default="median",
                        help="median: the 'typical' case; random: uniform pick")
    parser.add_argument("--min-window-px", type=int, default=1500,
                        help="min. class pixels inside the best 256-px window (visibility filter)")
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--raw-images-dir", default="data/raw/severstal-steel-defect-detection")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--out", default="experiments/article/figure_cases.json")
    args = parser.parse_args()

    ds, ids = load_test_dataset(args.splits_dir, args.raw_images_dir, args.processed_dir)

    counts = np.zeros((len(ds), 4), dtype=np.int64)  # total pixels per class
    win = np.zeros((len(ds), 4), dtype=np.int64)     # pixels inside the best WINDOW-wide window
    for i in range(len(ds)):
        mask = ds[i]["mask"]                          # (4, H, W) one-hot
        counts[i] = mask.sum(dim=(1, 2)).long().numpy()
        cols = mask.sum(dim=1).long().numpy()         # (4, W) per-column pixel counts
        cs = np.concatenate([np.zeros((4, 1), dtype=np.int64), np.cumsum(cols, axis=1)], axis=1)
        win[i] = (cs[:, WINDOW:] - cs[:, :-WINDOW]).max(axis=1)
        if (i + 1) % 200 == 0:
            print(f"  scanned {i + 1}/{len(ds)}")

    rng = np.random.default_rng(args.seed)
    used = set()
    cases = []

    def pick(pool, metric):
        pool = [int(i) for i in pool if int(i) not in used]
        if not pool:
            return None
        if args.selection == "median":
            med = np.median(metric[pool])
            return int(min(pool, key=lambda i: (abs(int(metric[i]) - med), i)))
        return int(rng.choice(pool))

    for c in CLASS_IDS:
        col, wcol = counts[:, c - 1], win[:, c - 1]
        visible = wcol >= args.min_window_px
        dominant = (col > 0) & (col == counts.max(axis=1))

        idx, selection = pick(np.where(visible & dominant)[0], wcol), "dominant_visible"
        if idx is None:
            idx, selection = pick(np.where(visible)[0], wcol), "fallback_visible_not_dominant"
        if idx is None:
            idx, selection = pick(np.where(col > 0)[0], wcol), "fallback_any_presence"
        if idx is None:
            print(f"WARNING: no test image contains class_{c}")
            continue
        used.add(idx)
        cases.append({
            "role": f"class_{c}", "index": idx, "image_id": ids[idx], "selection": selection,
            "pixels": counts[idx].tolist(), "window_pixels": win[idx].tolist(),
        })

    idx = pick(np.where(counts.sum(axis=1) == 0)[0], counts.sum(axis=1))
    if idx is not None:
        used.add(idx)
        cases.append({"role": "background", "index": idx, "image_id": ids[idx],
                      "selection": "defect_free", "pixels": counts[idx].tolist()})
    else:
        print("NOTE: no defect-free image in the test split (background zoom uses a defect-free window)")

    remaining = [i for i in range(len(ds)) if i not in used]
    extra_idx = rng.choice(remaining, size=min(args.n_extra, len(remaining)), replace=False)
    extra = [{"role": "extra", "index": int(i), "image_id": ids[int(i)], "pixels": counts[int(i)].tolist()}
             for i in extra_idx]

    rule = RULE_TEMPLATE.format(
        min_px=args.min_window_px, window=WINDOW,
        how="closest to the median of the pool" if args.selection == "median" else "a uniformly random pick",
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"rule": rule, "seed": args.seed, "cases": cases, "extra": extra}, indent=2))
    print(f"Saved {len(cases)} main + {len(extra)} extra cases -> {out_path}")
    for case in cases:
        print(f"  {case['role']}: {case['image_id']} ({case['selection']}) "
              f"pixels={case['pixels']} window_pixels={case.get('window_pixels')}")


if __name__ == "__main__":
    main()