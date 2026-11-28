"""
Real + synthetic training data for the ratio experiments (variant B).

All real train images are always kept; synthetic images are ADDED so that their
share of the final mixture is `share` (0.25 / 0.50 / 0.75):

    n_syn = round(n_real * share / (1 - share))   ->  1555 / 4666 / 13998 for 4666 real

The synthetic subset is NESTED: n_syn//3 original-mask images + the remaining
cut-paste-mask images, both taken by increasing `rank` from the GAN folder's
manifest (written by src/gans/common/generate_synthetic.py). So the 25% subset
is contained in the 50% subset, which is contained in the 75% subset, and the
mixture composition (1/3 orig, 2/3 paste) is the same at every ratio.

MixedSegmentationDataset reuses SeverstalDataset's reading/augmentation code;
synthetic rows simply carry absolute paths (pathlib ignores the root dir when
the right-hand path is absolute).

Also here: class-image-id lookup and class-weighted sampling weights for the
"real only + class_2 reweighting" control run, so that the effect of synthetic
data can be separated from the effect of plain class rebalancing.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.datasets.severstal_dataset import SeverstalDataset


def n_synthetic_for_share(n_real: int, share: float) -> int:
    """Number of synthetic images so that synthetic / (real + synthetic) == share."""
    if not 0.0 <= share < 1.0:
        raise ValueError("share must be in [0, 1)")
    return int(round(n_real * share / (1.0 - share)))


def get_class_image_ids(raw_train_csv, class_id: int) -> set:
    """image ids (as in the splits' image_id column) that contain at least one `class_id` defect."""
    df = pd.read_csv(raw_train_csv)
    return set(df[(df["ClassId"] == class_id) & df["EncodedPixels"].notna()]["ImageId"].unique())


def select_synthetic_subset(gan_dir, n_syn: int) -> pd.DataFrame:
    """Nested prefix subset of one GAN folder: n_syn//3 orig + rest paste, by rank.

    Returns a manifest-like frame with ABSOLUTE image_path / mask_path, so it can be
    concatenated with the real manifest.
    """
    gan_dir = Path(gan_dir).resolve()
    cfg = json.loads((gan_dir / "config.json").read_text())
    masks_dir = Path(cfg["masks_dir"]).resolve()
    manifest = pd.read_csv(gan_dir / "manifest.csv")

    orig = manifest[manifest["variant"] == "orig"].sort_values("rank")
    paste = manifest[manifest["variant"] == "paste"].sort_values("rank")
    n_orig = n_syn // 3
    n_paste = n_syn - n_orig
    if n_orig > len(orig) or n_paste > len(paste):
        raise ValueError(
            f"Requested {n_syn} synthetic images ({n_orig} orig + {n_paste} paste) but {gan_dir} has "
            f"{len(orig)} orig + {len(paste)} paste; generate more masks/images or lower the share."
        )
    subset = pd.concat([orig.head(n_orig), paste.head(n_paste)], ignore_index=True)
    return pd.DataFrame({
        "image_id": subset["mask_id"],
        "image_path": [str(gan_dir / p) for p in subset["image_path"]],
        "mask_path": [str(masks_dir / p) for p in subset["mask_path"]],
        "has_defect": 1,
        "source": "synthetic",
        "has_c2": subset["has_c2"].astype(int).to_numpy(),
        "variant": subset["variant"].to_numpy(),
    })


def select_synthetic_subset_agreement(gan_dir, n_syn: int):
    """Agreement-filtered subset: the best-agreeing images inside matched strata.

    The composition is copied from the unfiltered prefix subset of the same size: for every stratum
    (original / cut-paste mask  x  mask contains class_2 or not) the same NUMBER of images is kept,
    but they are the ones with the highest score taken from the WHOLE pool of that stratum
    (score = rec_c2 for masks with class_2, score_macro for the others; both from scores.csv written
    by src/gans/common/score_synthetic.py; ties are broken by increasing rank).
    Stratifying prevents the filter from picking only original-mask images, which the GANs partly
    memorised and which agree best with the judge but add the least new information.

    Returns (subset frame in the same format as select_synthetic_subset, info dict).
    """
    gan_dir = Path(gan_dir).resolve()
    prefix = select_synthetic_subset(gan_dir, n_syn)  # defines the composition (and validates sizes)
    cfg = json.loads((gan_dir / "config.json").read_text())
    masks_dir = Path(cfg["masks_dir"]).resolve()

    manifest = pd.read_csv(gan_dir / "manifest.csv")
    scores = pd.read_csv(gan_dir / "scores.csv")[["mask_id", "rec_c2", "score_macro"]]
    m = manifest.merge(scores, on="mask_id", how="left")
    if m["score_macro"].isna().any():
        raise ValueError(f"{gan_dir / 'scores.csv'} does not cover every image of the manifest")
    m["score"] = np.where(m["has_c2"] == 1, m["rec_c2"], m["score_macro"])

    chosen = []
    for variant in ("orig", "paste"):
        for has_c2 in (1, 0):
            k = int(((prefix["variant"] == variant) & (prefix["has_c2"] == has_c2)).sum())
            if k == 0:
                continue
            stratum = m[(m["variant"] == variant) & (m["has_c2"] == has_c2)]
            chosen.append(stratum.sort_values(["score", "rank"], ascending=[False, True]).head(k))
    subset = pd.concat(chosen, ignore_index=True)

    unf = m[m["mask_id"].isin(set(prefix["image_id"]))]
    info = {
        "selection": "agreement",
        "mean_score_selected": round(float(subset["score"].mean()), 4),
        "mean_score_unfiltered": round(float(unf["score"].mean()), 4),
        "mean_rec_c2_selected": round(float(subset.loc[subset["has_c2"] == 1, "rec_c2"].mean()), 4),
        "mean_rec_c2_unfiltered": round(float(unf.loc[unf["has_c2"] == 1, "rec_c2"].mean()), 4),
        "frac_orig_selected": round(float((subset["variant"] == "orig").mean()), 4),
    }
    frame = pd.DataFrame({
        "image_id": subset["mask_id"],
        "image_path": [str(gan_dir / p) for p in subset["image_path"]],
        "mask_path": [str(masks_dir / p) for p in subset["mask_path"]],
        "has_defect": 1,
        "source": "synthetic",
        "has_c2": subset["has_c2"].astype(int).to_numpy(),
        "variant": subset["variant"].to_numpy(),
    })
    return frame, info


def build_mixed_manifest(real_df: pd.DataFrame, class2_ids: set, gan_dir=None, share: float = 0.0,
                         selection: str = "prefix"):
    """Real manifest + (optional) synthetic subset. Returns (manifest, info dict)."""
    real = real_df.copy()
    real["source"] = "real"
    real["has_c2"] = real["image_id"].isin(class2_ids).astype(int)
    real["variant"] = "real"

    n_real = len(real)
    n_syn = n_synthetic_for_share(n_real, share) if share > 0 else 0
    if n_syn > 0:
        if gan_dir is None:
            raise ValueError("share > 0 needs a GAN folder")
        if selection == "agreement":
            syn, sel_info = select_synthetic_subset_agreement(gan_dir, n_syn)
        elif selection == "prefix":
            syn, sel_info = select_synthetic_subset(gan_dir, n_syn), {"selection": "prefix"}
        else:
            raise ValueError(f"unknown selection: {selection}")
        mixed = pd.concat([real, syn], ignore_index=True)
    else:
        mixed = real.reset_index(drop=True)
        sel_info = {"selection": "none"}

    info = {
        "n_real": int(n_real),
        "n_syn": int(n_syn),
        "n_total": int(len(mixed)),
        "synthetic_share": round(n_syn / len(mixed), 4),
        "frac_class2_real_only": round(float(real["has_c2"].mean()), 4),
        "frac_class2_mixture": round(float(mixed["has_c2"].mean()), 4),
        **sel_info,
    }
    return mixed, info


def class_weighted_weights(has_class: np.ndarray, target_fraction: float) -> np.ndarray:
    """Per-sample weights so that, in expectation, `target_fraction` of drawn samples contain the class.

    Same derivation as build_class_weighted_sampler in the Pix2Pix dataset module:
    solve w * n_t / (w * n_t + n_o) = target_fraction for the target-class weight w.
    """
    has_class = np.asarray(has_class).astype(bool)
    n_t = int(has_class.sum())
    n_o = len(has_class) - n_t
    if n_t == 0:
        raise ValueError("no sample contains the target class")
    if not 0.0 < target_fraction < 1.0:
        raise ValueError("target_fraction must be strictly between 0 and 1")
    w = (target_fraction * n_o) / (n_t * (1.0 - target_fraction))
    return np.where(has_class, w, 1.0)


class MixedSegmentationDataset(SeverstalDataset):
    """SeverstalDataset over an in-memory manifest (real rows relative paths, synthetic rows absolute)."""

    def __init__(self, manifest: pd.DataFrame, raw_images_dir, processed_dir, transform=None):
        self.manifest = manifest.reset_index(drop=True)
        self.raw_images_dir = Path(raw_images_dir)
        self.processed_dir = Path(processed_dir)
        self.transform = transform