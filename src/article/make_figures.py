"""Build article figures (PDF + PNG, 300 dpi) from the samples saved by generate_samples.py.

Figures:
  qualitative  - rows = class_1..class_4 cases, columns = mask / real / Pix2Pix / SPADE (256x256 crops)
  background   - nearest-neighbour x4 zoom of a defect-free background patch (artifact comparison)
  strip        - one full-resolution 1600x256 case, rows = mask / real / Pix2Pix / SPADE
  diversity    - one mask, K stochastic samples per model

Usage:
    python -m src.article.make_figures --which qualitative background strip diversity
"""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from src.article.common import PALETTE, colorize_label  # noqa: E402

plt.rcParams["font.family"] = "DejaVu Sans"  # has Cyrillic glyphs

CROP = 256
LEGEND_NAMES = {0: "Фон", 1: "Клас 1", 2: "Клас 2", 3: "Клас 3", 4: "Клас 4"}


POST = lambda img, label: img  # optional image post-processing, set in main() (applied identically to ALL image panels)


def apply_clahe(img: np.ndarray) -> np.ndarray:
    """Local contrast enhancement on the L channel (helps to see low-contrast thin defects)."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def draw_ring(img: np.ndarray, label: np.ndarray, grow: int = 4) -> np.ndarray:
    """Thin class-coloured outline drawn `grow` px AROUND each defect (does not cover the defect itself)."""
    out = img.copy()
    kernel = np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)
    for cid in (1, 2, 3, 4):
        binary = (label == cid).astype(np.uint8)
        if binary.any():
            contours, _ = cv2.findContours(cv2.dilate(binary, kernel), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, PALETTE[cid], 1)
    return out


def make_post(clahe: bool, overlay: bool):
    def post(img, label):
        if clahe:
            img = apply_clahe(img)
        if overlay:
            img = draw_ring(img, label)
        return img
    return post


def read_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_assets(samples_dir: Path, image_id: str, k: int = 0):
    stem = Path(image_id).stem
    label = cv2.imread(str(samples_dir / "labels" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
    return {
        "label": label,
        "real": POST(read_rgb(samples_dir / "real" / f"{stem}.png"), label),
        "pix2pix": POST(read_rgb(samples_dir / "pix2pix" / f"{stem}_s{k}.png"), label),
        "spade": POST(read_rgb(samples_dir / "spade" / f"{stem}_s{k}.png"), label),
        "stem": stem,
    }


def window_x0(label: np.ndarray, class_id, width: int = CROP) -> int:
    """Left edge of the width-wide crop that contains the MOST pixels of class_id.

    (Centring on the bounding box fails when the class consists of several far-apart parts:
    the centre can fall into an empty gap.) Ties are resolved by taking the middle of the plateau,
    which centres the defect when it fits into the window.
    """
    w = label.shape[1]
    if not class_id:
        return (w - width) // 2
    cols = (label == class_id).sum(axis=0).astype(np.int64)
    cs = np.concatenate([[0], np.cumsum(cols)])
    sums = cs[width:] - cs[:-width]  # window sums for x0 = 0 .. w - width
    if sums.max() == 0:
        return (w - width) // 2
    best = np.flatnonzero(sums == sums.max())
    return int(best[len(best) // 2])


def legend_handles():
    return [
        Patch(facecolor=np.array(PALETTE[c]) / 255, edgecolor="gray", label=LEGEND_NAMES[c])
        for c in range(5)
    ]


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.4)


def save(fig, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_dir / name}.[pdf|png]")


def case_by_role(cases, role):
    for case in cases:
        if case["role"] == role:
            return case
    raise KeyError(f"No case with role {role}")


def fig_qualitative(cases, samples_dir, out_dir, width_in):
    roles = [f"class_{c}" for c in (1, 2, 3, 4)]
    titles = ["Маска", "Реальне", "Pix2Pix", "SPADE"]
    fig, axes = plt.subplots(len(roles), 4, figsize=(width_in, width_in / 4 * len(roles) + 0.5))
    for r, role in enumerate(roles):
        case = case_by_role(cases, role)
        a = load_assets(samples_dir, case["image_id"])
        x0 = window_x0(a["label"], int(role.split("_")[1]))
        sl = np.s_[:, x0:x0 + CROP]
        panels = [colorize_label(a["label"][sl]), a["real"][sl], a["pix2pix"][sl], a["spade"][sl]]
        for c, panel in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(panel)
            bare(ax)
            if r == 0:
                ax.set_title(titles[c], fontsize=8)
        axes[r, 0].set_ylabel(f"Клас {role.split('_')[1]}", fontsize=8)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.96, bottom=0.0, wspace=0.02, hspace=0.02)
    fig.legend(handles=legend_handles(), loc="upper center", ncol=5, fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    save(fig, out_dir, "fig_qualitative")


def find_clean_window(label: np.ndarray, size: int, margin: int = 16):
    """Top-left (y0, x0) of a size x size window with no defect pixels (plus `margin` px around).

    Among all valid windows the one closest to the image centre is returned (deterministic);
    None if there is no such window.
    """
    h, w = label.shape
    kernel = np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)
    blocked = cv2.dilate((label > 0).astype(np.uint8), kernel)
    integral = cv2.integral(blocked)  # (h+1, w+1)
    best, best_dist = None, None
    for y0 in range(0, h - size + 1, 8):
        for x0 in range(0, w - size + 1, 8):
            s = (integral[y0 + size, x0 + size] - integral[y0, x0 + size]
                 - integral[y0 + size, x0] + integral[y0, x0])
            if s == 0:
                dist = abs(x0 + size / 2 - w / 2) + abs(y0 + size / 2 - h / 2)
                if best is None or dist < best_dist:
                    best, best_dist = (y0, x0), dist
    return best


def fig_background(cases, samples_dir, out_dir, width_in, y0, x0, size, scale=4):
    """Zoomed defect-free background patch. If the test split has no defect-free images,
    a defect-free window of a defect image (empty mask there) is used instead."""
    ordered = [c for c in cases if c["role"] == "background"] + [c for c in cases if c["role"] != "background"]
    chosen = None
    for case in ordered:
        a = load_assets(samples_dir, case["image_id"])
        if y0 is not None and x0 is not None:
            window = (y0, x0)
        else:
            window = find_clean_window(a["label"], size)
        if window is not None:
            chosen = (case, a, window)
            break
    if chosen is None:
        raise RuntimeError("No defect-free window found in any case; pass --zoom-y0/--zoom-x0 manually")
    case, a, (wy, wx) = chosen
    print(f"background zoom: {case['role']} / {case['image_id']}, window y0={wy} x0={wx} size={size}")

    titles = ["Реальне", "Pix2Pix", "SPADE"]
    fig, axes = plt.subplots(1, 3, figsize=(width_in, width_in / 3 + 0.3))
    for ax, key, title in zip(axes, ("real", "pix2pix", "spade"), titles):
        patch = a[key][wy:wy + size, wx:wx + size]
        patch = cv2.resize(patch, (size * scale, size * scale), interpolation=cv2.INTER_NEAREST)
        ax.imshow(patch)
        ax.set_title(title, fontsize=8)
        bare(ax)
    fig.subplots_adjust(wspace=0.03)
    save(fig, out_dir, "fig_background_zoom")


def fig_strip(cases, samples_dir, out_dir, width_in, role):
    case = case_by_role(cases, role)
    a = load_assets(samples_dir, case["image_id"])
    rows = [("Маска", colorize_label(a["label"])), ("Реальне", a["real"]),
            ("Pix2Pix", a["pix2pix"]), ("SPADE", a["spade"])]
    fig, axes = plt.subplots(len(rows), 1, figsize=(width_in, width_in / 6.25 * len(rows) + 0.4))
    for ax, (name, img) in zip(axes, rows):
        ax.imshow(img)
        ax.set_ylabel(name, fontsize=8)
        bare(ax)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.99, bottom=0.0, hspace=0.04)
    fig.legend(handles=legend_handles(), loc="upper center", ncol=5, fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    save(fig, out_dir, f"fig_strip_{role}")


def fig_diversity(cases, samples_dir, out_dir, width_in, role, n_samples):
    case = case_by_role(cases, role)
    a0 = load_assets(samples_dir, case["image_id"], k=0)
    x0 = window_x0(a0["label"], int(role.split("_")[1]))
    sl = np.s_[:, x0:x0 + CROP]
    n_cols = 2 + n_samples
    fig, axes = plt.subplots(2, n_cols, figsize=(width_in, width_in / n_cols * 2 + 0.3))
    for r, model in enumerate(("pix2pix", "spade")):
        axes[r, 0].imshow(colorize_label(a0["label"][sl]))
        axes[r, 1].imshow(a0["real"][sl])
        for k in range(n_samples):
            axes[r, 2 + k].imshow(load_assets(samples_dir, case["image_id"], k=k)[model][sl])
        axes[r, 0].set_ylabel("Pix2Pix" if model == "pix2pix" else "SPADE", fontsize=8)
        for c in range(n_cols):
            bare(axes[r, c])
    titles = ["Маска", "Реальне"] + [f"Зразок {k + 1}" for k in range(n_samples)]
    for c, t in enumerate(titles):
        axes[0, c].set_title(t, fontsize=7)
    fig.subplots_adjust(wspace=0.02, hspace=0.02)
    save(fig, out_dir, f"fig_diversity_{role}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--which", nargs="+", default=["qualitative", "background", "strip", "diversity"],
                        choices=["qualitative", "background", "strip", "diversity"])
    parser.add_argument("--cases", default="experiments/article/figure_cases.json")
    parser.add_argument("--samples-dir", default="experiments/article/samples")
    parser.add_argument("--out-dir", default="experiments/article/figures")
    parser.add_argument("--width-in", type=float, default=7.0, help="figure width in inches (full-width ~7, one column ~3.4)")
    parser.add_argument("--clahe", action="store_true", help="CLAHE contrast enhancement on all image panels (state it in the caption)")
    parser.add_argument("--overlay", action="store_true", help="draw a thin class-coloured ring around each mask region on image panels (state it in the caption)")
    parser.add_argument("--strip-role", default="class_3")
    parser.add_argument("--diversity-role", default="class_2")
    parser.add_argument("--n-samples", type=int, default=4)
    parser.add_argument("--zoom-y0", type=int, default=None, help="manual window top; default: auto-find a defect-free window")
    parser.add_argument("--zoom-x0", type=int, default=None)
    parser.add_argument("--zoom-size", type=int, default=64)
    args = parser.parse_args()

    global POST
    POST = make_post(args.clahe, args.overlay)
    cases = json.loads(Path(args.cases).read_text())["cases"]
    samples_dir, out_dir = Path(args.samples_dir), Path(args.out_dir)

    if "qualitative" in args.which:
        fig_qualitative(cases, samples_dir, out_dir, args.width_in)
    if "background" in args.which:
        fig_background(cases, samples_dir, out_dir, args.width_in, args.zoom_y0, args.zoom_x0, args.zoom_size)
    if "strip" in args.which:
        fig_strip(cases, samples_dir, out_dir, args.width_in, args.strip_role)
    if "diversity" in args.which:
        fig_diversity(cases, samples_dir, out_dir, args.width_in, args.diversity_role, args.n_samples)


if __name__ == "__main__":
    main()