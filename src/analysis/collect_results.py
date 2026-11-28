"""
Collects experiments/matrix/*/results.json into summary tables.

Outputs (in --out-dir, default = the matrix dir):
    summary_runs.csv    one row per run (all runs, valid or not, with a `valid` flag and the reason)
    summary_groups.csv  one row per group (mean over valid seeds)
    summary.md          markdown tables for the thesis draft + list of excluded runs
    summary_miou_vs_share.png   (only if matplotlib is installed)

Groups: baseline (real only, full budget), control (real only + class_2 reweighting),
real_only_steps<N> (real only, reduced budget), <gan>_r<share> (real + synthetic).

Validity: a run is excluded from the group tables if its history has a non-finite
loss/validation loss or if the validation mIoU is frozen for the last 3 validations
(the signature of the BatchNorm-statistics failure seen in pix2pix_r75_s0). A run
that skipped non-finite steps is kept but flagged.

Noise band: baseline mean/sd/min/max over the valid baseline seeds. With only a few
seeds the sd is itself very uncertain - "outside baseline range" means below the
lowest / above the highest baseline seed, nothing more.

Usage (inside the container, from /workspace):
    python -m src.analysis.collect_results
    python -m src.analysis.collect_results --matrix-dir experiments/matrix
"""

import argparse
import json
import math
import statistics as st
from pathlib import Path

import pandas as pd

CLASSES = ["background", "class_1", "class_2", "class_3", "class_4"]
FULL_BUDGET = 8730  # steps of the baseline protocol


def load_run(path: Path) -> dict:
    r = json.loads(path.read_text())
    a, d = r["args"], r["data"]
    hist = r["history"]

    reasons = []
    if any(not math.isfinite(h["train_loss"]) or not math.isfinite(h["val_loss"]) for h in hist):
        reasons.append("non-finite loss in history")
    last = [h["val_miou"] for h in hist[-3:]]
    if len(last) == 3 and max(last) - min(last) < 1e-9:
        reasons.append("validation mIoU frozen over the last 3 validations")
    skipped = int(r.get("skipped_nonfinite_steps", 0))

    selection = a.get("synthetic_selection", "prefix")
    if a["gan"]:
        group = (f"{a['gan']}_r{int(round(a['synthetic_share'] * 100)):02d}"
                 + ("_agree" if selection == "agreement" else ""))
    elif a["class2_target_fraction"] is not None:
        group = ("control" if a["max_steps"] == FULL_BUDGET
                 else f"control_steps{a['max_steps']}_f{a['class2_target_fraction']}")
    elif a["max_steps"] != FULL_BUDGET:
        group = f"real_only_steps{a['max_steps']}"
    else:
        group = "baseline"

    row = {
        "run_name": r["run_name"], "group": group, "gan": a["gan"] or "", "share": a["synthetic_share"],
        "selection": selection if a["gan"] else "", "seed": a["seed"], "max_steps": a["max_steps"], "n_real": d["n_real"], "n_syn": d["n_syn"],
        "real_passes": round(a["max_steps"] * a["batch_size"] / d["n_total"], 1),
        "test_miou": r["test_miou_corrected"],
        **{f"test_{c}": r["test_iou_corrected"][c] for c in CLASSES},
        "best_step": r["best_step"], "best_val_miou": r["best_val_miou_dataset_level"],
        "skipped_steps": skipped, "train_minutes": round(r["train_seconds"] / 60, 1),
        "valid": not reasons, "invalid_reason": "; ".join(reasons),
    }
    return row


def fmt_mean_sd(values, digits=3):
    if len(values) == 1:
        return f"{values[0]:.{digits}f}"
    return f"{st.mean(values):.{digits}f} ± {st.stdev(values):.{digits}f}"


def group_order(name: str):
    if name == "baseline":
        return (0, 0, 0)
    if name == "control":
        return (1, 0, 0)
    if name.startswith("real_only_steps"):
        return (2, -int(name.split("steps")[1]), 0)
    if name.startswith("control_steps"):
        return (2, -int(name.split("steps")[1].split("_f")[0]), 1)
    gan, share = name.rsplit("_r", 1)
    filtered = share.endswith("_agree")
    return (3, int(share.split("_")[0]), gan, 1 if filtered else 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--matrix-dir", type=str, default="experiments/matrix")
    p.add_argument("--out-dir", type=str, default=None)
    args = p.parse_args()

    matrix_dir = Path(args.matrix_dir)
    out_dir = Path(args.out_dir) if args.out_dir else matrix_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(matrix_dir.glob("*/results.json"))
    if not files:
        raise SystemExit(f"no results.json found under {matrix_dir}")
    runs = pd.DataFrame([load_run(f) for f in files])
    runs.to_csv(out_dir / "summary_runs.csv", index=False)

    valid = runs[runs["valid"]]
    excluded = runs[~runs["valid"]]

    base = valid[valid["group"] == "baseline"]
    metrics = ["test_miou"] + [f"test_{c}" for c in CLASSES[1:]]
    band = {}
    if len(base) >= 1:
        for m in metrics:
            v = base[m].tolist()
            band[m] = {"mean": st.mean(v), "sd": st.stdev(v) if len(v) > 1 else float("nan"),
                       "min": min(v), "max": max(v)}

    group_rows = []
    for name, g in valid.groupby("group"):
        row = {"group": name, "n_seeds": len(g), "real_passes": g["real_passes"].mean(),
               "n_syn": int(g["n_syn"].mean())}
        for m in metrics:
            row[m] = g[m].mean()
        if band:
            row["delta_miou_vs_baseline"] = row["test_miou"] - band["test_miou"]["mean"]
            row["miou_outside_baseline_range"] = bool(
                row["test_miou"] < band["test_miou"]["min"] or row["test_miou"] > band["test_miou"]["max"])
        group_rows.append(row)
    groups = pd.DataFrame(group_rows)
    groups["_k"] = groups["group"].map(group_order)
    groups = groups.sort_values("_k").drop(columns="_k").reset_index(drop=True)
    groups.to_csv(out_dir / "summary_groups.csv", index=False)

    # ---- markdown ----
    lines = ["# Matrix results summary", "",
             "Test split, corrected dataset-level IoU. Values are means over valid seeds (± sd when n > 1).", ""]
    if band:
        lines += [f"Baseline noise band (n = {len(base)} seeds): mIoU mean {band['test_miou']['mean']:.4f}, "
                  f"sd {band['test_miou']['sd']:.4f}, min {band['test_miou']['min']:.4f}, "
                  f"max {band['test_miou']['max']:.4f}. "
                  "'Outside' = below the lowest / above the highest baseline seed (few seeds: indicative only).", ""]
    lines += ["| Group | n | real passes | test mIoU | Δ vs baseline | outside band | class_1 | class_2 | class_3 | class_4 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for name in groups["group"]:
        g = valid[valid["group"] == name]
        gr = groups[groups["group"] == name].iloc[0]
        delta = f"{gr['delta_miou_vs_baseline']:+.3f}" if band else "-"
        outside = ("yes" if gr["miou_outside_baseline_range"] else "no") if band and name != "baseline" else "-"
        lines.append(
            f"| {name} | {len(g)} | {gr['real_passes']:.1f} | {fmt_mean_sd(g['test_miou'].tolist())} | {delta} | "
            f"{outside} | " + " | ".join(fmt_mean_sd(g[f"test_{c}"].tolist()) for c in CLASSES[1:]) + " |")

    # ---- synthetic vs the real-only run with the SAME number of passes over the real images ----
    ref_groups = {n: valid[valid["group"] == n] for n in groups["group"]
                  if n.startswith("real_only_steps") or n.startswith("control_steps")}
    cmp_lines = []
    for name in groups["group"]:
        if "_r" not in name or name.startswith(("real_only", "control")):
            continue
        g = valid[valid["group"] == name]
        passes = g["real_passes"].mean()
        for rname, rg in ref_groups.items():
            if abs(rg["real_passes"].mean() - passes) > 0.2:
                continue
            d = [g[m].mean() - rg[m].mean() for m in metrics]
            cmp_lines.append(f"| {name} | {rname} | {passes:.1f} | " + " | ".join(f"{x:+.3f}" for x in d) + " |")
    if cmp_lines:
        lines += ["", "## Mixture minus real-only run with the same real exposure (same number of passes over real images)", "",
                  "Positive = adding synthetic data helped relative to that control. Single-seed controls: indicative only.", "",
                  "| Mixture | Control | real passes | Δ mIoU | Δ class_1 | Δ class_2 | Δ class_3 | Δ class_4 |",
                  "|---|---|---|---|---|---|---|---|"] + cmp_lines

    flagged = valid[valid["skipped_steps"] > 0]
    if len(flagged):
        lines += ["", "Runs that skipped non-finite steps (kept in the tables): "
                  + ", ".join(f"{r.run_name} ({r.skipped_steps})" for r in flagged.itertuples())]
    if len(excluded):
        lines += ["", "## Excluded runs", ""]
        lines += [f"- {r.run_name}: {r.invalid_reason} (test mIoU {r.test_miou:.4f} comes from the step-{r.best_step} "
                  "checkpoint and must not be used)" for r in excluded.itertuples()]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")

    # ---- optional figure ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4.5))
        if band:
            ax.axhspan(band["test_miou"]["min"], band["test_miou"]["max"], color="grey", alpha=0.25,
                       label="baseline seeds (min-max)")
            ax.axhline(band["test_miou"]["mean"], color="grey", lw=1)
        for gan, g in valid[(valid["gan"] != "") & (valid["selection"] == "prefix")].groupby("gan"):
            gm = g.groupby("share")["test_miou"].mean().sort_index()
            line, = ax.plot(gm.index * 100, gm.values, marker="o", label=gan)
            f = valid[(valid["gan"] == gan) & (valid["selection"] == "agreement")]
            if len(f):
                fm = f.groupby("share")["test_miou"].mean()
                ax.scatter(fm.index * 100, fm.values, marker="*", s=140, color=line.get_color(),
                           edgecolor="black", zorder=5, label=f"{gan} (agreement-filtered)")
        ax.set_xlabel("synthetic share of the mixture, %")
        ax.set_ylabel("test mIoU (corrected)")
        ax.set_xticks([25, 50, 75])
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "summary_miou_vs_share.png", dpi=150)
        print("wrote summary_miou_vs_share.png")
    except ImportError:
        print("matplotlib not installed - skipped the figure (pip install matplotlib to enable)")

    print((out_dir / "summary.md").read_text())


if __name__ == "__main__":
    main()