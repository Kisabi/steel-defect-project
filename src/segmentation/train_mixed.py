"""
Trains the fixed baseline segmenter (U-Net, ResNet34) on real data or on a
real + synthetic mixture, with an EQUAL STEP BUDGET across all runs, and
evaluates the best checkpoint on the held-out test split at the end.

Differences from src/segmentation/train.py (which stays untouched):
- Budget is a number of optimizer steps (--max-steps, default 8730 = the old
  baseline's 30 epochs x 291 steps at batch 16), not epochs. Batches are drawn
  from the shuffled mixture, reshuffled on every pass. With more synthetic
  images each real image is therefore seen less often (30 / 22.5 / 15 / 7.5
  passes for 0 / 25 / 50 / 75 % synthetic) - state this in the thesis.
- Checkpoint selection and ReduceLROnPlateau use the DATASET-LEVEL val mIoU
  (confusion counts summed over the whole val split, then divided - the same
  convention as the corrected evaluate.py), not the inflated macro-imagewise one.
  Per-class val IoU is logged at every validation.
- Real-only runs are the baseline (--synthetic-share 0) and the control
  (--class2-target-fraction 0.17: class_2 reweighting without synthetic data,
  the same class_2 share per batch as the 50:50 mixture).
- After training, best.pth is evaluated on test with evaluate() from
  src/segmentation/evaluate.py (the corrected metric) and written to results.json.
- Only best.pth is kept (no last.pth).

Real:synthetic ratio is variant B: all real train images are kept, synthetic
images are added (see src/datasets/synthetic_dataset.py).

Run name defaults to base_s<seed> / ctrl_s<seed> / <gan>_r<pct>_s<seed>.

Usage (inside the container, from /workspace):
    python -m src.segmentation.train_mixed --seed 0                                   # baseline
    python -m src.segmentation.train_mixed --seed 0 --class2-target-fraction 0.17     # control
    python -m src.segmentation.train_mixed --seed 0 --gan spade --synthetic-share 0.5
    python -m src.segmentation.train_mixed --max-steps 30 --val-every 10 --batch-size 2   # smoke test
"""

import argparse
import json
import math
import random
import subprocess
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.datasets.severstal_dataset import get_transforms
from src.datasets.synthetic_dataset import (
    MixedSegmentationDataset,
    build_mixed_manifest,
    class_weighted_weights,
    get_class_image_ids,
)
from src.segmentation.evaluate import CLASS_NAMES, evaluate
from src.segmentation.train import NUM_CLASSES, build_loss, build_model

GANS = ("pix2pix", "spade", "stylegan2_ada")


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


def default_run_name(args) -> str:
    if args.gan is None or args.synthetic_share == 0:
        prefix = "ctrl" if args.class2_target_fraction is not None else "base"
        return f"{prefix}_s{args.seed}"
    tag = "_agree" if args.synthetic_selection == "agreement" else ""
    return f"{args.gan}_r{int(round(args.synthetic_share * 100)):02d}{tag}_s{args.seed}"


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int):
    s = torch.initial_seed() % (2 ** 32)
    np.random.seed(s)
    random.seed(s)


def copy_tensors(dst, src):
    """In-place copy of a tensor list; a no-op for an empty list (model without BatchNorm statistics)."""
    if dst:
        torch._foreach_copy_(dst, src)


def infinite_batches(loader):
    """Endless stream of batches; the loader reshuffles on every pass."""
    while True:
        for batch in loader:
            yield batch


@torch.no_grad()
def validate(model, loader, loss_fn, device):
    """Val loss + DATASET-LEVEL IoU (confusion matrix summed over the whole split)."""
    model.eval()
    conf = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.int64, device=device)
    running_loss = 0.0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(images)
            loss = loss_fn(logits, masks)
        running_loss += loss.item()
        preds = logits.argmax(dim=1)
        idx = masks.flatten() * NUM_CLASSES + preds.flatten()
        conf += torch.bincount(idx, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
    conf = conf.double()
    tp = conf.diag()
    denom = conf.sum(dim=0) + conf.sum(dim=1) - tp  # tp + fp + fn
    iou = torch.where(denom > 0, tp / denom.clamp(min=1), torch.ones_like(tp))  # absent class -> 1 (smp's zero_division=1)
    model.train()
    return running_loss / len(loader), iou.mean().item(), iou.cpu().tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gan", type=str, default=None, choices=GANS)
    p.add_argument("--synthetic-share", type=float, default=0.0,
                   help="Synthetic share of the mixture (0.25 / 0.5 / 0.75); 0 = real only.")
    p.add_argument("--synthetic-selection", type=str, default="prefix", choices=("prefix", "agreement"),
                   help="prefix = nested subset by rank (matrix v1); agreement = best-agreeing images inside "
                        "matched strata, needs scores.csv from score_synthetic.py (see synthetic_dataset.py).")
    p.add_argument("--class2-target-fraction", type=float, default=None,
                   help="Control run: reweight real data so this fraction of drawn samples contains class_2.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=8730)
    p.add_argument("--val-every", type=int, default=291)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--splits-dir", type=str, default="data/splits")
    p.add_argument("--raw-images-dir", type=str, default="data/raw/severstal-steel-defect-detection")
    p.add_argument("--processed-dir", type=str, default="data/processed")
    p.add_argument("--synthetic-root", type=str, default="data/synthetic")
    p.add_argument("--out-root", type=str, default="experiments/matrix")
    p.add_argument("--experiment-name", type=str, default="ratio-matrix")
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--max-skipped-steps", type=int, default=50,
                   help="Abort if more than this many steps are skipped because of a non-finite loss.")
    p.add_argument("--stage", type=str, default="matrix_v1", help="Free-text MLflow tag (e.g. matrix_v1, filtered).")
    args = p.parse_args()

    if args.synthetic_share > 0 and args.gan is None:
        raise SystemExit("--synthetic-share > 0 needs --gan")
    if args.synthetic_selection == "agreement" and args.synthetic_share == 0:
        raise SystemExit("--synthetic-selection agreement needs --synthetic-share > 0")
    if args.synthetic_share > 0 and args.class2_target_fraction is not None:
        raise SystemExit("--class2-target-fraction is only for the real-only control run")

    run_name = args.run_name or default_run_name(args)
    run_dir = Path(args.out_root) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Run: {run_name} | device: {device}")
    seed_everything(args.seed)

    # ---- data ----
    real_df = pd.read_csv(f"{args.splits_dir}/train.csv")
    class2_ids = get_class_image_ids(f"{args.raw_images_dir}/train.csv", class_id=2)
    gan_dir = Path(args.synthetic_root) / args.gan if args.gan else None
    manifest, data_info = build_mixed_manifest(real_df, class2_ids, gan_dir, args.synthetic_share,
                                               args.synthetic_selection)
    print("Training data:", data_info)

    train_ds = MixedSegmentationDataset(manifest, args.raw_images_dir, args.processed_dir, get_transforms("train"))
    val_ds = MixedSegmentationDataset(pd.read_csv(f"{args.splits_dir}/val.csv"), args.raw_images_dir,
                                      args.processed_dir, get_transforms("val"))

    gen = torch.Generator().manual_seed(args.seed)
    loader_kw = dict(num_workers=args.num_workers, pin_memory=device.type == "cuda",
                     worker_init_fn=seed_worker, generator=gen,
                     persistent_workers=args.num_workers > 0)  # endless stream: don't respawn workers on every pass
    if args.class2_target_fraction is not None:
        weights = class_weighted_weights(manifest["has_c2"].to_numpy(), args.class2_target_fraction)
        sampler = WeightedRandomSampler(torch.from_numpy(weights).double(), num_samples=len(train_ds),
                                        replacement=True, generator=gen)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, drop_last=True, **loader_kw)
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=device.type == "cuda")

    # ---- model / optimisation (same as the old baseline) ----
    model = build_model().to(device)
    loss_fn = build_loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_path = run_dir / "best.pth"
    best_miou, best_step = -1.0, 0
    history = []

    mlflow.set_experiment(args.experiment_name)
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({**vars(args), **{f"data_{k}": v for k, v in data_info.items()}, "run_name": run_name})
        mlflow.set_tags({
            "stage": args.stage, "git_commit": get_git_commit_hash(),
            "gan": args.gan or "none", "synthetic_share": args.synthetic_share,
            "synthetic_selection": args.synthetic_selection,
            "control": str(args.class2_target_fraction is not None),
        })

        model.train()
        batches = infinite_batches(train_loader)
        # Guard against fp16 overflow: a single non-finite forward pass writes NaN/inf into BatchNorm's
        # running statistics (even when GradScaler skips the optimizer step), which silently ruins every
        # later eval-mode forward. Keep a snapshot of the last good statistics and restore it.
        bn_buffers = [b for b in model.buffers() if b.is_floating_point()]
        bn_backup = [b.detach().clone() for b in bn_buffers]
        n_skipped = 0
        running_loss, n_loss = 0.0, 0
        t0 = time.time()
        t_last, step_last = t0, 0
        for step in range(1, args.max_steps + 1):
            images, masks = next(batches)
            images, masks = images.to(device), masks.to(device)

            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                loss = loss_fn(model(images), masks)
            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                copy_tensors(bn_backup, bn_buffers)  # new known-good BatchNorm statistics
                running_loss += loss.item()
                n_loss += 1
            else:
                copy_tensors(bn_buffers, bn_backup)  # undo the damage done by this forward pass
                n_skipped += 1
                print(f"  WARNING: non-finite loss at step {step}, step skipped ({n_skipped} so far)")
                if n_skipped > args.max_skipped_steps:
                    raise RuntimeError(f"more than {args.max_skipped_steps} steps with a non-finite loss")

            if step % 100 == 0:
                now = time.time()
                speed = (step - step_last) / (now - t_last)  # speed over the LAST 100 steps (excludes start-up / kernel warm-up)
                t_last, step_last = now, step
                print(f"  step {step}/{args.max_steps} | loss {running_loss / max(n_loss, 1):.4f} | "
                      f"{speed:.2f} step/s (last 100) | ETA ~{(args.max_steps - step) / speed / 60:.0f} min (excl. validation)")

            if step % args.val_every == 0 or step == args.max_steps:
                val_loss, val_miou, val_iou = validate(model, val_loader, loss_fn, device)
                if not math.isfinite(val_loss):
                    raise RuntimeError(f"non-finite validation loss at step {step}: BatchNorm statistics are corrupted")
                scheduler.step(val_miou)
                train_loss = running_loss / max(n_loss, 1)
                running_loss, n_loss = 0.0, 0
                metrics = {"train_loss": train_loss, "val_loss": val_loss, "val_miou": val_miou,
                           "lr": optimizer.param_groups[0]["lr"],
                           **{f"val_iou_{name}": v for name, v in zip(CLASS_NAMES, val_iou)}}
                mlflow.log_metrics(metrics, step=step)
                history.append({"step": step, **metrics})
                print(f"Step {step}/{args.max_steps} | train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                      f"val_mIoU(dataset-level)={val_miou:.4f} | class IoU: "
                      + " ".join(f"{v:.3f}" for v in val_iou))
                if val_miou > best_miou:
                    best_miou, best_step = val_miou, step
                    torch.save(model.state_dict(), best_path)
                    print(f"  New best (val_mIoU={best_miou:.4f})")
        train_seconds = time.time() - t0
        mlflow.log_metric("best_val_miou", best_miou)
        mlflow.log_metric("best_step", best_step)
        mlflow.log_metric("skipped_nonfinite_steps", n_skipped)

        # ---- final test evaluation of the best checkpoint (never used for selection) ----
        model.load_state_dict(torch.load(best_path, map_location=device))
        test_ds = MixedSegmentationDataset(pd.read_csv(f"{args.splits_dir}/test.csv"), args.raw_images_dir,
                                           args.processed_dir, get_transforms("test"))
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.num_workers, pin_memory=device.type == "cuda")
        test = evaluate(model, test_loader, device)
        mlflow.log_metric("test_miou", test["mean_iou_corrected"])
        for name, v in zip(CLASS_NAMES, test["per_class_iou_corrected"]):
            mlflow.log_metric(f"test_iou_{name}", v)

        print(f"\nTest mIoU (corrected): {test['mean_iou_corrected']:.4f}")
        for name, v in zip(CLASS_NAMES, test["per_class_iou_corrected"]):
            print(f"  {name}: {v:.4f}")

        results = {
            "run_name": run_name, "args": vars(args), "git_commit": get_git_commit_hash(),
            "data": data_info, "best_val_miou_dataset_level": best_miou, "best_step": best_step,
            "test_miou_corrected": test["mean_iou_corrected"],
            "test_iou_corrected": dict(zip(CLASS_NAMES, test["per_class_iou_corrected"])),
            "test_miou_imagewise_legacy": test["mean_iou_imagewise_legacy"],
            "skipped_nonfinite_steps": n_skipped,
            "train_seconds": round(train_seconds, 1), "history": history,
        }
        (run_dir / "results.json").write_text(json.dumps(results, indent=2))  # written last = "run finished" marker
    print(f"Done. Results: {run_dir / 'results.json'}")


if __name__ == "__main__":
    main()