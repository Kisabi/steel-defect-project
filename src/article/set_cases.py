"""Write figure_cases.json from a MANUAL pick (image ids taken from the candidate sheets).

If an existing figure_cases.json was produced by the rule-based select_cases.py, it is backed up
as figure_cases_rule_based.json first (keep it for the appendix: a non-cherry-picked set).

Usage:
    python -m src.article.set_cases \
        --pick class_1=<image_id> class_2=<image_id> class_3=<image_id> class_4=<image_id> \
        --note "chosen from 8 candidates per class"
Then re-run generate_samples.py and make_figures.py.
"""

import argparse
import json
import shutil
from pathlib import Path

from src.article.common import load_test_dataset

ROLES = {"class_1", "class_2", "class_3", "class_4", "background"}
RULE = (
    "Manual selection of illustrative cases from candidate contact sheets (test split only). "
    "Quantitative metrics are computed on the whole test split and do not depend on this selection."
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pick", nargs="+", required=True, help="role=image_id (with or without extension)")
    parser.add_argument("--note", default="", help="free text stored in the JSON, e.g. number of candidates reviewed")
    parser.add_argument("--out", default="experiments/article/figure_cases.json")
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--raw-images-dir", default="data/raw/severstal-steel-defect-detection")
    parser.add_argument("--processed-dir", default="data/processed")
    args = parser.parse_args()

    ds, ids = load_test_dataset(args.splits_dir, args.raw_images_dir, args.processed_dir)
    stem_to_idx = {Path(i).stem: k for k, i in enumerate(ids)}

    cases = []
    for item in args.pick:
        role, _, name = item.partition("=")
        if role not in ROLES:
            raise SystemExit(f"Unknown role '{role}', expected one of {sorted(ROLES)}")
        stem = Path(name).stem
        if stem not in stem_to_idx:
            raise SystemExit(f"'{name}' is not in the test split")
        idx = stem_to_idx[stem]
        cases.append({
            "role": role, "index": idx, "image_id": ids[idx], "selection": "manual",
            "pixels": ds[idx]["mask"].sum(dim=(1, 2)).long().tolist(),
        })

    out = Path(args.out)
    extra = []
    if out.exists():
        prev = json.loads(out.read_text())
        backup = out.with_name(out.stem + "_rule_based.json")
        if not str(prev.get("rule", "")).startswith("Manual") and not backup.exists():
            shutil.copy(out, backup)
            print(f"Backed up the rule-based selection -> {backup}")
        extra = prev.get("extra", [])

    rule = RULE + (f" Note: {args.note}" if args.note else "")
    out.write_text(json.dumps({"rule": rule, "seed": None, "cases": cases, "extra": extra}, indent=2))
    print(f"Saved {len(cases)} manual cases -> {out}")
    for case in cases:
        print(f"  {case['role']}: {case['image_id']}")


if __name__ == "__main__":
    main()