"""Download only the files load_products.py needs (no images).

uv run python scripts/download_subset.py --limit 1500
"""
import argparse
import csv
import shutil
from pathlib import Path

import kagglehub

from load_products import pick

DATASET = "paramaggarwal/fashion-product-images-dataset"
OUT = Path(__file__).parent.parent / "data" / "fashion-dataset"


def fetch(name):
    """Download one file into OUT, skipping files already there."""
    target = OUT / name
    if not target.exists():
        source = kagglehub.dataset_download(DATASET, path=f"fashion-dataset/{name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source, target)
    return target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=1500)
    args = parser.parse_args()

    fetch("images.csv")
    with open(fetch("styles.csv"), encoding="utf-8") as f:
        chosen = pick(list(csv.DictReader(f)), args.limit)

    failed = 0
    for i, row in enumerate(chosen, 1):
        try:
            fetch(f"styles/{row['id']}.json")
        except Exception as error:
            failed += 1
            print(f"Skipped {row['id']}: {error}")
            if failed >= 20:
                raise SystemExit("Too many failures. Wait a while, then run again.")
        if i % 100 == 0:
            print(f"{i}/{len(chosen)}")
    print(f"Done. {len(chosen) - failed} product files in {OUT}")


if __name__ == "__main__":
    main()
