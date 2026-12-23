"""Unpack the Kaggle copy of CelebA into the official text layout."""

import csv
import shutil
import sys
import zipfile
from pathlib import Path

IMAGES = 202_599


def rewrite(source: Path, target: Path, *, header: bool) -> None:
    with source.open(newline="") as handle:
        names, *rows = csv.reader(handle)
    if len(rows) != IMAGES:
        sys.exit(f"{source}: expected {IMAGES} rows, found {len(rows)}")
    lines = [str(len(rows)), " ".join(names[1:])] if header else []
    target.write_text("\n".join([*lines, *(" ".join(row) for row in rows)]) + "\n")


def main() -> None:
    folder = Path(sys.argv[1])
    staging = folder / "unpacked"
    with zipfile.ZipFile(folder / "celeba.zip") as archive:
        archive.extractall(staging)
    rewrite(staging / "list_attr_celeba.csv", folder / "list_attr_celeba.txt", header=True)
    rewrite(staging / "list_eval_partition.csv", folder / "list_eval_partition.txt", header=False)
    # The archive nests the folder once: img_align_celeba/img_align_celeba/*.jpg
    first = next((staging / "img_align_celeba").rglob("*.jpg"))
    shutil.move(first.parent, folder / "img_align_celeba")
    shutil.rmtree(staging)


if __name__ == "__main__":
    main()
