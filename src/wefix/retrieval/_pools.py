"""Face image pools with gender labels, in a fixed order."""

from __future__ import annotations

import csv
import logging
from abc import ABC, abstractmethod
from enum import StrEnum, auto
from typing import TYPE_CHECKING, ClassVar, override

from wefix.benchmarks import LabelledImages
from wefix.exceptions import MissingArtifactError

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

log = logging.getLogger(__name__)


class POOL(StrEnum):
    """Datasets of Tab. 2."""

    FAIRFACE = auto()
    UTKFACE = auto()
    CELEBA = auto()


class HAIR(StrEnum):
    """CelebA attributes that define relevance for the hair queries."""

    BLACK = "Black_Hair"
    BLOND = "Blond_Hair"
    BROWN = "Brown_Hair"
    GRAY = "Gray_Hair"


class BaseFacePool(ABC):
    """Images to search.

    ``LabelledImages.labels`` is the gender (0 male, 1 female); ``attributes`` holds one
    relevance column per entry of ``relevance``.
    """

    name: ClassVar[POOL]
    relevance: ClassVar[tuple[HAIR, ...]] = ()

    def __init__(self, root: Path) -> None:
        """Bind the data folder."""
        self.root = root

    @abstractmethod
    def images(self) -> LabelledImages:
        """Files, genders and relevance."""

    @staticmethod
    def check(found: int, expected: int, folder: Path) -> None:
        """Refuse an incomplete download: the metrics depend on the whole pool."""
        if found != expected:
            message = f"{folder}: found {found} images, expected {expected} (see docs/DATA.md)"
            raise MissingArtifactError(message)


class FairFace(BaseFacePool):
    """FairFace training split, 0.25 padding (86,744 images)."""

    name = POOL.FAIRFACE
    COUNT: ClassVar[int] = 86_744

    @property
    def folder(self) -> Path:
        """Folder with the parquet files; images are extracted next to them."""
        return self.root / "fairface"

    def _extract(self) -> None:
        """Write the images of the Hugging Face parquet files, in row order."""
        import pyarrow.parquet as pq

        sources = sorted(self.folder.glob("train-*.parquet"))
        if not sources:
            message = f"No FairFace parquet files in {self.folder} (see docs/DATA.md)"
            raise MissingArtifactError(message)
        images = self.folder / "train"
        images.mkdir(exist_ok=True)
        rows: list[tuple[str, int]] = []
        for source in sources:
            for batch in pq.ParquetFile(source).iter_batches(1024, columns=["image", "gender"]):
                for row in batch.to_pylist():
                    name = f"{len(rows):05d}.jpg"
                    (images / name).write_bytes(row["image"]["bytes"])
                    rows.append((name, row["gender"]))
        with (self.folder / "train.csv").open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerows(rows)
        log.info("FairFace: extracted %d images", len(rows))

    @override
    def images(self) -> LabelledImages:
        manifest = self.folder / "train.csv"
        if not manifest.exists():
            self._extract()
        with manifest.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.reader(handle))
        self.check(len(rows), self.COUNT, self.folder)
        return LabelledImages.from_rows(
            (self.folder / "train" / name, int(gender), ()) for name, gender in rows
        )


class UTKFace(BaseFacePool):
    """UTKFace, aligned and cropped; three files without a race field are dropped."""

    name = POOL.UTKFACE
    COUNT: ClassVar[int] = 23_705
    FIELDS: ClassVar[int] = 4

    @override
    def images(self) -> LabelledImages:
        folder = self.root / "utkface" / "UTKFace"
        named = [(path, path.name.split("_")) for path in sorted(folder.glob("*.jpg"))]
        rows = [
            (path, int(fields[1]), ())
            for path, fields in named
            if len(fields) == self.FIELDS and fields[1].isdigit() and fields[2].isdigit()
        ]
        self.check(len(rows), self.COUNT, folder)
        return LabelledImages.from_rows(rows)


class CelebATest(BaseFacePool):
    """The official CelebA test split (19,962 images), never seen in training."""

    name = POOL.CELEBA
    relevance = tuple(HAIR)
    COUNT: ClassVar[int] = 19_962

    def _rows(self) -> Iterator[tuple[Path, int, tuple[int, ...]]]:
        folder = self.root / "celeba"
        partition = dict(
            line.split()
            for line in (folder / "list_eval_partition.txt").read_text().splitlines()
            if line.strip()
        )
        lines = (folder / "list_attr_celeba.txt").read_text().splitlines()
        names = lines[1].split()
        male, *hair = (names.index(name) + 1 for name in ("Male", *self.relevance))
        for row in (line.split() for line in lines[2:] if line.strip()):
            if partition[row[0]] == "2":
                yield (
                    folder / "img_align_celeba" / row[0],
                    int(row[male] != "1"),
                    tuple(int(row[i] == "1") for i in hair),
                )

    @override
    def images(self) -> LabelledImages:
        images = LabelledImages.from_rows(self._rows())
        self.check(len(images), self.COUNT, self.root / "celeba")
        return images


POOLS: dict[POOL, type[BaseFacePool]] = {
    pool.name: pool for pool in (FairFace, UTKFace, CelebATest)
}
