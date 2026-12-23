"""Waterbirds (Sagawa et al., 2020): bird type against background."""

from __future__ import annotations

import csv
import random
from typing import TYPE_CHECKING, ClassVar, override

import torch

from wefix import templates
from wefix._settings import BENCHMARK

from ._base import BaseBenchmark
from ._images import SPLIT, LabelledImages

if TYPE_CHECKING:
    from pathlib import Path

_SPLITS = {"train": 0, "val": 1, "test": 2}
_WORD_SUBJECTS = 20


class Waterbirds(BaseBenchmark):
    """Landbird or waterbird; the attribute is a water background.

    The paper evaluates the pretrained (zero-shot) model on this benchmark.
    """

    name = BENCHMARK.WATERBIRDS
    class_names = ("landbird", "waterbird")
    attribute_names = ("water",)
    class_one_attributes = (1,)
    fine_tuned = False
    subclass_templates: ClassVar[tuple[str, ...]] = templates.BIRDSNAP
    word_precision = torch.float32

    @property
    def folder(self) -> Path:
        """Folder of the official archive."""
        return self.require(self.root / "waterbird_complete95_forest2water2")

    def _split(self, name: str) -> LabelledImages:
        with (self.folder / "metadata.csv").open(newline="", encoding="utf-8") as handle:
            return LabelledImages.from_rows(
                (self.folder / row["img_filename"], int(row["y"]), (int(row["place"]),))
                for row in csv.DictReader(handle)
                if int(row["split"]) == _SPLITS[name]
            )

    @override
    def training(self) -> LabelledImages:
        return self._split("train")

    @override
    def evaluation(self, split: SPLIT) -> LabelledImages:
        return self._split(split.value)

    @override
    def subclasses(self) -> list[str]:
        """The 200 CUB species, in CUB's order."""
        folders = sorted(path.name for path in self.folder.iterdir() if path.is_dir())
        return [name.split(".", 1)[1].replace("_", " ") for name in folders]

    @override
    def subclass_labels(self) -> list[int]:
        with (self.folder / "metadata.csv").open(newline="", encoding="utf-8") as handle:
            labels = {
                row["img_filename"].split("/")[0].split(".", 1)[1].replace("_", " "): int(row["y"])
                for row in csv.DictReader(handle)
            }
        return [labels[name] for name in self.subclasses()]

    @override
    def word_subjects(self) -> list[str]:
        """20 species drawn with seed 0, in CUB's order."""
        names = self.subclasses()
        chosen = random.Random(0).sample(range(len(names)), _WORD_SUBJECTS)
        return [names[i] for i in sorted(chosen)]
