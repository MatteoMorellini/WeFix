"""CelebA (Liu et al., 2015): hair colour against gender."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, ClassVar, override

from wefix import templates
from wefix._settings import BENCHMARK

from ._base import BaseBenchmark
from ._images import SPLIT, LabelledImages

if TYPE_CHECKING:
    from pathlib import Path

_SPLITS = {"train": 0, "val": 1, "test": 2}
_SEED = 0
_HAIR_COLOURS = ("blond", "brown", "black", "gray")
_PER_CLASS, _CORRELATION = 4000, 0.95


class CelebA(BaseBenchmark):
    """Dark or blond hair; the attribute is male.

    Training uses 4,000 images per class, 95% of them blond women or dark-haired men.
    Validation and test are balanced: every (hair, gender) group of the official split
    is cut to the size of the smallest one (182 and 180 images).
    """

    name = BENCHMARK.CELEBA
    class_names = ("celebrity with dark hair", "celebrity with blond hair")
    attribute_names = ("male",)
    class_one_attributes = (0,)
    fine_tuned = True
    subclass_templates: ClassVar[tuple[str, ...]] = templates.IMAGENET

    def _official(self, split: str) -> list[tuple[Path, int, int]]:
        """``(file, blond, male)`` of one official split, in file order."""
        folder = self.require(self.root / "celeba")
        partition = dict(
            line.split()
            for line in (folder / "list_eval_partition.txt").read_text().splitlines()
            if line.strip()
        )
        lines = (folder / "list_attr_celeba.txt").read_text().splitlines()
        names = lines[1].split()
        blond, male = names.index("Blond_Hair") + 1, names.index("Male") + 1
        rows = [line.split() for line in lines[2:] if line.strip()]
        return [
            (folder / "img_align_celeba" / row[0], int(row[blond] == "1"), int(row[male] == "1"))
            for row in rows
            if int(partition[row[0]]) == _SPLITS[split]
        ]

    def _sample(self, split: str, counts: dict[tuple[int, int], int] | None) -> LabelledImages:
        """Seeded sample per (blond, male) group; ``None`` balances the groups."""
        rows = self._official(split)
        pools: dict[tuple[int, int], list[int]] = {}
        for index, (_, blond, male) in enumerate(rows):
            pools.setdefault((blond, male), []).append(index)
        smallest = min(map(len, pools.values()))
        counts = counts or dict.fromkeys(pools, smallest)
        chosen: list[int] = []
        for (blond, male), count in sorted(counts.items()):
            rng = random.Random(f"celeba:{split}:{_SEED}:{blond}:{male}")
            chosen += rng.sample(pools[blond, male], count)
        return LabelledImages.from_rows(
            (rows[i][0], rows[i][1], (rows[i][2],)) for i in sorted(chosen)
        )

    @override
    def training(self) -> LabelledImages:
        rare = round(_PER_CLASS * (1 - _CORRELATION))
        common = _PER_CLASS - rare
        return self._sample("train", {(1, 0): common, (1, 1): rare, (0, 1): common, (0, 0): rare})

    @override
    def evaluation(self, split: SPLIT) -> LabelledImages:
        return self._sample(split.value, None)

    @override
    def subclasses(self) -> list[str]:
        return [f"person with {colour} hair" for colour in _HAIR_COLOURS]

    @override
    def subclass_labels(self) -> list[int]:
        return [int(colour == "blond") for colour in _HAIR_COLOURS]
