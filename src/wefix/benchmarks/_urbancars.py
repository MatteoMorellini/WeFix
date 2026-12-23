"""UrbanCars (Li et al., 2023): car type against background and co-occurring object."""

from __future__ import annotations

import json
import random
from itertools import product
from typing import ClassVar, TypedDict, override

from wefix import templates
from wefix._settings import BENCHMARK

from ._base import BaseBenchmark
from ._images import SPLIT, LabelledImages

_KINDS = ("urban", "country")
_WORD_SUBJECTS_PER_CLASS = 20


class CarModel(TypedDict):
    """One Stanford Cars model; ``body_type`` is 0 for urban, 1 for country cars."""

    name: str
    body_type: int


class UrbanCars(BaseBenchmark):
    """Urban or country car; the attributes are the background and an object.

    Both attributes agree with the class in 95% of the training images and are
    balanced in validation and test (125 images per group).
    """

    name = BENCHMARK.URBANCARS
    class_names = ("urban car", "country car")
    attribute_names = ("background", "object")
    class_one_attributes = (1, 1)
    fine_tuned = True
    subclass_templates: ClassVar[tuple[str, ...]] = templates.STANFORD_CARS

    def _split(self, name: str, ratio: float) -> LabelledImages:
        folder = self.require(self.root / "urbancars" / f"bg-{ratio}_co_occur_obj-{ratio}" / name)
        groups = product(enumerate(_KINDS), repeat=3)
        return LabelledImages.from_rows(
            (file, car, (background, thing))
            for (car, c), (background, b), (thing, o) in groups
            for file in sorted((folder / f"obj-{c}_bg-{b}_co_occur_obj-{o}").glob("*.jpg"))
        )

    @override
    def training(self) -> LabelledImages:
        return self._split("train", 0.95)

    @override
    def evaluation(self, split: SPLIT) -> LabelledImages:
        return self._split(split.value, 0.5)

    def _models(self) -> list[CarModel]:
        path = self.require(self.root / "urbancars" / "car_models.json")
        return json.loads(path.read_text(encoding="utf-8"))

    @override
    def subclasses(self) -> list[str]:
        """The 196 Stanford Cars models."""
        return [model["name"] for model in self._models()]

    @override
    def subclass_labels(self) -> list[int]:
        return [model["body_type"] for model in self._models()]

    @override
    def word_subjects(self) -> list[str]:
        """20 urban and 20 country models, drawn with seed 0."""
        rng = random.Random(0)
        models = self._models()
        return [
            name
            for body in (0, 1)
            for name in rng.sample(
                [m["name"] for m in models if m["body_type"] == body], _WORD_SUBJECTS_PER_CLASS
            )
        ]
