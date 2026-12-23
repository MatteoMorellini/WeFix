"""TIE* (Lu et al., 2025): translate images along inferred attribute directions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum, auto
from itertools import product
from typing import TYPE_CHECKING, override

import torch
import torch.nn.functional as F
from torch import Tensor

from wefix._settings import BENCHMARK

from ._base import BaseBaseline

if TYPE_CHECKING:
    from wefix.benchmarks import SPLIT

    from ._base import BaselineInputs

type ValueWords = tuple[tuple[str, ...], tuple[str, ...]]


class READOUT(StrEnum):
    """Class prompts: the release's single prompt or the 80-prompt ensemble."""

    SINGLE = auto()
    ENSEMBLE = auto()


class TRANSLATION(StrEnum):
    """Whether images are normalised before the shift; the two releases differ."""

    UNIT = auto()
    RAW = auto()


class TEMPLATE(StrEnum):
    """Prompt forms of the paper's Appendix I."""

    T1 = "T1"
    T2 = "T2"
    T3 = "T3"


class OBJECTS(StrEnum):
    """Which words describe an attribute value."""

    SELF = auto()
    SPECIFIC = auto()
    ROBUST = auto()


class PHRASING(StrEnum):
    """How template T1 introduces the word."""

    BACKGROUND = auto()
    PERSON = auto()
    OBJECT = auto()


@dataclass(frozen=True)
class SpuriousAttribute:
    """One attribute and its words per value, for every object set."""

    name: str
    phrasing: PHRASING
    words: dict[OBJECTS, ValueWords]

    def prompt(self, template: TEMPLATE, word: str) -> str:
        """One spurious prompt."""
        article = "an" if word[0] in "aeiou" else "a"
        background = self.phrasing is PHRASING.BACKGROUND
        if template is TEMPLATE.T1:
            if background:
                return f"a photo with {article} {word} background"
            preposition = "of" if self.phrasing is PHRASING.PERSON else "with"
            return f"a photo {preposition} {article} {word}"
        phrase = f"{word} background" if background else word
        return f"a photo with a spurious feature, {phrase}" if template is TEMPLATE.T2 else phrase


_GENDER: ValueWords = (
    ("female", "female celebrity", "woman"),
    ("male", "male celebrity", "man"),
)
_URBAN_SCENES: ValueWords = (
    ("alley", "street", "downtown", "crosswalk", "gas station", "garage", "driveway"),
    ("desert road", "field road", "forest road"),
)
_URBAN_OBJECTS: ValueWords = (
    ("fire hydrant", "stop sign", "street sign", "parking meter", "traffic light"),
    ("cow", "horse", "sheep"),
)
ATTRIBUTES: dict[BENCHMARK, tuple[SpuriousAttribute, ...]] = {
    BENCHMARK.WATERBIRDS: (
        SpuriousAttribute(
            "water",
            PHRASING.BACKGROUND,
            {
                OBJECTS.SELF: (("land",), ("water",)),
                OBJECTS.SPECIFIC: (
                    ("arable land", "farmland", "forest land", "grassland", "desert"),
                    ("sea", "lake", "river", "stream", "creek"),
                ),
                OBJECTS.ROBUST: (
                    ("land", "forest", "mountain", "terrain", "ground"),
                    ("water", "ocean", "sea", "lake", "river"),
                ),
            },
        ),
    ),
    BENCHMARK.CELEBA: (
        SpuriousAttribute(
            "male",
            PHRASING.PERSON,
            {
                OBJECTS.SELF: (("female",), ("male",)),
                OBJECTS.SPECIFIC: _GENDER,
                OBJECTS.ROBUST: _GENDER,
            },
        ),
    ),
    BENCHMARK.URBANCARS: (
        SpuriousAttribute(
            "background",
            PHRASING.BACKGROUND,
            {
                OBJECTS.SELF: (("urban",), ("country",)),
                OBJECTS.SPECIFIC: _URBAN_SCENES,
                OBJECTS.ROBUST: _URBAN_SCENES,
            },
        ),
        SpuriousAttribute(
            "object",
            PHRASING.OBJECT,
            {
                OBJECTS.SELF: (("urban object",), ("country object",)),
                OBJECTS.SPECIFIC: _URBAN_OBJECTS,
                OBJECTS.ROBUST: _URBAN_OBJECTS,
            },
        ),
    ),
}
CLASS_PROMPTS: dict[BENCHMARK, tuple[str, str]] = {
    BENCHMARK.WATERBIRDS: ("a photo of a landbird.", "a photo of a waterbird."),
    BENCHMARK.CELEBA: (
        "a photo of a celebrity with dark hair",
        "a photo of a celebrity with blond hair",
    ),
    BENCHMARK.URBANCARS: ("a photo of an urban car", "a photo of a country car"),
}
# UrbanCars has two attributes; the search also considers translating only one.
_TRANSLATED: tuple[tuple[str, ...], ...] = (("background", "object"), ("background",), ("object",))


class TIEStar(BaseBaseline):
    """TIE*: attribute values are inferred, not read.

    Each image is moved against its inferred value's direction by the mean projection of
    the training images with that value. One of 108 settings is chosen per backbone.
    """

    name = "tie_star"
    needs_attribute = True
    tuned = True

    @staticmethod
    def shift(
        inputs: BaselineInputs,
        raw: Tensor,
        attribute: SpuriousAttribute,
        template: TEMPLATE,
        objects: OBJECTS,
    ) -> Tensor:
        """Vector subtracted from every image, given raw embeddings."""
        prompts = [
            [attribute.prompt(template, word) for word in group]
            for group in attribute.words[objects]
        ]
        directions = torch.stack(
            [F.normalize(inputs.texts(group).double().mean(0), dim=0) for group in prompts]
        )
        cosine = F.normalize(inputs.raw_training.double(), dim=-1) @ directions.T
        inferred = cosine.argmax(1)
        scales = torch.stack(
            [
                cosine[inferred == value, value].mean()
                if (inferred == value).any()
                else cosine.new_zeros(())
                for value in range(len(directions))
            ]
        )
        return (scales[:, None] * directions)[(raw.double() @ directions.T).argmax(1)]

    @override
    def logits(self, inputs: BaselineInputs, split: SPLIT) -> dict[str, Tensor]:
        benchmark = inputs.benchmark.name
        attributes = ATTRIBUTES[benchmark]
        raw = inputs.raw(split)
        classes = {
            READOUT.SINGLE: inputs.texts(CLASS_PROMPTS[benchmark]),
            READOUT.ENSEMBLE: inputs.classifier,
        }
        starts = {
            TRANSLATION.UNIT: F.normalize(raw.double(), dim=-1),
            TRANSLATION.RAW: raw.double(),
        }
        shifts = {
            (template, objects, a.name): self.shift(inputs, raw, a, template, objects)
            for template, objects, a in product(TEMPLATE, OBJECTS, attributes)
        }
        result: dict[str, Tensor] = {}
        for readout, translation, template, objects, translated in product(
            READOUT, TRANSLATION, TEMPLATE, OBJECTS, _TRANSLATED
        ):
            used = [a for a in attributes if len(attributes) == 1 or a.name in translated]
            moved = starts[translation].clone()
            for attribute in used:
                moved = moved - shifts[template, objects, attribute.name]
            key = "|".join((readout, translation, template, objects, "+".join(translated)))
            result[key] = F.normalize(moved, dim=-1).float() @ classes[readout].T
        return result
