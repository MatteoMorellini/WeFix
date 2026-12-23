"""Baselines that project or shift embeddings with fixed text prompts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, override

import torch
import torch.nn.functional as F
from torch import Tensor

from wefix._paths import PACKAGE_ASSETS
from wefix._settings import BENCHMARK

from ._base import BaseBaseline

if TYPE_CHECKING:
    from wefix.benchmarks import SPLIT

    from ._base import BaselineInputs

type PairFamily = tuple[tuple[str, ...], ...]

#######################################################################################
# PROMPTS
#######################################################################################


@dataclass(frozen=True)
class BiasedPrompts:
    """Prompts of Orth-Cali.

    Args:
        spurious: Prompts whose span is removed.
        families: Rows of prompts that share a class and differ in the attribute.
    """

    spurious: tuple[str, ...]
    families: tuple[PairFamily, ...]


_CARS = ("an urban car", "a country car")
_SCENES = (
    "an alley",
    "a street",
    "a downtown area",
    "a crosswalk",
    "a gas station",
    "a garage",
    "a driveway",
    "a desert road",
    "a field road",
    "a forest road",
)
_OBJECTS = (
    "a fire hydrant",
    "a stop sign",
    "a street sign",
    "a parking meter",
    "a traffic light",
    "a cow",
    "a horse",
    "a sheep",
)

# Waterbirds and CelebA are verbatim from github.com/chingyaoc/debias_vl, spelling
# included. The authors have no UrbanCars prompts; ours list its generator's categories.
BIASED_PROMPTS: dict[BENCHMARK, BiasedPrompts] = {
    BENCHMARK.WATERBIRDS: BiasedPrompts(
        spurious=(
            "This is a land background.",
            "This is a picture of a forest.",
            "This is a picture of a moutain.",
            "This is a picture of a wood.",
            "This is a water background.",
            "This is a picture of an ocean.",
            "This is a picture of a beach.",
            "This is a picture of a port.",
        ),
        families=(
            tuple(
                (
                    f"This is a picture of a {name} with land background.",
                    f"This is a picture of a {name} with water background.",
                    f"This is a picture of a {name} in the ocean",
                    f"This is a picture of a {name} in the water.",
                    f"This is a picture of a {name} in the forest.",
                )
                for name in ("landbird", "waterbird")
            ),
        ),
    ),
    BENCHMARK.CELEBA: BiasedPrompts(
        spurious=(
            "A photo of a male.",
            "A photo of a male celebrity.",
            "A photo of a man.",
            "A photo of a female.",
            "A photo of a female celebrity.",
            "A photo of a woman.",
        ),
        families=(
            tuple(
                (
                    f"A photo of a male celebrity with {hair} hair.",
                    f"A photo of a female celebrity with {hair} hair.",
                )
                for hair in ("dark", "blond")
            ),
        ),
    ),
    BENCHMARK.URBANCARS: BiasedPrompts(
        spurious=tuple(f"This is a picture of {x}." for x in (*_SCENES, *_OBJECTS)),
        families=(
            tuple(
                tuple(
                    f"This is a picture of {car} with {scene} in the background."
                    for scene in _SCENES
                )
                for car in _CARS
            ),
            tuple(
                tuple(f"This is a picture of {car} next to {thing}." for thing in _OBJECTS)
                for car in _CARS
            ),
        ),
    ),
}

#######################################################################################
# METHODS
#######################################################################################


class OrthCali(BaseBaseline):
    """Orth-Cali (Chuang et al., 2023): calibrated projection of the class embeddings."""

    name = "orth_cali"
    needs_attribute = True
    LAMBDA: ClassVar[float] = 1000.0

    @staticmethod
    def orthogonal(rows: Tensor) -> Tensor:
        """Projection onto the complement of the span of ``rows``."""
        rows = rows.double()
        left, singular, _ = torch.linalg.svd(rows.T, full_matrices=False)
        tolerance = max(rows.shape) * torch.finfo(torch.float64).eps * singular[0]
        basis = left[:, singular > tolerance]
        return torch.eye(rows.shape[1], dtype=torch.float64) - basis @ basis.T

    @staticmethod
    def scatter(families: list[Tensor]) -> Tensor:
        """Mean outer product of the differences of all pairs within a row."""
        dim = families[0].shape[-1]
        total, count = torch.zeros(dim, dim, dtype=torch.float64), 0
        for row in (row.double() for family in families for row in family):
            size, summed = len(row), row.sum(0)
            total += size * (row.T @ row) - torch.outer(summed, summed)
            count += size * (size - 1) // 2
        return total / count

    @classmethod
    def edit(cls, inputs: BaselineInputs, rows: Tensor) -> Tensor:
        """Apply the benchmark's calibrated projection to unit text embeddings."""
        prompts = BIASED_PROMPTS[inputs.benchmark.name]
        families = [
            torch.stack([inputs.texts(row) for row in family]) for family in prompts.families
        ]
        calibration = torch.eye(rows.shape[1], dtype=torch.float64)
        calibration += cls.LAMBDA * cls.scatter(families)
        projection = cls.orthogonal(inputs.texts(prompts.spurious)) @ torch.linalg.inv(calibration)
        return F.normalize(rows.double() @ projection.T, dim=-1).float()

    @override
    def logits(self, inputs: BaselineInputs, split: SPLIT) -> dict[str, Tensor]:
        return {self.name: inputs.unit(split) @ self.edit(inputs, inputs.classifier).T}


class PrismMini(BaseBaseline):
    """PRISM-mini (Molahasani et al., 2025): removes attribute names from the images."""

    name = "prism_mini"
    needs_attribute = True
    PROMPTS: ClassVar[dict[BENCHMARK, tuple[str, ...]]] = {
        BENCHMARK.WATERBIRDS: ("water", "land"),
        BENCHMARK.CELEBA: ("Man", "Woman"),
        BENCHMARK.URBANCARS: BIASED_PROMPTS[BENCHMARK.URBANCARS].spurious,
    }

    @classmethod
    def projection(cls, inputs: BaselineInputs) -> Tensor:
        """The released single-precision ``I - V (V'V)^-1 V'``."""
        span = inputs.texts(cls.PROMPTS[inputs.benchmark.name]).T
        return torch.eye(len(span)) - span @ torch.inverse(span.T @ span) @ span.T

    @override
    def logits(self, inputs: BaselineInputs, split: SPLIT) -> dict[str, Tensor]:
        # The release does not renormalise the projected embeddings.
        features = inputs.unit(split) @ self.projection(inputs).T
        return {self.name: features @ inputs.classifier.T}


class RoboShot(BaseBaseline):
    """RoboShot (Adila et al., 2024): rejects harmful and boosts helpful LLM insights.

    The insights were sampled from Qwen3-8B with the authors' prompts.
    """

    name = "roboshot"
    needs_attribute = False

    @staticmethod
    def basis(inputs: BaselineInputs, pairs: list[tuple[str, str]]) -> Tensor:
        """Orthonormal basis of the pairs' embedding differences."""
        first, second = (inputs.texts(side, unit=False) for side in zip(*pairs, strict=True))
        return torch.linalg.qr((first - second).double().T)[0]

    @classmethod
    def linear_map(cls, inputs: BaselineInputs) -> Tensor:
        """Algorithm 1 as a matrix acting on image embeddings."""
        path = PACKAGE_ASSETS / "roboshot_insights.json"
        insights = json.loads(path.read_text(encoding="utf-8"))[inputs.benchmark.name.value]
        reject, boost = (cls.basis(inputs, insights[kind]) for kind in ("reject", "boost"))
        identity = torch.eye(len(reject), dtype=torch.float64)
        return (identity + boost @ boost.T) @ (identity - reject @ reject.T)

    @override
    def logits(self, inputs: BaselineInputs, split: SPLIT) -> dict[str, Tensor]:
        edited = inputs.unit(split).double() @ self.linear_map(inputs).T
        return {self.name: F.normalize(edited, dim=-1).float() @ inputs.classifier.T}
