"""How each method acts on new images and new queries.

Every method keeps the edit it has in Tab. 1 for the same CelebA model; nothing is tuned
on the retrieval pools.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar, override

import torch
import torch.nn.functional as F
from torch import Tensor

from wefix._pipeline import SCORERS, VARIANT
from wefix._settings import Backbone
from wefix.baselines import (
    B2T,
    SITH,
    TIE_ATTRIBUTES,
    TTR,
    DialPlus,
    OrthCali,
    PrismMini,
    RoboShot,
    TextSpan,
    TIEObjects,
    TIEStar,
    TIETemplate,
)
from wefix.benchmarks import SPLIT, ImageLoader
from wefix.exceptions import MissingArtifactError
from wefix.removing import Budget

if TYPE_CHECKING:
    from collections.abc import Sequence

    from wefix.baselines import BaselineInputs
    from wefix.benchmarks import LabelledImages

    from ._queries import Query


class BaseRetriever(ABC):
    """Unit embeddings of images and queries under one method."""

    name: ClassVar[str]

    def __init__(self, inputs: BaselineInputs) -> None:
        """Bind the fine-tuned CelebA setting."""
        self.inputs = inputs

    @abstractmethod
    def images(self, pool: LabelledImages, raw: Tensor) -> Tensor:
        """Unit embeddings of the pool; ``raw`` holds the unedited model's."""

    def queries(self, queries: Sequence[Query]) -> Tensor:
        """Unit embeddings of the queries."""
        return self.inputs.texts([query.text for query in queries])


class PlainImages(BaseRetriever):
    """Methods that leave the images alone."""

    @override
    def images(self, pool: LabelledImages, raw: Tensor) -> Tensor:
        return F.normalize(raw, dim=-1)


class BaseWeightEdit(BaseRetriever):
    """Methods that edit the image encoder's weights."""

    @abstractmethod
    def mask(self) -> tuple[Tensor, Tensor]:
        """Removed components and their constants."""

    @override
    def images(self, pool: LabelledImages, raw: Tensor) -> Tensor:
        run = self.inputs.run
        run.editor.apply(*self.mask())
        try:
            dataset = pool.dataset(run.model.transform)
            return run.model.encode_images(ImageLoader.make(dataset, workers=run.workers))
        finally:
            run.editor.restore()


#######################################################################################
# METHODS
#######################################################################################


class BaseModel(PlainImages):
    """The fine-tuned model without an edit."""

    name = "base"


class WeFixRetriever(BaseWeightEdit):
    """WeFix with the budget selected on CelebA."""

    name = VARIANT.WEFIX.value
    variant: ClassVar[VARIANT] = VARIANT.WEFIX

    @override
    def mask(self) -> tuple[Tensor, Tensor]:
        run = self.inputs.run
        path = run.workspace.output(run.setting) / f"{self.variant.value}.json"
        if not path.exists():
            message = f"{path} not found: run `wefix run` on this CelebA setting first"
            raise MissingArtifactError(message)
        budget = int(json.loads(path.read_text(encoding="utf-8"))["budget"])
        scores = run.scores(run.directions(self.variant), SCORERS[self.variant])
        return Budget.top(scores, budget), run.reference.coefficients


class WeFixPlusRetriever(WeFixRetriever):
    """WeFix+ with the budget selected on CelebA."""

    name = VARIANT.WEFIX_PLUS.value
    variant = VARIANT.WEFIX_PLUS


class SITHRetriever(BaseWeightEdit):
    """SITH with its frozen decisions."""

    name = SITH.name

    @override
    def mask(self) -> tuple[Tensor, Tensor]:
        return SITH.mask(self.inputs)


class OrthCaliRetriever(PlainImages):
    """Orth-Cali's CelebA projection applied to the queries."""

    name = OrthCali.name

    @override
    def queries(self, queries: Sequence[Query]) -> Tensor:
        return OrthCali.edit(self.inputs, super().queries(queries))


class PrismMiniRetriever(BaseRetriever):
    """PRISM-mini's projection, not renormalised, as in the release."""

    name = PrismMini.name

    @override
    def images(self, pool: LabelledImages, raw: Tensor) -> Tensor:
        return F.normalize(raw, dim=-1) @ PrismMini.projection(self.inputs).T


class RoboShotRetriever(BaseRetriever):
    """RoboShot's CelebA insights applied to the images."""

    name = RoboShot.name

    @override
    def images(self, pool: LabelledImages, raw: Tensor) -> Tensor:
        edited = F.normalize(raw, dim=-1).double() @ RoboShot.linear_map(self.inputs).T
        return F.normalize(edited, dim=-1).float()


class TIEStarRetriever(BaseRetriever):
    """TIE* with the setting selected for both backbones of Tab. 2."""

    name = TIEStar.name

    @override
    def images(self, pool: LabelledImages, raw: Tensor) -> Tensor:
        moved = F.normalize(raw.double(), dim=-1)
        for attribute in TIE_ATTRIBUTES[self.inputs.benchmark.name]:
            moved = moved - TIEStar.shift(
                self.inputs, raw, attribute, TIETemplate.T1, TIEObjects.ROBUST
            )
        return F.normalize(moved, dim=-1).float()


class TextSpanRetriever(BaseRetriever):
    """TextSpan with its frozen heads and the CelebA training means."""

    name = TextSpan.name

    @override
    def images(self, pool: LabelledImages, raw: Tensor) -> Tensor:
        (edited,) = TextSpan.edited(self.inputs, pool)
        return F.normalize(edited, dim=-1).float()


class B2TRetriever(PlainImages):
    """Average of the query with and without each keyword found on CelebA."""

    name = B2T.name
    SETTING: ClassVar[str] = "clipcap|ViT-B-32|gt1|nofilter"  # selected for both backbones

    @override
    def queries(self, queries: Sequence[Query]) -> Tensor:
        words = ["", *B2T.keywords(self.inputs)[self.SETTING]]
        return torch.stack(
            [
                F.normalize(self.inputs.texts([q.with_keyword(w) for w in words]).mean(0), dim=0)
                for q in queries
            ]
        )


class TTRRetriever(BaseRetriever):
    """TTR's CelebA query and selected setting."""

    name = TTR.name

    @override
    def images(self, pool: LabelledImages, raw: Tensor) -> Tensor:
        run = self.inputs.run
        setting = next(TTR().settings(self.inputs))
        return TTR.stream(run.model, pool.dataset(run.model.transform), setting, run.workers)


class DialPlusRetriever(BaseRetriever):
    """DIAL+ fitted on the CelebA test images; candidates are detected in each pool."""

    name = DialPlus.name

    @override
    def images(self, pool: LabelledImages, raw: Tensor) -> Tensor:
        return DialPlus.fit(self.inputs, SPLIT.TEST).apply(raw)


RETRIEVERS: dict[str, type[BaseRetriever]] = {
    method.name: method
    for method in (
        BaseModel,
        OrthCaliRetriever,
        PrismMiniRetriever,
        TIEStarRetriever,
        TextSpanRetriever,
        SITHRetriever,
        B2TRetriever,
        TTRRetriever,
        DialPlusRetriever,
        RoboShotRetriever,
        WeFixRetriever,
        WeFixPlusRetriever,
    )
}
RETRIEVAL_BACKBONES: tuple[Backbone, ...] = (
    Backbone("ViT-B-16", "openai"),
    Backbone("ViT-B-32", "laion2b_s34b_b79k"),
)
