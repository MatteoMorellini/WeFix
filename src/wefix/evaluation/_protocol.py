"""Evaluate edits: choose the budget on validation, then test once."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Self

import torch
import torch.nn.functional as F
from torch import Tensor

from wefix.benchmarks import SPLIT, ImageLoader
from wefix.removing import Budget, ComponentEditor

from ._metrics import GroupMetrics

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from wefix.benchmarks import BaseBenchmark, LabelledImages
    from wefix.clip import CLIPModel


@dataclass(frozen=True)
class CachedSplit:
    """Images of a split with the tokens that enter the first edited block.

    The blocks before it never change, so each edit re-runs only the last ones.
    """

    images: LabelledImages
    tokens: Tensor

    @classmethod
    @torch.inference_mode()
    def build(
        cls, model: CLIPModel, first: int, images: LabelledImages, batch_size: int, workers: int
    ) -> Self:
        """Run the unedited blocks once."""
        encoder = model.image_encoder
        rows = []
        loader = ImageLoader.make(images.dataset(model.transform), batch_size, workers)
        for batch, _ in loader:
            tokens = encoder.embed(batch.to(model.device))
            for block in encoder.layers[:first]:
                tokens = block(tokens)
            rows.append(tokens.cpu())
        return cls(images, torch.cat(rows))


@dataclass(frozen=True)
class EditResult:
    """Outcome of one edit on one setting."""

    budget: int
    validation: GroupMetrics
    test: GroupMetrics
    test_logits: Tensor


class EditEvaluator:
    """Applies masks to one model and measures validation and test accuracy."""

    def __init__(
        self,
        model: CLIPModel,
        benchmark: BaseBenchmark,
        editor: ComponentEditor,
        classifier: Tensor,
        *,
        batch_size: int = 128,
        workers: int = 8,
    ) -> None:
        """Cache both splits; ``classifier`` holds the two class embeddings."""
        self.model, self.editor = model, editor
        self.classifier = classifier.to(model.device)
        self.batch_size = batch_size
        editor.restore()
        self.splits = {
            split: CachedSplit.build(
                model, editor.first, benchmark.evaluation(split), batch_size, workers
            )
            for split in SPLIT
        }

    @torch.inference_mode()
    def features(self, split: SPLIT) -> Tensor:
        """Unit image embeddings of the currently applied edit."""
        encoder, rows = self.model.image_encoder, []
        for batch in self.splits[split].tokens.split(self.batch_size):
            tokens = batch.to(self.model.device)
            for block in encoder.layers[self.editor.first :]:
                tokens = block(tokens)
            rows.append(F.normalize(encoder.finish(tokens).float(), dim=-1))
        return torch.cat(rows)

    def logits(self, mask: Tensor, constants: Tensor, split: SPLIT) -> Tensor:
        """Class similarities after removing the masked components.

        The weights are restored afterwards, so later stages see the unedited model.
        """
        return self.edited_logits(partial(self.editor.apply, mask, constants), split)

    def edited_logits(self, apply: Callable[[], None], split: SPLIT) -> Tensor:
        """Class similarities under any edit; the original weights are put back."""
        apply()
        try:
            return (self.features(split) @ self.classifier.T).cpu()
        finally:
            self.editor.restore()

    def measure(self, mask: Tensor, constants: Tensor, split: SPLIT) -> GroupMetrics:
        """Metrics after removing the masked components."""
        logits = self.logits(mask, constants, split)
        return GroupMetrics.compute(logits, self.splits[split].images)

    def select(self, scores: Tensor, constants: Tensor, budgets: Sequence[int] = ()) -> int:
        """Budget with the best validation worst group; ties: accuracy, smaller edit."""
        budgets = sorted(budgets or Budget.candidates(scores))
        return max(
            budgets,
            key=lambda k: (
                *self.measure(Budget.top(scores, k), constants, SPLIT.VAL).order,
                -k,
            ),
        )

    def run(self, mask: Tensor, constants: Tensor) -> EditResult:
        """Validation and test metrics of a fixed mask."""
        logits = self.logits(mask, constants, SPLIT.TEST)
        return EditResult(
            budget=int(mask.sum()),
            validation=self.measure(mask, constants, SPLIT.VAL),
            test=GroupMetrics.compute(logits, self.splits[SPLIT.TEST].images),
            test_logits=logits,
        )

    def select_and_test(
        self, scores: Tensor, constants: Tensor, budgets: Sequence[int] = ()
    ) -> EditResult:
        """The paper's protocol: budget on validation, one test evaluation."""
        budget = self.select(scores, constants, budgets)
        result = self.run(Budget.top(scores, budget), constants)
        return replace(result, budget=budget)
