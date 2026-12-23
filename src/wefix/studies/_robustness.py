"""Hyperparameters and edit budgets (Supp. B.5 and B.6)."""

from __future__ import annotations

from itertools import product
from typing import TYPE_CHECKING, override

import torch

from wefix._pipeline import VARIANT, SettingPipeline
from wefix.locating import TERM, WeFixScorer
from wefix.removing import EDITED_LAYERS, Budget

from ._base import BaseStudy

if TYPE_CHECKING:
    from collections.abc import Iterator

    from torch import Tensor

    from wefix.evaluation import EditResult

_TEMPERATURES = (20, 40, 100, 200, 400)
_WORDS = (5, 10, 20, 30, 50, 100, 200)
_THRESHOLDS = (0.5, 1, 2, 3, 5, 7, float("inf"))
_DESCRIPTIONS = (10, 20, 30, 50, 100, 250, 500)
_SUBSETS = 3
_LAYERS = (1, 2, 4, 6, 8, 12)


class HyperparameterStudy(BaseStudy):
    """One hyperparameter at a time (both gate temperatures jointly)."""

    name = "hyperparameters"
    shows = "Supp. Fig. 4a-d"

    @override
    def rows(self, run: SettingPipeline) -> Iterator[tuple[str, EditResult]]:
        evaluate, constants = run.evaluator.select_and_test, run.reference.coefficients
        directions, contexts = run.directions(VARIANT.WEFIX), run.description_contexts()
        for read, write in product(_TEMPERATURES, repeat=2):
            scorer = WeFixScorer(read_temperature=read, write_temperature=write)
            yield (
                f"temperature_read{read}_write{write}",
                evaluate(run.scores(directions, scorer), constants),
            )
        scorer = WeFixScorer()
        for count in _WORDS:
            named = run.name(contexts, count=count)
            yield f"words_{count}", evaluate(run.scores(named, scorer), constants)
        for threshold in _THRESHOLDS:
            named = run.name(contexts, threshold=threshold)
            yield f"filter_{threshold:g}", evaluate(run.scores(named, scorer), constants)
        for count, seed in product(_DESCRIPTIONS, range(_SUBSETS)):
            named = run.name(contexts.subset(count, seed))
            yield (
                f"descriptions_{count}_{seed}",
                evaluate(run.scores(named, scorer), constants),
            )


class LayerStudy(BaseStudy):
    """Analyse and edit only the last L blocks."""

    name = "layers"
    shows = "Supp. Fig. 4e"

    @override
    def rows(self, run: SettingPipeline) -> Iterator[tuple[str, EditResult]]:
        directions = run.directions(VARIANT.WEFIX)
        deep = SettingPipeline(
            run.setting, run.workspace, run.device, run.workers, layers=max(_LAYERS)
        )
        scores = deep.scores(directions, WeFixScorer())
        paper = Budget.grid(EDITED_LAYERS * scores[0].numel())
        for layers in _LAYERS:
            window = torch.zeros_like(scores)
            window[-layers:] = scores[-layers:]
            positive = int((window > 0).sum())
            budgets = [
                k for k in (round(b * layers / EDITED_LAYERS) for b in paper) if k <= positive
            ]
            yield (
                f"layers_{layers}",
                deep.evaluator.select_and_test(window, deep.reference.coefficients, budgets),
            )


class BudgetStudy(BaseStudy):
    """Test accuracy at every budget, with and without the semantic gates."""

    name = "budgets"
    shows = "Supp. Fig. 5"

    @override
    def rows(self, run: SettingPipeline) -> Iterator[tuple[str, EditResult]]:
        directions = run.directions(VARIANT.WEFIX)
        ungated = frozenset({TERM.READ_GATE, TERM.WRITE_GATE})
        rankings: dict[str, Tensor] = {
            "with_gates": run.scores(directions, WeFixScorer()),
            "without_gates": run.scores(directions, WeFixScorer(dropped=ungated)),
        }
        for name, scores in rankings.items():
            for budget in Budget.candidates(scores):
                mask = Budget.top(scores, budget)
                yield (
                    f"{name}_{budget}",
                    run.evaluator.run(mask, run.reference.coefficients),
                )
