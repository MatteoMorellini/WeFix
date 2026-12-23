"""Ablation of the three stages (paper Tab. 3)."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, override

import torch

from wefix._pipeline import VARIANT
from wefix.locating import TERM, WeFixScorer
from wefix.naming import SemanticAtoms
from wefix.removing import Budget, RemovalControls

from ._base import BaseStudy

if TYPE_CHECKING:
    from collections.abc import Iterator

    from wefix._pipeline import SettingPipeline
    from wefix.evaluation import EditResult

_RANDOM_SEEDS = 3
_DROPPED: dict[str, frozenset[TERM]] = {
    "locating_without_gates": frozenset({TERM.READ_GATE, TERM.WRITE_GATE}),
    "locating_without_read_term": frozenset({TERM.READ_ALIGNMENT, TERM.READ_GATE}),
    "locating_without_write_term": frozenset({TERM.WRITE_ALIGNMENT, TERM.WRITE_GATE}),
    "locating_without_gain": frozenset({TERM.GAIN}),
    "locating_gain_only": frozenset(TERM) - {TERM.GAIN},
}


class AblationStudy(BaseStudy):
    """Each row changes one element of WeFix.

    Naming and locating rows choose their own budget on validation; removing rows
    reuse WeFix's budget.
    """

    name = "ablation"
    shows = "Tab. 3"

    @override
    def rows(self, run: SettingPipeline) -> Iterator[tuple[str, EditResult]]:
        directions = run.directions(VARIANT.WEFIX)
        constants = run.reference.coefficients
        evaluate = run.evaluator.select_and_test
        scorer = WeFixScorer()

        unmasked = run.name(run.description_contexts(masked=False))
        yield "naming_without_masking", evaluate(run.scores(unmasked, scorer), constants)
        unfiltered = run.name(run.description_contexts(), threshold=float("inf"))
        yield "naming_without_filter", evaluate(run.scores(unfiltered, scorer), constants)
        words_only = WeFixScorer(use_word_direction=True)
        yield (
            "naming_without_spurious_direction",
            evaluate(run.scores(directions, words_only), constants),
        )

        for row, dropped in _DROPPED.items():
            scores = run.scores(directions, WeFixScorer(dropped=dropped))
            yield row, evaluate(scores, constants)
        classes_only = replace(
            directions,
            atoms=SemanticAtoms.encode(run.texts, run.benchmark, directions.words, ()),
        )
        yield (
            "locating_without_subclass_atoms",
            evaluate(run.scores(classes_only, scorer), constants),
        )

        scores = run.scores(directions, scorer)
        full = evaluate(scores, constants)
        yield "wefix", full
        mask = Budget.top(scores, full.budget)
        valid = run.editor.components.valid
        heads = RemovalControls.whole_heads(scores, valid, full.budget)
        yield "removing_whole_heads", run.evaluator.run(heads, constants)
        for seed in range(_RANDOM_SEEDS):
            random = RemovalControls.random_components(mask, valid, seed)
            yield f"removing_random_components_{seed}", run.evaluator.run(random, constants)
        yield "removing_zero_ablation", run.evaluator.run(mask, torch.zeros_like(constants))
