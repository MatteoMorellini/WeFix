"""One edit rule per backbone, shared by the three benchmarks (Supp. B.6)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from wefix._pipeline import VARIANT, SettingPipeline
from wefix._settings import BENCHMARK, Setting
from wefix.benchmarks import SPLIT
from wefix.evaluation import EditResult, GroupMetrics
from wefix.locating import ComponentMap, WeFixScorer
from wefix.removing import Budget, ProtectedReset, ResetRule

if TYPE_CHECKING:
    from torch import Tensor

    from wefix._paths import Workspace
    from wefix._settings import Backbone

log = logging.getLogger(__name__)

_GATE_THRESHOLD = 0.7
_LARGEST_FRACTION = 0.8


@dataclass(frozen=True)
class BudgetRule:
    """How many components to remove.

    Either position ``slot`` of the paper's budget grid, or ``multiplier`` times the
    number of components whose two gates multiply to more than 0.7 (Eq. 17).
    """

    slot: int | None = None
    multiplier: float = 1.0

    @staticmethod
    def menu() -> tuple[BudgetRule, ...]:
        """The ten rules searched in the paper."""
        return (
            *(BudgetRule(slot=slot) for slot in range(7)),
            *(BudgetRule(multiplier=b) for b in (0.5, 1.0, 2.0)),
        )

    def resolve(self, scores: Tensor, gates: Tensor) -> int:
        """Number of components for one setting."""
        positive = int((scores > 0).sum())
        limit = round(_LARGEST_FRACTION * scores.numel())
        if self.slot is not None:
            return min(Budget.grid(scores.numel())[self.slot], limit, positive)
        selective = min(int(((gates > _GATE_THRESHOLD) & (scores > 0)).sum()), limit)
        return min(round(self.multiplier * selective), limit, positive)


@dataclass(frozen=True)
class EditRule:
    """Complete edit rule: budget and replacement."""

    budget: BudgetRule
    reset: ResetRule

    @staticmethod
    def menu() -> tuple[EditRule, ...]:
        """All 420 combinations."""
        return tuple(EditRule(b, r) for b in BudgetRule.menu() for r in ResetRule.menu())


class SharedRuleSetting:
    """Evaluates edit rules on one setting."""

    def __init__(self, run: SettingPipeline) -> None:
        """Compute what every rule needs once."""
        self.run = run
        directions, scorer = run.directions(VARIANT.WEFIX), WeFixScorer()
        mapping = ComponentMap(run.model.image_encoder, run.reference.image_mean)
        parts = run.editor.components
        self.scores = run.scores(directions, scorer)
        read, write = (F.normalize(mapping.project(x), dim=-1) for x in (parts.read, parts.write))
        self.gates = (
            scorer.read_gate(read, directions) * scorer.write_gate(write, directions)
        ).cpu()
        self.reset = ProtectedReset.build(parts, mapping, directions, run.reference.coefficients)

    def logits(self, rule: EditRule, split: SPLIT) -> tuple[int, Tensor]:
        """Number of removed components and the edited model's similarities."""
        budget = rule.budget.resolve(self.scores, self.gates)
        mixing, constants = self.reset.edit(Budget.top(self.scores, budget), rule.reset)
        apply = partial(self.run.editor.apply_affine, mixing, constants)
        return budget, self.run.evaluator.edited_logits(apply, split)

    def measure(self, rule: EditRule, split: SPLIT) -> GroupMetrics:
        """Metrics of one rule."""
        images = self.run.evaluator.splits[split].images
        return GroupMetrics.compute(self.logits(rule, split)[1], images)


class SharedBudgetStudy:
    """Choose one rule by mean validation worst group over the benchmarks, then test.

    ``fixed grid + mean ablation`` and the two one-sided families are selected the
    same way, to separate the effect of the budget from that of the replacement.
    """

    name = "shared_budget"
    shows = "Supp. B.6"

    @staticmethod
    def families() -> dict[str, list[EditRule]]:
        """Nested search spaces."""
        plain = ResetRule()
        rules = EditRule.menu()
        return {
            "grid_mean": [r for r in rules if r.budget.slot is not None and r.reset == plain],
            "any_mean": [r for r in rules if r.reset == plain],
            "grid_protected": [r for r in rules if r.budget.slot is not None],
            "shared_rule": list(rules),
        }

    def execute(self, backbone: Backbone, workspace: Workspace, device: str = "cuda") -> None:
        """Run the study for one backbone on all benchmarks."""
        settings = [
            SharedRuleSetting(SettingPipeline(Setting(b, backbone), workspace, device))
            for b in BENCHMARK
        ]
        table = {
            rule: torch.tensor(
                [setting.measure(rule, SPLIT.VAL).order for setting in settings]
            ).mean(0)
            for rule in EditRule.menu()
        }
        for family, rules in self.families().items():
            # max keeps the first rule of the menu among ties.
            chosen = max(rules, key=lambda rule: tuple(table[rule].tolist()))
            log.info("%s %s: %s", backbone, family, chosen)
            for setting in settings:
                budget, logits = setting.logits(chosen, SPLIT.TEST)
                images = setting.run.evaluator.splits[SPLIT.TEST].images
                result = EditResult(
                    budget=budget,
                    validation=setting.measure(chosen, SPLIT.VAL),
                    test=GroupMetrics.compute(logits, images),
                    test_logits=logits,
                )
                setting.run.write(f"{self.name}/{family}", result)
