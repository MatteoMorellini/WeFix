"""Evaluate a baseline on one backbone, choosing its setting on validation."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from wefix._pipeline import SettingPipeline
from wefix._settings import BENCHMARK, Backbone, Setting
from wefix.benchmarks import SPLIT
from wefix.evaluation import EditResult, GroupMetrics

from ._base import BaseBaseline, BaselineInputs

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

    from wefix._paths import Workspace

log = logging.getLogger(__name__)


class BaselineRunner:
    """Runs baselines on several benchmarks of one backbone.

    A tuned baseline uses one setting per backbone: the best mean validation worst group
    over the three benchmarks, then mean accuracy, then the first in its list.
    """

    def __init__(
        self, backbone: Backbone, workspace: Workspace, device: str = "cuda", workers: int = 8
    ) -> None:
        """Prepare the three settings of ``backbone``; models load on first use."""
        self.backbone = backbone
        self.inputs = {
            benchmark: BaselineInputs(
                SettingPipeline(Setting(benchmark, backbone), workspace, device, workers)
            )
            for benchmark in BENCHMARK
        }

    def run(self, method: BaseBaseline, benchmarks: Sequence[BENCHMARK] = ()) -> None:
        """Evaluate and save ``method``; tuned methods always need every benchmark."""
        chosen = tuple(BENCHMARK) if method.tuned else tuple(benchmarks or BENCHMARK)
        validation: dict[BENCHMARK, dict[str, Tensor]] = {}
        for benchmark in chosen:
            validation[benchmark] = method.logits(self.inputs[benchmark], SPLIT.VAL)
        setting = self.select(validation)
        if method.tuned:
            log.info("%s %s: selected %s", self.backbone, method.name, setting)
        for benchmark in chosen:
            inputs = self.inputs[benchmark]
            test = method.logits(inputs, SPLIT.TEST)[setting]
            inputs.run.write(
                f"baselines/{method.name}",
                EditResult(
                    budget=0,
                    validation=GroupMetrics.compute(
                        validation[benchmark][setting], inputs.images(SPLIT.VAL)
                    ),
                    test=GroupMetrics.compute(test, inputs.images(SPLIT.TEST)),
                    test_logits=test,
                ),
            )

    def select(self, validation: dict[BENCHMARK, dict[str, Tensor]]) -> str:
        """Best setting on average over the benchmarks."""
        settings = list(next(iter(validation.values())))
        if len(settings) == 1:
            return settings[0]

        def key(setting: str) -> tuple[float, float]:
            orders = [
                GroupMetrics.compute(logits[setting], self.inputs[b].images(SPLIT.VAL)).order
                for b, logits in validation.items()
            ]
            return sum(o[0] for o in orders) / len(orders), sum(o[1] for o in orders) / len(orders)

        return max(settings, key=key)
