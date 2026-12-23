"""The words each variant selects (Supp. C.1)."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

from wefix._pipeline import VARIANT

from ._base import BaseAnalysis

if TYPE_CHECKING:
    from wefix._pipeline import SettingPipeline


class SelectedWords(BaseAnalysis):
    """All M words per class, in rank order."""

    name = "words"
    shows = "Supp. Tab. 14"

    @override
    def execute(self, run: SettingPipeline) -> None:
        low, high = run.benchmark.class_names
        selections = {variant.value: run.directions(variant).words for variant in VARIANT}
        self.write(
            run,
            {name: {high: w.positive, low: w.negative} for name, w in selections.items()},
        )
