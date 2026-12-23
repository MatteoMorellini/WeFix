"""A study evaluates variants of WeFix, one row per variant, on one setting."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from collections.abc import Iterator

    from wefix._pipeline import SettingPipeline
    from wefix.evaluation import EditResult

log = logging.getLogger(__name__)


class BaseStudy(ABC):
    """One table or figure of the paper.

    Class attributes:
        name: Command-line name and results folder.
        shows: Where the paper reports it.
    """

    name: ClassVar[str]
    shows: ClassVar[str]

    @abstractmethod
    def rows(self, run: SettingPipeline) -> Iterator[tuple[str, EditResult]]:
        """Name and result of every variant."""

    def execute(self, run: SettingPipeline) -> None:
        """Evaluate and save every row under ``results/<setting>/<study>/``."""
        for row, result in self.rows(run):
            run.write(f"{self.name}/{row}", result)
