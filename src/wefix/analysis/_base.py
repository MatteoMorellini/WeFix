"""Contract of the interpretability analyses."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from pathlib import Path

    from wefix._pipeline import SettingPipeline

log = logging.getLogger(__name__)


class BaseAnalysis(ABC):
    """Explains one setting; writes below ``<results>/<setting>/analysis/``.

    Class attributes:
        name: Command-line name.
        shows: Figures and tables of the paper it reproduces.
    """

    name: ClassVar[str]
    shows: ClassVar[str]

    @abstractmethod
    def execute(self, run: SettingPipeline) -> None:
        """Analyse one setting."""

    def folder(self, run: SettingPipeline) -> Path:
        """Output folder, created on demand."""
        path = run.workspace.output(run.setting) / "analysis"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def write(self, run: SettingPipeline, record: object) -> None:
        """Save a JSON record."""
        path = self.folder(run) / f"{self.name}.json"
        path.write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
        log.info("%s: wrote %s", run.setting, path)
