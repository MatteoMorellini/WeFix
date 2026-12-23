"""Collect saved results into the paper's tables and compare with the paper."""

from __future__ import annotations

import csv
import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

from ._settings import BENCHMARK, Backbone, Setting

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

log = logging.getLogger(__name__)

_FIELDS = ("table", "method", "benchmark", "backbone", "worst_group", "accuracy")


@dataclass(frozen=True)
class ResultRow:
    """Test metrics of one method on one setting, in percent."""

    table: str
    method: str
    setting: Setting
    worst_group: float
    accuracy: float

    @property
    def key(self) -> tuple[str, str, Setting]:
        """Identity of the row, without its values."""
        return self.table, self.method, self.setting


class ResultTable:
    """All rows found in a results folder or a CSV file."""

    def __init__(self, rows: Iterable[ResultRow]) -> None:
        """Keep the rows."""
        self.rows = tuple(rows)

    @classmethod
    def scan(cls, results: Path) -> Self:
        """Read every classification result below ``results``."""
        rows: list[ResultRow] = []
        for folder in sorted(path for path in results.glob("*") if path.is_dir()):
            benchmark, _, rest = folder.name.partition("_")
            architecture, _, pretraining = rest.partition("_")
            setting = Setting(BENCHMARK(benchmark), Backbone(architecture, pretraining))
            for path in sorted(folder.rglob("*.json")):
                parts = path.relative_to(folder).with_suffix("").parts
                if parts[0] in {"retrieval", "analysis"}:
                    continue
                test = json.loads(path.read_text(encoding="utf-8"))["test"]
                table = "main" if parts[0] == "baselines" or len(parts) == 1 else parts[0]
                method = "/".join(parts if table == "main" and len(parts) == 1 else parts[1:])
                rows.append(
                    ResultRow(table, method, setting, test["worst_group"], test["accuracy"])
                )
        return cls(rows)

    @classmethod
    def read(cls, path: Path) -> Self:
        """Read a file written by ``write``."""
        with path.open(newline="", encoding="utf-8") as handle:
            return cls(
                ResultRow(
                    row["table"],
                    row["method"],
                    Setting(BENCHMARK(row["benchmark"]), Backbone.parse(row["backbone"])),
                    float(row["worst_group"]),
                    float(row["accuracy"]),
                )
                for row in csv.DictReader(handle)
            )

    def write(self, path: Path) -> None:
        """Save as CSV."""
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(_FIELDS)
            for row in self.rows:
                s = row.setting
                values = (f"{row.worst_group:.4f}", f"{row.accuracy:.4f}")
                writer.writerow((row.table, row.method, s.benchmark, s.backbone, *values))

    def averages(self) -> list[str]:
        """Markdown tables: mean worst group (accuracy) per benchmark, and on average."""
        cells: dict[tuple[str, str], dict[BENCHMARK, list[ResultRow]]] = defaultdict(dict)
        for row in self.rows:
            cells[row.table, row.method].setdefault(row.setting.benchmark, []).append(row)
        lines: list[str] = []
        current = ""
        for (table, method), groups in cells.items():
            if table != current:
                current = table
                lines += ["", f"### {table}", ""]
                lines += ["| method | waterbirds | celeba | urbancars | average | settings |"]
                lines += ["|---|---|---|---|---|---|"]
            means = [self._mean(groups[b]) if b in groups else None for b in BENCHMARK]
            found = [mean for mean in means if mean is not None]
            average = tuple(sum(m[i] for m in found) / len(found) for i in (0, 1))
            shown = [f"{m[0]:.1f} ({m[1]:.1f})" if m else "-" for m in (*means, average)]
            count = sum(len(rows) for rows in groups.values())
            lines.append(f"| {method} | {' | '.join(shown)} | {count} |")
        return lines

    @staticmethod
    def _mean(rows: list[ResultRow]) -> tuple[float, float]:
        count = len(rows)
        return sum(r.worst_group for r in rows) / count, sum(r.accuracy for r in rows) / count

    def differences(self, reference: ResultTable, tolerance: float = 0.06) -> list[str]:
        """Rows whose worst group or accuracy differs from ``reference``."""
        expected = {row.key: row for row in reference.rows}
        shared = [row for row in self.rows if row.key in expected]
        lines = []
        for row in shared:
            other = expected[row.key]
            gaps = (row.worst_group - other.worst_group, row.accuracy - other.accuracy)
            if max(map(abs, gaps)) > tolerance:
                lines.append(
                    f"{row.table} {row.method}, {row.setting}: worst group "
                    f"{row.worst_group:.1f} (paper {other.worst_group:.1f}), accuracy "
                    f"{row.accuracy:.1f} (paper {other.accuracy:.1f})"
                )
        return [f"{len(shared)} rows compared, {len(lines)} differ", *lines]


class RetrievalTable:
    """Tab. 2 from saved retrieval results."""

    @staticmethod
    def lines(results: Path) -> list[str]:
        """Markdown rows: KL, MaxSkew and precision per pool and query set."""
        header = ["", "### retrieval", "", "| setting | pool | method | KL | MaxSkew | P@500 |"]
        header += ["|---|---|---|---|---|---|"]
        lines: list[str] = []
        for path in sorted(results.glob("*/retrieval/*/*.json")):
            values = json.loads(path.read_text(encoding="utf-8"))
            precision = "-" if values["precision"] is None else f"{values['precision']:.1f}"
            lines.append(
                f"| {path.parts[-4]} | {path.parts[-2]} | {path.stem} | {values['kl']:.3f} | "
                f"{values['max_skew']:.3f} | {precision} |"
            )
        return [*header, *lines] if lines else []
