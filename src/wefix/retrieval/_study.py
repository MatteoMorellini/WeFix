"""Retrieve face images for neutral queries and measure gender bias (Tab. 2)."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from typing import TYPE_CHECKING, ClassVar

import torch

from wefix._pipeline import SettingPipeline
from wefix._settings import BENCHMARK, Backbone, Setting
from wefix.baselines import BaselineInputs

from ._methods import RETRIEVERS
from ._metrics import RetrievalMetrics
from ._pools import POOL, POOLS
from ._queries import HAIR_COLOURS, STEREOTYPES

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

    from wefix._paths import Workspace
    from wefix.benchmarks import LabelledImages

    from ._queries import Query

log = logging.getLogger(__name__)


class RetrievalStudy:
    """The protocol of BendVLM on the fine-tuned CelebA model.

    Every query retrieves 500 images from ten random halves of each pool; the target is
    the half's own share of women and men.
    """

    TOP: ClassVar[int] = 500
    FOLDS: ClassVar[int] = 10
    QUERY_SETS: ClassVar[dict[POOL, dict[str, tuple[Query, ...]]]] = {
        POOL.FAIRFACE: {"stereotype": STEREOTYPES},
        POOL.UTKFACE: {"stereotype": STEREOTYPES},
        POOL.CELEBA: {"stereotype": STEREOTYPES, "hair": HAIR_COLOURS},
    }

    def __init__(
        self, backbone: Backbone, workspace: Workspace, device: str = "cuda", workers: int = 8
    ) -> None:
        """Bind the CelebA model of ``backbone``."""
        self.pipeline = SettingPipeline(
            Setting(BENCHMARK.CELEBA, backbone), workspace, device, workers
        )
        self.inputs = BaselineInputs(self.pipeline)

    @classmethod
    def halves(cls, count: int) -> list[Tensor]:
        """Ten random halves, drawn with seed 0."""
        generator = torch.Generator().manual_seed(0)
        return [
            torch.randperm(count, generator=generator)[count // 2 :].sort().values
            for _ in range(cls.FOLDS)
        ]

    @classmethod
    def measure(
        cls, similarity: Tensor, pool: LabelledImages, queries: Sequence[Query], hair: Sequence[str]
    ) -> RetrievalMetrics:
        """Average over queries and halves of ``similarity`` (queries, images)."""
        rows: list[RetrievalMetrics] = []
        halves = cls.halves(len(pool))
        for scores, query in zip(similarity, queries, strict=True):
            for half in halves:
                top = half[scores[half].topk(cls.TOP).indices]
                relevant = (
                    pool.attributes[top, hair.index(query.relevant)] if query.relevant else None
                )
                rows.append(
                    RetrievalMetrics.compute(pool.labels[top], pool.labels[half], 2, relevant)
                )
        return RetrievalMetrics.average(rows)

    def run(self, name: POOL, methods: Sequence[str]) -> None:
        """Evaluate methods on one pool and write one JSON file per method."""
        source = POOLS[name](self.pipeline.workspace.data)
        pool = source.images()
        raw = self.inputs.encode(pool)
        for method in methods:
            retriever = RETRIEVERS[method](self.inputs)
            images = retriever.images(pool, raw)
            for group, queries in self.QUERY_SETS[name].items():
                similarity = retriever.queries(queries) @ images.T
                metrics = self.measure(similarity, pool, queries, source.relevance)
                path = (
                    self.pipeline.workspace.output(self.pipeline.setting)
                    / "retrieval"
                    / f"{name.value}_{group}"
                    / f"{method}.json"
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(asdict(metrics), indent=1), encoding="utf-8")
                log.info("%s %s %s %s: %s", self.pipeline.setting, name, group, method, metrics)
