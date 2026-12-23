"""Group metrics and paired bootstrap."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

import torch
from torch import Tensor

if TYPE_CHECKING:
    from wefix.benchmarks import LabelledImages


@dataclass(frozen=True)
class GroupMetrics:
    """Accuracies in percent.

    Attributes:
        worst_group: Lowest accuracy over the class x attribute groups.
        accuracy: Fraction of correct images.
        groups: Accuracy of every group; keys are ``(label, *attributes)``.
    """

    worst_group: float
    accuracy: float
    groups: dict[tuple[int, ...], float]

    @staticmethod
    def group_ids(images: LabelledImages) -> tuple[Tensor, list[tuple[int, ...]]]:
        """Group index of every image, and the groups' keys."""
        table = torch.cat([images.labels[:, None], images.attributes], dim=1)
        keys, index = table.unique(dim=0, return_inverse=True)
        return index, [tuple(row) for row in keys.tolist()]

    @classmethod
    def compute(cls, logits: Tensor, images: LabelledImages) -> Self:
        """Metrics of ``logits`` (images x 2)."""
        correct = (logits.cpu().argmax(-1) == images.labels).double()
        index, keys = cls.group_ids(images)
        groups = {key: 100 * correct[index == i].mean().item() for i, key in enumerate(keys)}
        return cls(min(groups.values()), 100 * correct.mean().item(), groups)

    @property
    def order(self) -> tuple[float, float]:
        """Selection key: worst group first, then accuracy."""
        return self.worst_group, self.accuracy


class PairedBootstrap:
    """Interval of a worst-group difference averaged over settings (Supp. A.4, B)."""

    def __init__(self, resamples: int = 2000, seed: int = 0) -> None:
        """Fix the number of resamples and the seed."""
        self.resamples, self.seed = resamples, seed

    def _worst_group(self, correct: Tensor, index: Tensor, seed: int) -> Tensor:
        """Worst-group accuracy per resample; images are drawn within groups.

        ``correct`` has one row per method; rows share the resampled images.
        """
        generator = torch.Generator().manual_seed(seed)
        rows = []
        for group in index.unique():
            members = correct[:, index == group].double()
            size = members.shape[1]
            draws = torch.randint(size, (self.resamples, size), generator=generator)
            rows.append(torch.stack([row[draws].mean(1) for row in members]))
        return torch.stack(rows).amin(0)

    def interval(
        self, pairs: list[tuple[Tensor, Tensor, LabelledImages]]
    ) -> tuple[float, float, float]:
        """Mean difference (first minus second) and its 95% interval, in points.

        Each pair holds the logits of two methods on the same test images.
        """
        observed, resampled = [], []
        for number, (first, second, images) in enumerate(pairs):
            index, _ = GroupMetrics.group_ids(images)
            correct = torch.stack([x.cpu().argmax(-1) == images.labels for x in (first, second)])
            draws = self._worst_group(correct, index, self.seed + number)
            resampled.append(100 * (draws[0] - draws[1]))
            observed.append(
                GroupMetrics.compute(first, images).worst_group
                - GroupMetrics.compute(second, images).worst_group
            )
        means = torch.stack(resampled).mean(0)
        low, high = torch.quantile(means, torch.tensor([0.025, 0.975], dtype=means.dtype)).tolist()
        return sum(observed) / len(observed), low, high
