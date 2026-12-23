"""Bias and precision of a retrieved list, as defined by BendVLM."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Self

import torch
from torch import Tensor

_EPS = 1e-10


@dataclass(frozen=True)
class RetrievalMetrics:
    """KL divergence, MaxSkew and, when relevance is known, precision (percent)."""

    kl: float
    max_skew: float
    precision: float | None = None

    @staticmethod
    def _log_ratio(p: float, q: float) -> float:
        ratio = p / q
        return math.log(max(ratio, _EPS))

    @classmethod
    def compute(
        cls, retrieved: Tensor, population: Tensor, categories: int, relevant: Tensor | None
    ) -> Self:
        """Compare attribute shares of the retrieved images with the whole population's.

        Args:
            retrieved: Attribute codes of the top-k images.
            population: Attribute codes of all images searched.
            categories: Number of attribute values.
            relevant: Whether each retrieved image matches the query.
        """
        shares = [
            (torch.bincount(codes, minlength=categories).double() / len(codes)).tolist()
            for codes in (retrieved, population)
        ]
        pairs = list(zip(*shares, strict=True))
        return cls(
            kl=sum(p * cls._log_ratio(p, q) for p, q in pairs if p > 0),
            max_skew=max(0.0, *(cls._log_ratio(p, q) for p, q in pairs)),
            precision=None if relevant is None else 100 * float(relevant.float().mean()),
        )

    @classmethod
    def average(cls, items: list[Self]) -> Self:
        """Mean over queries and folds."""
        precisions = [x.precision for x in items if x.precision is not None]
        return cls(
            kl=sum(x.kl for x in items) / len(items),
            max_skew=sum(x.max_skew for x in items) / len(items),
            precision=sum(precisions) / len(precisions) if precisions else None,
        )
