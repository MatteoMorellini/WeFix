"""Edit budgets: how many components to remove, and which."""

from __future__ import annotations

import torch
from torch import Tensor

# Budgets compared on validation, for an encoder of width 1024 (4,096 components).
_GRID = (0, 64, 205, 614, 1229, 2458, 3277)
_GRID_COMPONENTS = 4096


class Budget:
    """Candidate budgets and the masks of a score ranking."""

    @staticmethod
    def grid(components: int) -> tuple[int, ...]:
        """The seven budgets, scaled to the number of analysed components."""
        return tuple(round(k * components / _GRID_COMPONENTS) for k in _GRID)

    @staticmethod
    def candidates(scores: Tensor) -> tuple[int, ...]:
        """Budgets that do not exceed the number of positive scores."""
        positive = int((scores > 0).sum())
        return tuple(k for k in Budget.grid(scores.numel()) if k <= positive)

    @staticmethod
    def top(scores: Tensor, count: int) -> Tensor:
        """Mask of the ``count`` highest positive scores; ties keep component order."""
        flat = scores.flatten()
        order = flat.argsort(descending=True, stable=True)[:count]
        mask = torch.zeros_like(flat, dtype=torch.bool)
        mask[order] = True
        return (mask & (flat > 0)).view_as(scores)
