"""Alternative removals compared with the edit (paper Tab. 3, "Removing")."""

from __future__ import annotations

import math

import torch
from torch import Tensor


class RemovalControls:
    """Masks of the same size as the edit's, chosen at a coarser level or at random."""

    @staticmethod
    def whole_heads(scores: Tensor, valid: Tensor, budget: int) -> Tensor:
        """Every component of the heads with the highest summed score.

        As many heads as hold ``budget`` components: ``ceil(budget / head width)``.
        """
        layers, heads, width = scores.shape
        order = scores.sum(-1).flatten().argsort(descending=True, stable=True)
        chosen = torch.zeros(layers * heads, dtype=torch.bool)
        chosen[order[: math.ceil(budget / width)]] = True
        return chosen.view(layers, heads, 1) & valid.cpu()

    @staticmethod
    def random_components(selected: Tensor, valid: Tensor, seed: int) -> Tensor:
        """Other components of the same heads, as many per head as were selected.

        A head with too few unselected components contributes all of them.
        """
        generator = torch.Generator().manual_seed(seed)
        selected, valid = selected.cpu(), valid.cpu()
        mask = torch.zeros_like(selected)
        for layer in range(selected.shape[0]):
            for head in range(selected.shape[1]):
                need = int(selected[layer, head].sum())
                if need == 0:
                    continue
                pool = (valid[layer, head] & ~selected[layer, head]).nonzero().flatten()
                order = torch.randperm(len(pool), generator=generator)[:need]
                mask[layer, head, pool[order]] = True
        return mask
