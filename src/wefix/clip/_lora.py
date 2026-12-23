# Copyright 2026 Francesco Gentile (SITH); modified for WeFix.
# SPDX-License-Identifier: MIT
"""Low-rank updates of linear layers."""

from __future__ import annotations

import math
from typing import Self, override

import torch.nn.functional as F
from torch import Tensor, nn


class LoRALinear(nn.Module):
    """A frozen linear layer plus a trainable update ``alpha / rank * B A``."""

    def __init__(self, source: nn.Linear, rank: int, alpha: float) -> None:
        """Wrap ``source`` with a zero-initialised update."""
        super().__init__()
        self.scaling = alpha / rank
        self.linear = source
        self.lora_a = nn.Parameter(source.weight.new_zeros(rank, source.in_features))
        self.lora_b = nn.Parameter(source.weight.new_zeros(source.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    @property
    def weight(self) -> Tensor:
        """Effective weight."""
        return self.linear.weight + self.scaling * (self.lora_b @ self.lora_a)

    @property
    def bias(self) -> Tensor:
        """Unchanged bias."""
        return self.linear.bias

    @override
    def forward(self, x: Tensor) -> Tensor:
        """Apply the updated map."""
        return F.linear(x, self.weight, self.bias)

    @classmethod
    def wrap(cls, source: nn.Module, rank: int, alpha: float) -> Self:
        """Wrap a layer that is expected to be linear."""
        if not isinstance(source, nn.Linear):
            message = f"LoRA needs a linear layer, got {type(source).__name__}"
            raise TypeError(message)
        return cls(source, rank, alpha)
