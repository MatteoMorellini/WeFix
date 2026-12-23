# Copyright 2026 Francesco Gentile (SITH).
# SPDX-License-Identifier: MIT
"""Batched SVD with deterministic signs (from SITH)."""

import torch
from jaxtyping import Float
from torch import Tensor


def svd(
    x: Float[Tensor, "*batch M N"], *, topk: int
) -> tuple[Float[Tensor, "*batch M K"], Float[Tensor, "*batch K"], Float[Tensor, "*batch K N"]]:
    """Top-``topk`` SVD whose largest entry of every left vector is positive."""
    u, s, vh = torch.linalg.svd(x, full_matrices=False)
    u, s, vh = u[..., :topk], s[..., :topk], vh[..., :topk, :]
    peaks = u.abs().argmax(dim=-2, keepdim=True)
    signs = torch.sign(torch.gather(u, -2, peaks))
    return u * signs, s, vh * signs.transpose(-2, -1)
