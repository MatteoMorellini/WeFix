# Copyright 2026 Francesco Gentile (SITH); modified for WeFix.
# SPDX-License-Identifier: MIT
"""Attention layers with separate q/k/v/o maps, and with an explicit VO matrix."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Self, override

import torch
import torch.nn.functional as F
from torch import Tensor, nn

if TYPE_CHECKING:
    from jaxtyping import Float


class BaseAttention(nn.Module):
    """Multi-head attention called like ``torch.nn.MultiheadAttention``.

    Instances are built from a pretrained layer with ``from_torch``.
    """

    num_heads: int
    embed_dim: int
    head_dim: int
    dropout: float
    q_lin: nn.Linear
    k_lin: nn.Linear

    def _copy_shape(self, source: nn.MultiheadAttention) -> None:
        self.num_heads = source.num_heads
        self.embed_dim = source.embed_dim
        self.head_dim = source.head_dim
        self.dropout = source.dropout

    @staticmethod
    def _linear(weight: Tensor, bias: Tensor) -> nn.Linear:
        layer = nn.Linear(
            weight.shape[1], weight.shape[0], device=weight.device, dtype=weight.dtype
        )
        layer.weight.data.copy_(weight)
        layer.bias.data.copy_(bias)
        return layer

    def _split_heads(self, x: Tensor, width: int) -> Tensor:
        return x.view(*x.shape[:2], self.num_heads, width).transpose(1, 2)

    @abstractmethod
    def _attend(self, query: Tensor, key: Tensor, value: Tensor, mask: Tensor | None) -> Tensor:
        """Attention output for already projected queries and keys, raw values."""

    @override
    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        key_padding_mask: Tensor | None = None,
        need_weights: bool = False,
        attn_mask: Tensor | None = None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ) -> tuple[Tensor, None]:
        """Self-attention; attention weights are never returned."""
        del key_padding_mask, average_attn_weights, is_causal
        if need_weights:
            message = "need_weights=True is not supported"
            raise NotImplementedError(message)
        q = self._split_heads(self.q_lin(query), self.head_dim)
        k = self._split_heads(self.k_lin(key), self.head_dim)
        return self._attend(q, k, value, attn_mask), None


class SplitAttention(BaseAttention):
    """Separate query, key, value and output layers; used to attach LoRA."""

    v_lin: nn.Linear
    o_lin: nn.Linear

    @classmethod
    @torch.no_grad()
    def from_torch(cls, source: nn.MultiheadAttention) -> Self:
        """Copy a fused torch attention layer into four linear layers."""
        layer = cls.__new__(cls)
        nn.Module.__init__(layer)
        layer._copy_shape(source)
        q, k, v = source.in_proj_weight.chunk(3)
        bias_q, bias_k, bias_v = source.in_proj_bias.chunk(3)
        layer.q_lin = cls._linear(q, bias_q)
        layer.k_lin = cls._linear(k, bias_k)
        layer.v_lin = cls._linear(v, bias_v)
        layer.o_lin = cls._linear(source.out_proj.weight, source.out_proj.bias)
        return layer

    @override
    def _attend(self, query: Tensor, key: Tensor, value: Tensor, mask: Tensor | None) -> Tensor:
        v = self._split_heads(self.v_lin(value), self.head_dim)
        out = F.scaled_dot_product_attention(query, key, v, attn_mask=mask, dropout_p=self.dropout)
        return self.o_lin(out.transpose(1, 2).flatten(2))

    @torch.no_grad()
    def to_torch(self) -> nn.MultiheadAttention:
        """Fuse the (possibly LoRA-updated) maps back into a torch layer."""
        weight = self.q_lin.weight
        fused = nn.MultiheadAttention(
            self.embed_dim,
            self.num_heads,
            dropout=self.dropout,
            batch_first=True,
            device=weight.device,
            dtype=weight.dtype,
        )
        inputs = (self.q_lin, self.k_lin, self.v_lin)
        fused.in_proj_weight.copy_(torch.cat([m.weight for m in inputs]))
        fused.in_proj_bias.copy_(torch.cat([m.bias for m in inputs]))
        fused.out_proj.weight.copy_(self.o_lin.weight)
        fused.out_proj.bias.copy_(self.o_lin.bias)
        return fused.requires_grad_(requires_grad=False)


class ValueOutputAttention(BaseAttention):
    """Attention whose heads apply one explicit value-output (VO) matrix each."""

    vo_lin: nn.Linear

    @classmethod
    @torch.no_grad()
    def from_torch(cls, source: nn.MultiheadAttention, norm: nn.LayerNorm) -> Self:
        """Fold the pre-attention LayerNorm in and centre reads and writes.

        LayerNorm removes the mean of its input and the final LayerNorm the mean of
        the residual stream, so components along the all-ones direction have no
        effect and are removed from the weights.
        """
        layer = cls.__new__(cls)
        nn.Module.__init__(layer)
        layer._copy_shape(source)
        bias = source.in_proj_bias + source.in_proj_weight @ norm.bias
        weight = source.in_proj_weight * norm.weight
        weight = weight - weight.mean(dim=1, keepdim=True)
        q, k, v = weight.chunk(3)
        bias_q, bias_k, bias_v = bias.chunk(3)
        layer.q_lin = cls._linear(q, bias_q)
        layer.k_lin = cls._linear(k, bias_k)
        output = source.out_proj.weight
        output = output - output.mean(dim=0, keepdim=True)
        heads, width, head_dim = layer.num_heads, layer.embed_dim, layer.head_dim
        per_head = torch.matmul(
            output.reshape(width, heads, head_dim).permute(1, 0, 2),
            v.reshape(heads, head_dim, width),
        )
        constant = (source.out_proj.bias + output @ bias_v) / heads
        layer.vo_lin = cls._linear(per_head.flatten(0, 1), constant.repeat(heads))
        return layer

    @override
    def _attend(self, query: Tensor, key: Tensor, value: Tensor, mask: Tensor | None) -> Tensor:
        v = self._split_heads(self.vo_lin(value), self.embed_dim)
        out = F.scaled_dot_product_attention(query, key, v, attn_mask=mask, dropout_p=self.dropout)
        return out.sum(dim=1)

    def get_vo(self) -> Float[Tensor, "heads width width"]:
        """VO matrices for row vectors: ``output = input @ VO``."""
        weight = self.vo_lin.weight.view(self.num_heads, self.embed_dim, self.embed_dim)
        return weight.transpose(1, 2)

    @torch.no_grad()
    def set_vo(self, matrices: Float[Tensor, "heads width width"]) -> None:
        """Replace the VO matrices."""
        self.vo_lin.weight.data.copy_(matrices.transpose(1, 2).flatten(0, 1))

    def cls_inputs(self, x: Tensor) -> Float[Tensor, "batch heads width"]:
        """Attention-weighted VO input of the CLS token, in single precision."""
        batch = x.shape[0]
        with torch.autocast(device_type=x.device.type, enabled=False):
            q = F.linear(x[:, :1].float(), self.q_lin.weight.float(), self.q_lin.bias.float())
            k = F.linear(x.float(), self.k_lin.weight.float(), self.k_lin.bias.float())
            q = q.view(batch, -1, self.num_heads, self.head_dim)
            k = k.view(batch, -1, self.num_heads, self.head_dim)
            weights = torch.einsum("bqhd,bkhd->bhk", q, k).mul(self.head_dim**-0.5)
            return torch.einsum("bhk,bke->bhe", weights.softmax(-1), x.float())

    @torch.no_grad()
    def to_torch(self) -> nn.MultiheadAttention:
        """Ordinary attention with the same output, given an unscaled LayerNorm input.

        Every VO matrix has rank at most ``head_dim``, so it factors into a value and
        an output projection without loss.
        """
        weight = self.vo_lin.weight
        layer = nn.MultiheadAttention(
            self.embed_dim, self.num_heads, batch_first=True, device=weight.device
        )
        u, s, vh = torch.linalg.svd(self.get_vo().double(), full_matrices=False)
        root = s[:, : self.head_dim].sqrt()
        value = (u[..., : self.head_dim] * root[:, None]).transpose(1, 2)
        output = (vh[:, : self.head_dim] * root[..., None]).transpose(1, 2)
        value = value.reshape(-1, self.embed_dim).to(weight)
        layer.in_proj_weight.copy_(torch.cat([self.q_lin.weight, self.k_lin.weight, value]))
        bias = torch.cat([self.q_lin.bias, self.k_lin.bias, torch.zeros_like(self.q_lin.bias)])
        layer.in_proj_bias.copy_(bias)
        layer.out_proj.weight.copy_(output.permute(1, 0, 2).reshape(self.embed_dim, -1))
        layer.out_proj.bias.copy_(self.vo_lin.bias.view(self.num_heads, -1).sum(0))
        return layer
