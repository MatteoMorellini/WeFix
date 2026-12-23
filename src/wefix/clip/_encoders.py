# Copyright 2026 Francesco Gentile (SITH); modified for WeFix.
# SPDX-License-Identifier: MIT
"""One image-encoder interface for OpenCLIP and timm vision transformers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Self, cast, override

from open_clip.transformer import AttentionalPooler, Transformer, VisionTransformer
from torch import Tensor, nn

from wefix.exceptions import UnsupportedModelError

if TYPE_CHECKING:
    from open_clip.transformer import ResidualAttentionBlock


class ImageEncoder(nn.Module):
    """A CLIP vision transformer that shares its parameters with the source model.

    ``layers`` exposes the residual blocks; ``ln_post`` and ``proj`` are the final
    LayerNorm and the projection to the embedding space.
    """

    grid_size: tuple[int, int]
    final_ln_after_pool: bool
    output_dim: int
    conv1: nn.Conv2d
    class_embedding: nn.Parameter
    positional_embedding: nn.Parameter
    patch_dropout: nn.Module
    ln_pre: nn.Module
    transformer: Transformer
    attn_pool_type: str | None
    pool_type: str
    attn_pool: AttentionalPooler | None
    attn_pool_contrastive: AttentionalPooler | None
    ln_post: nn.LayerNorm
    proj: nn.Linear

    # OpenCLIP's own token embedding and pooling run on the attributes above.
    _embeds = VisionTransformer._embeds  # pyright: ignore[reportPrivateUsage]
    _pool = VisionTransformer._pool  # pyright: ignore[reportPrivateUsage]
    _global_pool = VisionTransformer._global_pool  # pyright: ignore[reportPrivateUsage]

    @classmethod
    def from_open_clip(cls, source: VisionTransformer) -> Self:
        """Adapt a standard OpenCLIP vision transformer."""
        if source.proj is None or source.attn_pool is not None:
            message = "Expected a CLS-pooled vision transformer with a projection"
            raise UnsupportedModelError(message)
        encoder = cls()
        encoder.grid_size = source.grid_size
        encoder.final_ln_after_pool = source.final_ln_after_pool
        encoder.output_dim = source.output_dim
        encoder.conv1 = source.conv1
        encoder.class_embedding = source.class_embedding
        encoder.positional_embedding = source.positional_embedding
        encoder.patch_dropout = source.patch_dropout
        encoder.ln_pre = source.ln_pre
        encoder.transformer = source.transformer
        encoder.attn_pool_type = None
        encoder.pool_type = source.pool_type
        encoder.attn_pool = None
        encoder.attn_pool_contrastive = None
        encoder.ln_post = cast("nn.LayerNorm", source.ln_post)
        width, dim = source.proj.shape
        encoder.proj = nn.Linear(width, dim, bias=False)
        encoder.proj.weight = nn.Parameter(source.proj.T)
        return encoder

    @property
    def layers(self) -> list[ResidualAttentionBlock]:
        """Residual attention blocks, first to last."""
        return cast("list[ResidualAttentionBlock]", list(self.transformer.resblocks))

    def embed(self, images: Tensor) -> Tensor:
        """Token sequence that enters the first block."""
        return self._embeds(images)

    def finish(self, x: Tensor) -> Tensor:
        """Pool, normalise and project the output of the last block."""
        pooled, _ = self._pool(x)
        return self.proj(pooled)

    @override
    def forward(self, images: Tensor) -> Tensor:
        """Unnormalised image embeddings."""
        return self.finish(self.transformer(self.embed(images)))
