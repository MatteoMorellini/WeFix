# Copyright 2026 Francesco Gentile (SITH); modified for WeFix.
# SPDX-License-Identifier: MIT
"""timm ViT blocks and CLS-token CLIP towers behind the OpenCLIP interface."""

from collections import OrderedDict
from typing import cast

from open_clip.transformer import ResidualAttentionBlock, Transformer
from timm.layers.attention import Attention
from timm.layers.mlp import Mlp
from timm.models.vision_transformer import Block, VisionTransformer
from torch import nn

from ._encoders import ImageEncoder


class TimmResidualAttentionBlock(ResidualAttentionBlock):
    """Expose a pre-LN timm ViT block through OpenCLIP's residual block.

    The pretrained modules are reused and the fused QKV is packed into torch
    multi-head attention, so the weight editor and LoRA apply unchanged.
    Stochastic depth is not carried over: the block reproduces timm's
    evaluation-mode forward.
    """

    def __init__(self, source: Block) -> None:
        """Reuse pretrained modules and pack the original QKV into torch MHA."""
        attention = self.validate_attention(source.attn)
        if not isinstance(source.mlp, Mlp):
            message = "Expected the standard timm ViT MLP"
            raise TypeError(message)
        width = attention.qkv.in_features
        super().__init__(width, attention.num_heads)
        self.ln_1, self.ln_2 = source.norm1, source.norm2
        self.ls_1, self.ls_2 = source.ls1, source.ls2
        self.attn = self.pack_attention(attention)
        self.mlp = nn.Sequential(
            OrderedDict(
                [
                    ("c_fc", source.mlp.fc1),
                    ("gelu", source.mlp.act),
                    ("drop1", source.mlp.drop1),
                    ("norm", source.mlp.norm),
                    ("c_proj", source.mlp.fc2),
                    ("drop2", source.mlp.drop2),
                ]
            )
        )

    @staticmethod
    def validate_attention(attention: nn.Module) -> Attention:
        """Accept only timm attention that torch MHA reproduces exactly."""
        if not isinstance(attention, Attention):
            message = "Expected standard timm ViT self-attention"
            raise TypeError(message)
        if (
            any(
                not isinstance(module, nn.Identity)
                for module in (attention.q_norm, attention.k_norm, attention.norm)
            )
            or attention.proj_drop.p
        ):
            message = "timm adapters require unnormalized Q/K and no attention output dropout"
            raise ValueError(message)
        # torch types omit optional Linear biases, hence the pyright directive.
        biases = (attention.qkv.bias, attention.proj.bias)
        if any(bias is None for bias in biases):  # pyright: ignore[reportUnnecessaryComparison]
            message = "Expected biased timm QKV and output projections"
            raise ValueError(message)
        return attention

    @staticmethod
    def pack_attention(attention: Attention) -> nn.MultiheadAttention:
        """Torch MHA sharing the timm QKV and output parameters (no copies)."""
        width = attention.qkv.in_features
        packed = nn.MultiheadAttention(
            width,
            attention.num_heads,
            dropout=attention.attn_drop.p,
            batch_first=True,
            device=attention.qkv.weight.device,
            dtype=attention.qkv.weight.dtype,
        )
        packed.in_proj_weight = cast("nn.Parameter", attention.qkv.weight)
        packed.in_proj_bias = attention.qkv.bias
        packed.out_proj.weight = attention.proj.weight
        packed.out_proj.bias = attention.proj.bias
        return packed

    @staticmethod
    def transformer(blocks: nn.Module, width: int) -> Transformer:
        """An OpenCLIP transformer whose residual blocks are the adapted timm ones."""
        sequence = cast("nn.Sequential", blocks)
        transformer = Transformer(width, 0, 1)
        transformer.resblocks = nn.ModuleList(
            [TimmResidualAttentionBlock(cast("Block", block)) for block in sequence]
        )
        transformer.layers = len(sequence)
        return transformer


class TimmClipImageEncoder(ImageEncoder):
    """A timm CLS-token ViT with a CLIP head: final LN on CLS, then a linear map.

    This is the layout of MobileCLIP2-L-14 (``vit_large_patch14_clip_224``):
    CLS token, pre-transformer LN, final LN, token pooling and the trunk's
    biased linear classifier used as the embedding projection. The component
    map is the ordinary CLIP one (final LN gains and projection weight); the
    projection bias is a constant offset and does not enter it.
    """

    def __init__(self, source: VisionTransformer) -> None:
        """Adapt the trunk without changing any pretrained module."""
        super().__init__()
        if (
            source.cls_token is None
            or source.num_prefix_tokens != 1
            or source.global_pool != "token"
            or source.pos_embed is None
            or not isinstance(source.norm_pre, nn.LayerNorm)
            or not isinstance(source.norm, nn.LayerNorm)
            or not isinstance(source.fc_norm, nn.Identity)
            or not isinstance(source.head, nn.Linear)
            or not isinstance(source.patch_embed.norm, nn.Identity)
            or source.pos_drop.p
            or source.head_drop.p
            or source.no_embed_class
        ):
            message = (
                "Expected a CLS-token timm ViT with pre/final LayerNorm "
                "and a linear projection head"
            )
            raise ValueError(message)
        self.grid_size = cast("tuple[int, int]", source.patch_embed.grid_size)
        self.final_ln_after_pool = False
        self.output_dim = source.head.out_features
        self.conv1 = cast("nn.Conv2d", source.patch_embed.proj)
        # OpenCLIP shapes, (width,) and (tokens, width), as views of timm's
        # parameters: CLIP code paths index them exactly as for native ViTs.
        self.class_embedding = nn.Parameter(source.cls_token[0, 0])
        self.positional_embedding = nn.Parameter(source.pos_embed[0])
        self.patch_dropout = source.patch_drop
        self.ln_pre = source.norm_pre
        self.transformer = TimmResidualAttentionBlock.transformer(
            source.blocks, source.num_features
        )
        self.attn_pool_type = None
        self.pool_type = "tok"
        self.attn_pool = None
        self.attn_pool_contrastive = None
        self.ln_post = source.norm
        self.proj = source.head
