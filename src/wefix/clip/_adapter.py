"""LoRA on the queries and values of both CLIP encoders, and its exact merge."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, cast, override

import torch
from open_clip import CLIP, CustomTextCLIP
from open_clip.timm_model import TimmModel
from open_clip.transformer import ResidualAttentionBlock, VisionTransformer
from timm.models.vision_transformer import Block
from timm.models.vision_transformer import VisionTransformer as TimmVisionTransformer
from torch import Tensor, nn

from wefix.exceptions import ArtifactMismatchError, UnsupportedModelError

from ._attention import SplitAttention
from ._lora import LoRALinear
from ._timm import TimmResidualAttentionBlock

if TYPE_CHECKING:
    from collections.abc import Mapping

    from timm.layers.attention import Attention

type NativeCLIP = CLIP | CustomTextCLIP
RANK, ALPHA = 8, 8.0
_FACTORS = (".lora_a", ".lora_b")


class TimmAttentionBridge(nn.Module):
    """timm's attention signature over a torch layer that shares its parameters."""

    attn: nn.Module

    def __init__(self, attention: nn.Module) -> None:
        """Wrap one timm attention module."""
        super().__init__()
        self.native: Attention = TimmResidualAttentionBlock.validate_attention(attention)
        self.attn = TimmResidualAttentionBlock.pack_attention(self.native)

    @override
    def forward(self, x: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        """Self-attention as in ``timm.layers.Attention``."""
        return self.attn(x, x, x, need_weights=False, attn_mask=attn_mask)[0]

    @torch.no_grad()
    def export(self) -> Attention:
        """Write the merged weights back into the timm module and return it."""
        merged = cast("nn.MultiheadAttention", self.attn)
        self.native.qkv.weight.copy_(merged.in_proj_weight)
        self.native.qkv.bias.copy_(merged.in_proj_bias)
        self.native.proj.weight.copy_(merged.out_proj.weight)
        self.native.proj.bias.copy_(merged.out_proj.bias)
        return self.native


class BaseLoRAAdapter(ABC):
    """Install, load and merge q/v LoRA updates of one kind of dual encoder."""

    def __init__(self, model: NativeCLIP) -> None:
        """Bind the model that is adapted in place."""
        self.model = model

    @abstractmethod
    def blocks(self) -> list[nn.Module]:
        """Modules whose ``attn`` child is adapted, image encoder first."""

    def prepare(self) -> None:
        """Change the model before installation, if its layout requires it."""

    def restore(self) -> None:
        """Undo ``prepare`` after merging."""

    def install(self, rank: int = RANK, alpha: float = ALPHA) -> list[nn.Parameter]:
        """Freeze the model, add zero updates and return the trainable factors."""
        self.model.requires_grad_(requires_grad=False)
        self.prepare()
        factors: list[nn.Parameter] = []
        for block in self.blocks():
            source = block.attn
            if not isinstance(source, nn.MultiheadAttention):
                message = f"Cannot adapt {type(source).__name__}"
                raise UnsupportedModelError(message)
            attention = SplitAttention.from_torch(source).requires_grad_(requires_grad=False)
            for name in ("q_lin", "v_lin"):
                update = LoRALinear.wrap(getattr(attention, name), rank, alpha)
                setattr(attention, name, update)
                factors += [update.lora_a, update.lora_b]
            block.attn = attention
        return factors

    def state_dict(self) -> dict[str, Tensor]:
        """CPU copy of the low-rank factors."""
        return {
            name: value.detach().cpu().clone()
            for name, value in self.model.named_parameters()
            if name.endswith(_FACTORS)
        }

    @torch.no_grad()
    def load(self, state: Mapping[str, Tensor]) -> None:
        """Copy saved factors into an installed adapter."""
        own = {n: p for n, p in self.model.named_parameters() if n.endswith(_FACTORS)}
        if own.keys() != state.keys():
            message = "The adapter was trained on another architecture"
            raise ArtifactMismatchError(message)
        for name, parameter in own.items():
            parameter.copy_(state[name])

    def merge(self) -> None:
        """Replace every adapted layer by an ordinary one with the merged weights."""
        for block in self.blocks():
            block.attn = cast("SplitAttention", block.attn).to_torch()
        self.restore()

    @staticmethod
    def make(model: nn.Module) -> BaseLoRAAdapter:
        """Adapter matching the model's image encoder."""
        if isinstance(model, CLIP) and isinstance(model.visual, VisionTransformer):
            return OpenCLIPAdapter(model)
        if isinstance(model, CustomTextCLIP) and isinstance(model.visual, TimmModel):
            return TimmAdapter(model)
        message = f"No LoRA adapter for {type(model).__name__}"
        raise UnsupportedModelError(message)


class OpenCLIPAdapter(BaseLoRAAdapter):
    """Standard OpenCLIP vision and text transformers."""

    @override
    def blocks(self) -> list[nn.Module]:
        model = cast("CLIP", self.model)
        visual = cast("VisionTransformer", model.visual)
        blocks = [*visual.transformer.resblocks, *model.transformer.resblocks]
        if not all(isinstance(block, ResidualAttentionBlock) for block in blocks):
            message = "Expected standard residual attention blocks"
            raise UnsupportedModelError(message)
        return blocks


class TimmAdapter(BaseLoRAAdapter):
    """CLIP with a timm image trunk (MobileCLIP2-L-14); drops stochastic depth."""

    def _trunk_blocks(self) -> list[Block]:
        trunk = cast("TimmModel", self.model.visual).trunk
        if not isinstance(trunk, TimmVisionTransformer):
            message = "Expected a timm vision transformer trunk"
            raise UnsupportedModelError(message)
        return cast("list[Block]", list(cast("nn.Sequential", trunk.blocks)))

    @override
    def prepare(self) -> None:
        for block in self._trunk_blocks():
            block.drop_path1 = nn.Identity()
            block.drop_path2 = nn.Identity()
            block.attn = TimmAttentionBridge(block.attn)

    @override
    def restore(self) -> None:
        for block in self._trunk_blocks():
            block.attn = cast("TimmAttentionBridge", block.attn).export()

    @override
    def blocks(self) -> list[nn.Module]:
        text = cast("CustomTextCLIP", self.model).text
        bridges = [block.attn for block in self._trunk_blocks()]
        return [*bridges, *text.transformer.resblocks]
