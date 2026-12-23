"""Rank-one components of the last attention layers and their mean ablation."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from open_clip.transformer import VisionTransformer
from torch import Tensor, nn

from wefix.clip import ValueOutputAttention, svd
from wefix.exceptions import UnsupportedModelError, WeFixError

if TYPE_CHECKING:
    from wefix.clip import ImageEncoder, NativeCLIP

EDITED_LAYERS = 4


@dataclass(frozen=True)
class Components:
    """Singular components of the edited layers, stacked as (layer, head, component).

    ``read`` and ``write`` are unit row vectors of the residual stream, ``values`` the
    singular values (sigma).
    """

    read: Tensor
    values: Tensor
    write: Tensor

    @property
    def valid(self) -> Tensor:
        """Components with a numerically nonzero singular value."""
        floor = torch.finfo(self.values.dtype).eps
        return self.values > self.values[..., :1].clamp_min(floor) * 1e-6

    @property
    def count(self) -> int:
        """Number of analysed components (four times the encoder width)."""
        return self.values.numel()


class ComponentEditor:
    """Replaces components of an image encoder by constants, reversibly.

    Construction converts the last ``layers`` attention blocks to explicit VO matrices
    (folding the pre-attention LayerNorm in, which does not change the output) and
    decomposes them. ``apply`` always starts from the original weights.
    """

    def __init__(self, encoder: ImageEncoder, layers: int = EDITED_LAYERS) -> None:
        """Convert and decompose the last ``layers`` blocks of ``encoder``."""
        self.encoder = encoder
        blocks = encoder.layers
        self.first = len(blocks) - layers
        self.attentions = [self._convert(block) for block in blocks[self.first :]]
        self._weights = [a.vo_lin.weight.detach().clone() for a in self.attentions]
        self._biases = [a.vo_lin.bias.detach().clone() for a in self.attentions]
        parts = [svd(a.get_vo().float(), topk=a.head_dim) for a in self.attentions]
        self.components = Components(
            read=torch.stack([u.transpose(-2, -1) for u, _, _ in parts]),
            values=torch.stack([s for _, s, _ in parts]),
            write=torch.stack([vh for _, _, vh in parts]),
        )

    @staticmethod
    def _convert(block: nn.Module) -> ValueOutputAttention:
        norm, attention = block.ln_1, block.attn
        if not isinstance(attention, nn.MultiheadAttention) or not isinstance(norm, nn.LayerNorm):
            message = "The edit needs unmodified attention blocks with a LayerNorm"
            raise UnsupportedModelError(message)
        converted = ValueOutputAttention.from_torch(attention, norm)
        block.attn = converted.requires_grad_(requires_grad=False)
        # The affine part now lives in the attention weights. A copy keeps the original
        # LayerNorm intact for models that share it.
        plain = copy.deepcopy(norm)
        plain.elementwise_affine = False
        plain.register_parameter("weight", None)
        plain.register_parameter("bias", None)
        block.ln_1 = plain
        return converted

    def biases(self) -> Tensor:
        """Per-head output biases, shape (layer, head, width)."""
        heads = self.attentions[0].num_heads
        return torch.stack([bias.view(heads, -1) for bias in self._biases])

    @torch.no_grad()
    def apply(self, mask: Tensor, constants: Tensor) -> None:
        """Mean-ablate the masked components (paper Eqs. 15 and 16).

        Args:
            mask: Components to remove, shape (layer, head, component).
            constants: Coefficient each removed component keeps on every token, same
                shape: its reference mean, or zero for zero ablation.
        """
        parts = self.components
        if mask.shape != parts.values.shape:
            message = f"Mask {tuple(mask.shape)} does not match {tuple(parts.values.shape)}"
            raise WeFixError(message)
        selected = mask.to(parts.values)
        constants = constants.to(parts.values)
        biases = self.biases()
        for i, attention in enumerate(self.attentions):
            attention.vo_lin.weight.copy_(self._weights[i])
            removed = torch.einsum(
                "hci,hc,hcj->hij", parts.read[i], parts.values[i] * selected[i], parts.write[i]
            )
            attention.set_vo(attention.get_vo() - removed)
            current = torch.einsum("hd,hcd->hc", biases[i], parts.write[i])
            shift = torch.einsum(
                "hc,hcd->hd", (constants[i] - current) * selected[i], parts.write[i]
            )
            attention.vo_lin.bias.copy_((biases[i] + shift).flatten())

    @torch.no_grad()
    def apply_affine(self, mixing: Tensor, constants: Tensor) -> None:
        """Replace coefficients ``c`` by ``c - A (c - constants)``, head by head.

        ``mixing`` holds the matrices A, shape (layer, head, component, component). A
        diagonal 0/1 matrix is mean ablation; see ``ProtectedReset`` for the other use.
        """
        parts = self.components
        mixing, constants = mixing.to(parts.values), constants.to(parts.values)
        biases = self.biases()
        for i, attention in enumerate(self.attentions):
            attention.vo_lin.weight.copy_(self._weights[i])
            outputs = mixing[i].transpose(-2, -1) @ parts.write[i]  # (head, component, width)
            removed = torch.einsum("hci,hc,hcj->hij", parts.read[i], parts.values[i], outputs)
            attention.set_vo(attention.get_vo() - removed)
            current = torch.einsum("hd,hcd->hc", biases[i], parts.write[i])
            shift = torch.einsum("hc,hcd->hd", constants[i] - current, outputs)
            attention.vo_lin.bias.copy_((biases[i] + shift).flatten())

    def restore(self) -> None:
        """Return to the unedited weights."""
        for attention, weight, bias in zip(
            self.attentions, self._weights, self._biases, strict=True
        ):
            attention.vo_lin.weight.data.copy_(weight)
            attention.vo_lin.bias.data.copy_(bias)

    def open_clip_state(self, native: NativeCLIP) -> dict[str, Tensor]:
        """State dict of ``native`` with the current edit, loadable by OpenCLIP.

        Edited blocks get ordinary attention weights and an identity LayerNorm scale,
        because the original scale is already folded into the attention weights.
        """
        if not isinstance(native.visual, VisionTransformer):
            message = "Only OpenCLIP's own vision transformers can be exported"
            raise UnsupportedModelError(message)
        state = {k: v.detach().cpu().clone() for k, v in native.state_dict().items()}
        for offset, attention in enumerate(self.attentions):
            prefix = f"visual.transformer.resblocks.{self.first + offset}."
            for name in [key for key in state if key.startswith(prefix + "attn.")]:
                del state[name]
            for name, value in attention.to_torch().state_dict().items():
                state[f"{prefix}attn.{name}"] = value.cpu()
            state[prefix + "ln_1.weight"] = torch.ones(attention.embed_dim)
            state[prefix + "ln_1.bias"] = torch.zeros(attention.embed_dim)
        return state
