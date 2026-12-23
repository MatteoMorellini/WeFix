"""TextSpan and SITH: ablate heads or singular vectors an LLM labels as spurious.

Both need an LLM to read a description of every head or singular vector. The bundle
holds the resulting decisions, so these runs only apply them.
"""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, cast, override

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from wefix._pipeline import SettingPipeline
from wefix.benchmarks import ImageLoader

from ._base import BaseBaseline

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from wefix.benchmarks import SPLIT, LabelledImages
    from wefix.clip import ImageEncoder

    from ._base import BaselineInputs

_LATE_LAYERS = 4


class ResidualDecomposer:
    """Writes the unit image embedding of a CLS-token ViT as a sum over its blocks."""

    def __init__(self, encoder: ImageEncoder, removed: Sequence[tuple[int, int]]) -> None:
        """Bind an unedited encoder and the ``(layer, head)`` pairs to ablate."""
        self.encoder = encoder
        layers, heads = len(encoder.layers), encoder.layers[0].attn.num_heads
        self.kept = torch.zeros(layers, heads, dtype=torch.bool)
        self.kept[layers - _LATE_LAYERS :] = True
        for layer, head in removed:
            self.kept[layer, head] = False

    @staticmethod
    def head_writes(attention: nn.MultiheadAttention, x: Tensor) -> Tensor:
        """What each head adds to the CLS token, bias shared equally."""
        batch, tokens, width = x.shape
        heads, dim = attention.num_heads, width // attention.num_heads
        weights = attention.in_proj_weight.chunk(3)
        biases = attention.in_proj_bias.chunk(3)
        query = F.linear(x[:, 0], weights[0], biases[0]).view(batch, heads, dim)
        key, value = (
            F.linear(x, w, b).view(batch, tokens, heads, dim)
            for w, b in zip(weights[1:], biases[1:], strict=True)
        )
        pattern = torch.einsum("bhd,bnhd->bhn", query, key).div(math.sqrt(dim)).softmax(-1)
        mixed = torch.einsum("bhn,bnhd->bhd", pattern, value)
        output = attention.out_proj.weight.view(width, heads, dim)
        return torch.einsum("bhd,whd->bhw", mixed, output) + attention.out_proj.bias / heads

    @torch.inference_mode()
    def split(self, pixels: Tensor) -> tuple[Tensor, Tensor]:
        """Kept and ablated parts of a batch's unit embeddings, in double precision.

        Kept: the heads of the last four layers that are not removed. Ablated: the input
        embedding, all MLPs, the earlier attention layers and the removed heads.
        """
        encoder = self.encoder
        x = encoder.embed(pixels)
        kept = torch.zeros_like(x[:, 0], dtype=torch.float64)
        for block, chosen in zip(encoder.layers, self.kept.to(x.device), strict=True):
            normed = block.ln_1(x)
            if chosen.any():
                kept += self.head_writes(block.attn, normed)[:, chosen].double().sum(1)
            x = x + block.attention(q_x=normed)
            x = x + block.mlp(block.ln_2(x))
        final, norm = x[:, 0], encoder.ln_post
        embedding = encoder.proj(norm(final)).double()
        # With its mean and deviation fixed, the final LayerNorm is affine; its constant
        # part is shared equally by all terms, as in the released code.
        weight = encoder.proj.weight.double()
        deviation = torch.sqrt(final.double().var(-1, unbiased=False) + norm.eps)[:, None]
        offset = weight @ norm.bias.double()
        bias = cast("Tensor | None", encoder.proj.bias)
        if bias is not None:
            offset = offset + bias.double()
        gain = norm.weight.double()
        constant = offset - final.double().mean(-1, keepdim=True) / deviation * (weight @ gain)
        layers, heads = self.kept.shape
        share = int(self.kept.sum()) / ((2 * layers + 1) * heads)
        length = embedding.norm(dim=-1, keepdim=True)
        part = (kept * gain / deviation @ weight.T + share * constant) / length
        return part.cpu(), (embedding / length - part).cpu()

    def measure(self, batches: Iterable[Tensor]) -> tuple[Tensor, Tensor]:
        """Kept part of every image and mean of the ablated part."""
        kept, ablated = zip(*(self.split(batch) for batch in batches), strict=True)
        return torch.cat(kept), torch.cat(ablated).mean(0)


class TextSpan(BaseBaseline):
    """TextSpan (Gandelsman et al., 2024): mean-ablate heads named after the attribute.

    As in the paper's Waterbirds experiment, everything except the heads of the last
    four layers is mean-ablated too. Means come from the training images.
    """

    name = "textspan"
    needs_attribute = True

    @classmethod
    def edited(cls, inputs: BaselineInputs, *pools: LabelledImages) -> list[Tensor]:
        """Edited embeddings of image lists, not normalised.

        Uses its own copy of the model: WeFix and SITH rewrite the attention layers of
        the shared one.
        """
        run = inputs.run
        model = SettingPipeline(run.setting, run.workspace, run.device, run.workers).model
        path = run.workspace.baseline(cls.name, f"{run.setting.slug}.json")
        removed: list[tuple[int, int]] = json.loads(path.read_text(encoding="utf-8"))["heads"]
        decomposer = ResidualDecomposer(model.image_encoder, removed)

        def parts(images: LabelledImages) -> tuple[Tensor, Tensor]:
            loader = ImageLoader.make(images.dataset(model.transform), workers=run.workers)
            return decomposer.measure(pixels.to(model.device) for pixels, _ in loader)

        _, constant = parts(inputs.benchmark.training())
        return [parts(pool)[0] + constant for pool in pools]

    @override
    def logits(self, inputs: BaselineInputs, split: SPLIT) -> dict[str, Tensor]:
        (edited,) = self.edited(inputs, inputs.images(split))
        return {self.name: (edited @ inputs.classifier.double().T).float()}


class SITH(BaseBaseline):
    """SITH (Gentile et al., 2026): zero the singular values of spurious vectors.

    A vector is removed when the LLM scores its concepts 3 or more out of 5.
    """

    name = "sith"
    needs_attribute = True

    @classmethod
    def mask(cls, inputs: BaselineInputs) -> tuple[Tensor, Tensor]:
        """Removed vectors and the constants that leave the output biases unchanged."""
        run = inputs.run
        path = run.workspace.baseline(cls.name, f"{run.setting.slug}.pt")
        removed = torch.load(path, weights_only=True)["removed"]
        write = run.editor.components.write
        return removed, torch.einsum("lhd,lhcd->lhc", run.editor.biases(), write)

    @override
    def logits(self, inputs: BaselineInputs, split: SPLIT) -> dict[str, Tensor]:
        return {self.name: inputs.run.evaluator.logits(*self.mask(inputs), split)}
