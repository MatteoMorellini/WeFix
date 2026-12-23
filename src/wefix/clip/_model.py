"""Load a (fine-tuned) CLIP and expose the operations the method needs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import open_clip
import torch
import torch.nn.functional as F
from open_clip import CLIP, CustomTextCLIP
from open_clip.timm_model import TimmModel
from open_clip.transformer import VisionTransformer
from timm.models.vision_transformer import VisionTransformer as TimmVisionTransformer

from wefix.exceptions import UnsupportedModelError

from ._adapter import BaseLoRAAdapter
from ._encoders import ImageEncoder
from ._timm import TimmClipImageEncoder

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from torch import Tensor
    from torch.utils.data import DataLoader

    from wefix._settings import Backbone

    from ._adapter import NativeCLIP


@dataclass(frozen=True)
class CLIPModel:
    """A frozen CLIP: native model, editable image encoder, transform, tokenizer."""

    native: NativeCLIP
    image_encoder: ImageEncoder
    transform: Callable[[Any], Tensor]
    tokenizer: Callable[[list[str]], Tensor]
    device: str

    @staticmethod
    def native_model(
        backbone: Backbone, device: str
    ) -> tuple[NativeCLIP, Callable[[Any], Tensor], Callable[[list[str]], Tensor]]:
        """Pretrained OpenCLIP model in single precision, transform and tokenizer."""
        model, _, transform = open_clip.create_model_and_transforms(
            backbone.architecture,
            pretrained=backbone.pretraining,
            device=device,
            force_quick_gelu=backbone.quick_gelu,
        )
        if not isinstance(model, CLIP | CustomTextCLIP):
            message = f"{backbone} is not a CLIP dual encoder"
            raise UnsupportedModelError(message)
        tokenizer = open_clip.get_tokenizer(backbone.architecture)
        return (
            model.eval(),
            cast("Callable[[Any], Tensor]", transform),
            cast("Callable[[list[str]], Tensor]", tokenizer),
        )

    @classmethod
    def load(
        cls, backbone: Backbone, adapter: Path | None = None, device: str = "cuda"
    ) -> CLIPModel:
        """Load the pretrained model and merge a LoRA adapter if one is given."""
        native, transform, tokenizer = cls.native_model(backbone, device)
        if adapter is not None:
            state = torch.load(adapter, map_location="cpu", weights_only=True)
            lora = BaseLoRAAdapter.make(native)
            lora.install()
            lora.load(state["lora"])
            lora.merge()
        native.eval().requires_grad_(requires_grad=False)
        return cls(native, cls.adapt_image_encoder(native), transform, tokenizer, device)

    @staticmethod
    def adapt_image_encoder(native: NativeCLIP) -> ImageEncoder:
        """Editable view of the image encoder; parameters are shared until edited."""
        visual = native.visual
        if isinstance(visual, VisionTransformer):
            return ImageEncoder.from_open_clip(visual)
        if isinstance(visual, TimmModel) and isinstance(visual.trunk, TimmVisionTransformer):
            return TimmClipImageEncoder(visual.trunk)
        message = f"Unsupported image encoder: {type(visual).__name__}"
        raise UnsupportedModelError(message)

    # --- Encoding ---

    @torch.inference_mode()
    def encode_texts(self, prompts: Sequence[str], *, unit: bool = True) -> Tensor:
        """Text embeddings in single precision, of unit length by default."""
        tokens = self.tokenizer(list(prompts)).to(self.device)
        embeddings = self.native.encode_text(tokens).float()
        return F.normalize(embeddings, dim=-1) if unit else embeddings

    @torch.inference_mode()
    def encode_images(self, loader: DataLoader[tuple[Tensor, int]], *, unit: bool = True) -> Tensor:
        """Embeddings of a loader's images, on the CPU; of unit length by default."""
        rows = [self.image_encoder(images.to(self.device)).float().cpu() for images, _ in loader]
        embeddings = torch.cat(rows)
        return F.normalize(embeddings, dim=-1) if unit else embeddings
