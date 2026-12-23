"""Text directions of one model: prompt ensembles and centring."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor

from wefix import templates

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from wefix.clip import CLIPModel

_BATCH = 2048


class TextSpace:
    """Text embeddings of a model, centred on its mean ConceptNet embedding.

    CLIP's text embeddings share a large common component; subtracting the mean over
    a broad word list leaves directions that differ by meaning.
    """

    def __init__(self, model: CLIPModel, mean: Tensor) -> None:
        """Bind the model and its text mean."""
        self.model = model
        self.mean = mean.float().to(model.device)

    @staticmethod
    @torch.inference_mode()
    def compute_mean(model: CLIPModel, lexicon: Path) -> Tensor:
        """Mean unit embedding of every ConceptNet entry (1.35M bare words)."""
        words = lexicon.read_text(encoding="utf-8").splitlines()
        blocks = (words[i : i + _BATCH] for i in range(0, len(words), _BATCH))
        total = sum(model.encode_texts(block).double().sum(0) for block in blocks)
        return (torch.as_tensor(total) / len(words)).float().cpu()

    def center(self, embeddings: Tensor) -> Tensor:
        """Unit direction from the text mean to each embedding."""
        return F.normalize(embeddings.float() - self.mean.to(embeddings.device), dim=-1)

    def ensemble(self, names: Sequence[str], prompts: Sequence[str]) -> Tensor:
        """One unit vector per name: the normalised mean over ``prompts``."""
        rows = [
            self.model.encode_texts([prompt.format(name) for prompt in prompts]).mean(0)
            for name in names
        ]
        return F.normalize(torch.stack(rows), dim=-1)

    def classifier(self, class_names: Sequence[str]) -> Tensor:
        """Zero-shot classifier weights: 80-prompt class embeddings, not centred."""
        return self.ensemble(class_names, templates.IMAGENET)

    @torch.inference_mode()
    def encode_centered(
        self, prompts: Sequence[str], precision: torch.dtype = torch.float16
    ) -> Tensor:
        """Centred embeddings of many prompts, encoded in ``precision``."""
        half = precision == torch.float16 and self.model.device.startswith("cuda")
        rows = []
        for start in range(0, len(prompts), _BATCH):
            with torch.autocast("cuda", dtype=torch.float16, enabled=half):
                rows.append(self.model.encode_texts(prompts[start : start + _BATCH]))
        return self.center(torch.cat(rows))
