"""Candidate attribute words and the filter that removes class synonyms."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor

from wefix._paths import PACKAGE_ASSETS

if TYPE_CHECKING:
    from collections.abc import Sequence

SENTENCE_MODEL = "sentence-transformers/all-mpnet-base-v2"


def robust_z(x: Tensor) -> Tensor:
    """Deviation from the median in units of the scaled median absolute deviation."""
    median = x.median()
    return (x - median) / (1.4826 * (x - median).abs().median())


class Vocabulary:
    """The 19,393 words in both ConceptNet and CLIP-Dissect's 20k common words."""

    def __init__(self, words: Sequence[str]) -> None:
        """Keep the words in file order."""
        self.words = tuple(words)

    @classmethod
    def load(cls) -> Vocabulary:
        """Word list shipped with the package."""
        path = PACKAGE_ASSETS / "vocabulary.txt"
        return cls(path.read_text(encoding="utf-8").splitlines())

    def __len__(self) -> int:
        """Number of words."""
        return len(self.words)

    def class_similarity(
        self, class_names: Sequence[str], mean: Tensor, device: str = "cuda"
    ) -> Tensor:
        """Largest centred Sentence-BERT cosine of every word with a class name."""
        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer(SENTENCE_MODEL, device=device)

        def encode(texts: Sequence[str]) -> Tensor:
            rows = encoder.encode(
                list(texts), batch_size=512, convert_to_tensor=True, show_progress_bar=False
            )
            return F.normalize(F.normalize(rows.float(), dim=-1) - mean.to(rows.device), dim=-1)

        return (encode(self.words) @ encode(class_names).T).max(1).values.cpu()

    @staticmethod
    def allowed(similarity: Tensor, threshold: float) -> Tensor:
        """Words that are not unusually similar to a class name (word filter)."""
        if threshold == float("inf"):
            return torch.ones_like(similarity, dtype=torch.bool)
        return robust_z(similarity) < threshold
