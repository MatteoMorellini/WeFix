"""DIAL+ (Yalavarthi et al., 2026): project out sparse-autoencoder features."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Self, override

import torch
import torch.nn.functional as F
from torch import Tensor

from wefix._settings import BENCHMARK

from ._base import BaseBaseline

if TYPE_CHECKING:
    from pathlib import Path

    from wefix.benchmarks import SPLIT

    from ._base import BaselineInputs


@dataclass(frozen=True)
class SparseAutoencoder:
    """Matryoshka SAE of image embeddings, trained on 2.9M CC3M images."""

    encoder: Tensor
    decoder: Tensor
    pre_bias: Tensor
    latent_bias: Tensor
    mean: Tensor
    scale: float

    @classmethod
    def load(cls, path: Path, device: str) -> Self:
        """Read one backbone's SAE from the weights bundle."""
        data = torch.load(path, map_location=device, weights_only=True)
        scale = float(data.pop("scale"))
        return cls(**data, scale=scale)

    def encode(self, x: Tensor) -> Tensor:
        """Nonnegative activations of raw image embeddings."""
        centred = (x - self.mean) * self.scale - self.pre_bias
        return (centred @ self.encoder + self.latent_bias).relu()

    def decode(self, activations: Tensor) -> Tensor:
        """Reconstructed embeddings."""
        return (activations @ self.decoder + self.pre_bias) / self.scale + self.mean


class CandidateImages:
    """Images whose predicted class disagrees with their surroundings (Algorithm 1)."""

    @staticmethod
    def neighbours(embeddings: Tensor, count: int, chunk: int = 512) -> Tensor:
        """Nearest other images by cosine."""
        unit = F.normalize(embeddings, dim=-1)
        blocks = []
        for start in range(0, len(unit), chunk):
            similarity = unit[start : start + chunk] @ unit.T
            rows = torch.arange(len(similarity), device=unit.device)
            similarity[rows, rows + start] = -torch.inf
            blocks.append(similarity.topk(count, dim=1).indices)
        return torch.cat(blocks)

    @staticmethod
    def select(embeddings: Tensor, classes: Tensor, nearest: Tensor, text_weight: float) -> Tensor:
        """Mask of images that disagree with a class centroid or with their neighbours."""
        unit = F.normalize(embeddings, dim=-1)
        predicted = (unit @ classes.T).argmax(1)
        present = predicted.unique(sorted=True)
        centroids = torch.stack(
            [
                (1 - text_weight) * unit[predicted == c].mean(0) + text_weight * classes[c]
                for c in present
            ]
        )
        by_centroid = present[(unit @ F.normalize(centroids, dim=-1).T).argmax(1)]
        votes = F.one_hot(predicted[nearest], len(classes)).sum(1)
        return (by_centroid != predicted) | (votes.argmax(1) != predicted)


@dataclass(frozen=True)
class DialEdit:
    """A fitted DIAL+ edit, applicable to any images of the same backbone."""

    sae: SparseAutoencoder
    classes: Tensor
    basis: Tensor
    strength: float
    text_weight: float
    neighbours: int

    @staticmethod
    def project(reconstructed: Tensor, mask: Tensor, basis: Tensor, strength: float) -> Tensor:
        """Remove the subspace from the masked images; the others stay reconstructed."""
        edited, part = reconstructed.clone(), reconstructed[mask]
        edited[mask] = part - strength * ((part @ basis) @ basis.T)
        return edited

    @torch.no_grad()
    def apply(self, raw: Tensor) -> Tensor:
        """Detect the candidates among ``raw`` and edit them; unit embeddings, on the CPU."""
        raw = raw.to(self.basis.device)
        nearest = CandidateImages.neighbours(raw, self.neighbours)
        mask = CandidateImages.select(raw, self.classes, nearest, self.text_weight)
        reconstructed = self.sae.decode(self.sae.encode(raw))
        edited = self.project(reconstructed, mask, self.basis, self.strength)
        return F.normalize(edited, dim=-1).cpu()


class DialPlus(BaseBaseline):
    """Label-free and transductive: its settings minimise the share of candidate images."""

    name = "dial_plus"
    needs_attribute = False
    NEIGHBOURS: ClassVar[int] = 10
    COUNTS: ClassVar[tuple[int, ...]] = (1, 2, 4, 8, 16, 32, 64)
    STRENGTHS: ClassVar[tuple[float, ...]] = (0.0, 0.25, 0.5, 0.75, 1.0)
    TEXT_WEIGHTS: ClassVar[dict[BENCHMARK, tuple[float, ...]]] = {
        BENCHMARK.WATERBIRDS: (0.0,),
        BENCHMARK.CELEBA: (1.0,),
        BENCHMARK.URBANCARS: (0.0, 1.0),  # absent from the paper; both are searched
    }

    @staticmethod
    def ranking(
        reconstructed: Tensor, activations: Tensor, writes: Tensor, classes: Tensor, mask: Tensor
    ) -> Tensor:
        """Features whose removal flips a prediction, most frequent among candidates first."""
        effect = writes @ classes.T
        logits = reconstructed @ classes.T
        predicted = logits.argmax(1)
        flipped = torch.zeros(len(writes), dtype=torch.bool, device=writes.device)
        frequency = torch.zeros(len(writes), dtype=torch.long, device=writes.device)
        for start in range(0, len(logits), 256):
            rows = slice(start, start + 256)
            ablated = logits[rows, None] - activations[rows, :, None] * effect
            flips = (ablated.argmax(2) != predicted[rows, None]) & (activations[rows] != 0)
            flipped |= flips.any(0)
            frequency += (flips & mask[rows, None]).sum(0)
        found = flipped.nonzero().flatten()
        return found[frequency[found].argsort(descending=True, stable=True)]

    @staticmethod
    def subspace(writes: Tensor, selected: Tensor) -> Tensor:
        """Orthonormal basis of the half of the features closest to their mean."""
        if not len(selected):
            return writes.new_empty((writes.shape[1], 0))
        vectors = writes[selected].double()
        scores = F.normalize(vectors, dim=-1) @ F.normalize(vectors.mean(0), dim=0)
        weights = scores.softmax(0)
        keep = weights >= weights.quantile(0.5)
        matrix = (vectors[keep] * weights[keep, None]).T
        left, singular, _ = torch.linalg.svd(matrix, full_matrices=False)
        tolerance = max(matrix.shape) * torch.finfo(matrix.dtype).eps * singular[0]
        return torch.linalg.qr(left[:, : int((singular > tolerance).sum())])[0].to(writes)

    @classmethod
    @torch.no_grad()
    def fit(cls, inputs: BaselineInputs, split: SPLIT) -> DialEdit:
        """Choose the features and the strength on the images of ``split``."""
        run = inputs.run
        path = run.workspace.baseline(cls.name, f"{run.setting.backbone.slug}.pt")
        sae = SparseAutoencoder.load(path, run.device)
        original = inputs.raw(split).to(run.device)
        classes = inputs.classifier.to(run.device)
        activations = sae.encode(original)
        reconstructed = sae.decode(activations)
        writes = sae.decoder / sae.scale
        nearest = CandidateImages.neighbours(original, cls.NEIGHBOURS)
        options: list[tuple[tuple[float, float, int, float], Tensor]] = []
        for weight in cls.TEXT_WEIGHTS[inputs.benchmark.name]:
            mask = CandidateImages.select(original, classes, nearest, weight)
            ranked = cls.ranking(reconstructed, activations, writes, classes, mask)
            for size in sorted({min(count, len(ranked)) for count in cls.COUNTS}):
                basis = cls.subspace(writes, ranked[:size])
                for strength in cls.STRENGTHS:
                    edited = DialEdit.project(reconstructed, mask, basis, strength)
                    around = CandidateImages.neighbours(edited, cls.NEIGHBOURS)
                    left = CandidateImages.select(edited, classes, around, weight)
                    options.append(((left.float().mean().item(), strength, size, weight), basis))
        (_, strength, _, weight), basis = min(options, key=lambda option: option[0])
        return DialEdit(sae, classes, basis, strength, weight, cls.NEIGHBOURS)

    @override
    def logits(self, inputs: BaselineInputs, split: SPLIT) -> dict[str, Tensor]:
        edited = self.fit(inputs, split).apply(inputs.raw(split))
        return {self.name: edited @ inputs.classifier.T}
