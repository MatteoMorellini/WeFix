"""Select the attribute words of each class and ground the attribute direction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor

from wefix.exceptions import WeFixError

from ._vocabulary import robust_z

if TYPE_CHECKING:
    from collections.abc import Sequence

WORDS_PER_SIDE = 30
FILTER_THRESHOLD = 5.0
_MAX_ITERATIONS = 100


@dataclass(frozen=True)
class Contexts:
    """Unit embeddings of descriptions or images with the class each one shows.

    ``classes`` is the class a description was generated for, or the class the
    unedited model predicts for an image; never a label.
    """

    embeddings: Tensor
    classes: Tensor

    def direction(self) -> Tensor:
        """Unit difference between the mean contexts of class 1 and class 0 (d_ctx)."""
        means = [self.embeddings[self.classes == label].mean(0) for label in (0, 1)]
        return F.normalize(means[1] - means[0], dim=0)

    def subset(self, count: int, seed: int) -> Contexts:
        """A seeded random subset with ``count`` contexts per class, order kept."""
        generator = torch.Generator().manual_seed(seed)
        kept: list[Tensor] = []
        for label in (0, 1):
            members = (self.classes == label).nonzero().flatten()
            order = torch.randperm(len(members), generator=generator)[:count]
            kept.append(members[order.sort().values])
        index = torch.cat(kept)
        return Contexts(self.embeddings[index], self.classes[index])


@dataclass(frozen=True)
class WordSelection:
    """Words that accompany class 1 (positive) and class 0 (negative).

    ``direction`` is the word-based attribute direction d_attr (class 1 minus class 0).
    """

    positive: tuple[str, ...]
    negative: tuple[str, ...]
    direction: Tensor


@dataclass(frozen=True)
class GroundedDirections:
    """Attribute direction d_spur and class direction d_cls measured on contexts."""

    spurious: Tensor
    klass: Tensor


@dataclass(frozen=True)
class WordList:
    """Words of one side with their directions, shape (frames, words, dimension)."""

    words: tuple[str, ...]
    shifts: Tensor


class WordSelector:
    """Rank words along a context direction; keep the best ones on each side."""

    @staticmethod
    def select(
        shifts: Tensor,
        words: Sequence[str],
        context: Tensor,
        allowed: Tensor,
        count: int = WORDS_PER_SIDE,
    ) -> WordSelection:
        """Top ``count`` allowed words per side, each in its best prompt frame."""
        shifts = shifts.float()
        scores = torch.stack([robust_z(row) for row in shifts @ context.cpu()])
        means: list[Tensor] = []
        chosen: list[tuple[str, ...]] = []
        for sign in (1, -1):
            best, frame = (sign * scores).max(0)
            index = best.masked_fill(~allowed, -torch.inf).topk(count).indices
            means.append(shifts[frame[index], index].mean(0))
            positions: list[int] = index.tolist()
            chosen.append(tuple(words[i] for i in positions))
        return WordSelection(chosen[0], chosen[1], F.normalize(means[0] - means[1], dim=0))

    @staticmethod
    def from_words(shifts: Tensor, positive: WordList, negative: WordList) -> WordSelection:
        """Selection for word lists given by another method (paper Tab. 11).

        ``shifts`` are the vocabulary's directions, which set the scale of each
        frame. Every word takes the frame that agrees most with the lists' contrast.
        """
        sides = [side.shifts.float() for side in (positive, negative)]
        axis = F.normalize(sides[0].mean((0, 1)) - sides[1].mean((0, 1)), dim=0)
        scores = shifts.float() @ axis
        median = scores.median(1, keepdim=True).values
        spread = 1.4826 * (scores - median).abs().median(1, keepdim=True).values
        means: list[Tensor] = []
        for sign, side in zip((1, -1), sides, strict=True):
            frame = (sign * (side @ axis - median) / spread).argmax(0)
            means.append(side[frame, torch.arange(side.shape[1])].mean(0))
        direction = F.normalize(means[0] - means[1], dim=0)
        return WordSelection(positive.words, negative.words, direction)


class ContextGrounding:
    """Split each class's contexts along d_attr and average the four resulting cells.

    Cells separate the attribute from the class: d_spur is the attribute difference
    summed over classes, d_cls the class difference summed over attribute sides.
    """

    @staticmethod
    def two_means(values: Tensor) -> Tensor:
        """Upper cluster of one-dimensional 2-means started from the quartiles."""
        values = values.double()
        centers = torch.quantile(values, torch.tensor([0.25, 0.75], dtype=torch.float64))
        for _ in range(_MAX_ITERATIONS):
            upper = (values - centers[0]).abs() > (values - centers[1]).abs()
            if not bool(upper.any()) or bool(upper.all()):
                break
            updated = torch.stack([values[~upper].mean(), values[upper].mean()])
            if torch.allclose(updated, centers):
                return upper
            centers = updated
        message = "The contexts of a class do not separate along the attribute direction"
        raise WeFixError(message)

    @staticmethod
    def ground(contexts: Contexts, attribute: Tensor) -> GroundedDirections:
        """Attribute and class directions of the four cells."""
        embeddings = F.normalize(contexts.embeddings.cpu().float(), dim=-1)
        attribute = F.normalize(attribute.cpu().float(), dim=0)
        cells: list[Tensor] = []
        for label in (0, 1):
            members = embeddings[contexts.classes == label]
            upper = ContextGrounding.two_means(members @ attribute)
            cells.append(torch.stack([members[~upper].mean(0), members[upper].mean(0)]))
        table = torch.stack(cells)  # (class, attribute side, dimension)
        return GroundedDirections(
            spurious=F.normalize((table[:, 1] - table[:, 0]).sum(0), dim=0),
            klass=F.normalize((table[1] - table[0]).sum(0), dim=0),
        )
