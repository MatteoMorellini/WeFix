"""Output of the naming stage: words, directions and the atoms of the gates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

import torch
from torch import Tensor

from wefix import templates
from wefix.exceptions import MissingArtifactError

from ._selection import GroundedDirections, WordSelection

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from wefix.benchmarks import BaseBenchmark

    from ._text_space import TextSpace


@dataclass(frozen=True)
class SemanticAtoms:
    """Unit text directions compared by the semantic gate (paper Eq. 13).

    ``attribute`` embeds the selected words, ``klass`` the class and subclass names.
    """

    attribute: Tensor
    klass: Tensor

    @classmethod
    def encode(
        cls,
        texts: TextSpace,
        benchmark: BaseBenchmark,
        words: WordSelection,
        subclasses: Sequence[str] | None = None,
    ) -> Self:
        """Embed the atoms with the prompts CLIP uses for each kind of name.

        ``subclasses`` replaces the benchmark's names; an empty list leaves only the
        two class names.
        """
        names = benchmark.subclasses() if subclasses is None else subclasses
        attribute = texts.ensemble((*words.positive, *words.negative), templates.SUN397)
        klass = [texts.ensemble(benchmark.class_names, templates.IMAGENET)]
        if names:
            klass.append(texts.ensemble(names, benchmark.subclass_templates))
        return cls(texts.center(attribute).cpu(), texts.center(torch.cat(klass)).cpu())


@dataclass(frozen=True)
class Directions:
    """Everything the locating stage needs from the naming stage.

    Attributes:
        words: Selected words and the word direction d_attr.
        spurious: Grounded attribute direction d_spur.
        klass: Class direction with the attribute held fixed; used by WeFix+ only.
        decision: Unnormalised class difference of the classifier (d_cls before unit).
        atoms: Text atoms of the semantic gate.
    """

    words: WordSelection
    spurious: Tensor
    klass: Tensor
    decision: Tensor
    atoms: SemanticAtoms

    @classmethod
    def build(
        cls,
        texts: TextSpace,
        benchmark: BaseBenchmark,
        words: WordSelection,
        grounded: GroundedDirections,
        subclasses: Sequence[str] | None = None,
    ) -> Self:
        """Assemble the directions of one variant."""
        classifier = texts.classifier(benchmark.class_names)
        return cls(
            words=words,
            spurious=grounded.spurious,
            klass=grounded.klass,
            decision=(classifier[1] - classifier[0]).cpu(),
            atoms=SemanticAtoms.encode(texts, benchmark, words, subclasses),
        )

    def save(self, path: Path) -> None:
        """Write the words and tensors to one file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "positive_words": list(self.words.positive),
                "negative_words": list(self.words.negative),
                "word_direction": self.words.direction,
                "spurious": self.spurious,
                "klass": self.klass,
                "decision": self.decision,
                "attribute_atoms": self.atoms.attribute,
                "class_atoms": self.atoms.klass,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> Self:
        """Read directions written by ``save``."""
        if not path.exists():
            message = f"{path} not found: download the bundle or run `wefix run`"
            raise MissingArtifactError(message)
        data = torch.load(path, map_location="cpu", weights_only=True)
        return cls(
            words=WordSelection(
                tuple(data["positive_words"]),
                tuple(data["negative_words"]),
                data["word_direction"],
            ),
            spurious=data["spurious"],
            klass=data["klass"],
            decision=data["decision"],
            atoms=SemanticAtoms(data["attribute_atoms"], data["class_atoms"]),
        )
