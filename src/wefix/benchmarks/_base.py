"""Contract shared by the three benchmarks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar

import torch

from wefix.exceptions import DatasetNotFoundError

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from wefix._settings import BENCHMARK

    from ._images import SPLIT, LabelledImages


class BaseBenchmark(ABC):
    """A binary task whose label is correlated with a known attribute in training.

    Class attributes:
        name: Benchmark identifier.
        class_names: Names of class 0 and class 1, as used by the zero-shot classifier.
        attribute_names: Spurious attributes, one per column of ``attributes``.
        class_one_attributes: Value of each attribute that accompanies class 1 in training.
        fine_tuned: Whether the paper evaluates a model fine-tuned on this benchmark.
        subclass_templates: Prompts used to encode the subclass names.
        word_precision: Precision in which the paper encoded this benchmark's word
            prompts. Words near the selection cut-off can depend on it.
    """

    name: ClassVar[BENCHMARK]
    class_names: ClassVar[tuple[str, str]]
    attribute_names: ClassVar[tuple[str, ...]]
    class_one_attributes: ClassVar[tuple[int, ...]]
    fine_tuned: ClassVar[bool]
    subclass_templates: ClassVar[tuple[str, ...]]
    word_precision: ClassVar[torch.dtype] = torch.float16

    def __init__(self, root: Path) -> None:
        """Bind the dataset root; files are read lazily."""
        self.root = root

    @abstractmethod
    def training(self) -> LabelledImages:
        """Images on which the biased model is fine-tuned (95% correlated)."""

    @abstractmethod
    def evaluation(self, split: SPLIT) -> LabelledImages:
        """Validation or test images."""

    @abstractmethod
    def subclasses(self) -> Sequence[str]:
        """Names of kinds of both classes (species, car models, hair colours)."""

    @abstractmethod
    def subclass_labels(self) -> Sequence[int]:
        """Class of every subclass; only read by the "no LLM" study of Supp. Tab. 13."""

    def word_subjects(self) -> Sequence[str]:
        """Subclasses over which word directions are averaged (paper Eq. 4).

        The paper's runs draw a fixed sample where there are many subclasses, because
        the cost is one prompt per word, frame and subclass.
        """
        return self.subclasses()

    @staticmethod
    def require(path: Path) -> Path:
        """Return ``path`` or explain how to obtain the dataset."""
        if not path.exists():
            message = f"{path} not found; see docs/DATA.md"
            raise DatasetNotFoundError(message)
        return path
