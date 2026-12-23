"""Image lists with class and attribute labels."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, override

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path
    from typing import Any


class SPLIT(StrEnum):
    """Evaluation splits; training images are requested separately."""

    VAL = "val"
    TEST = "test"


@dataclass(frozen=True)
class LabelledImages:
    """Files with labels and spurious attributes, in a fixed order.

    ``attributes`` has one column per spurious attribute. Labels and attributes are
    read by training (labels only) and by the metrics, never by the edit.
    """

    files: tuple[Path, ...]
    labels: Tensor
    attributes: Tensor

    @classmethod
    def from_rows(cls, rows: Iterable[tuple[Path, int, tuple[int, ...]]]) -> LabelledImages:
        """Build from ``(file, label, attributes)`` rows."""
        files, labels, attributes = zip(*rows, strict=True)
        return cls(tuple(files), torch.tensor(labels), torch.tensor(attributes))

    def dataset(self, transform: Callable[[Any], Tensor]) -> ImageDataset:
        """Dataset of transformed images and class labels."""
        return ImageDataset(self.files, self.labels.tolist(), transform)

    def __len__(self) -> int:
        """Number of images."""
        return len(self.files)


class ImageDataset(Dataset[tuple[Tensor, int]]):
    """Transformed RGB images with integer labels."""

    def __init__(
        self,
        files: tuple[Path, ...],
        labels: list[int],
        transform: Callable[[Any], Tensor],
    ) -> None:
        """Keep the file list; images are read on access."""
        self.files, self.labels, self.transform = files, labels, transform

    def __len__(self) -> int:
        """Number of images."""
        return len(self.files)

    @override
    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        """Image and label at ``index``."""
        with Image.open(self.files[index]) as image:
            return self.transform(image.convert("RGB")), self.labels[index]


class ImageLoader:
    """Data loaders in dataset order.

    Workers are forked on Linux: they only decode images, and start much faster than
    with Python 3.14's default, which re-imports the libraries in every worker.
    """

    @staticmethod
    def make(
        dataset: Dataset[tuple[Tensor, int]], batch_size: int = 128, workers: int = 8
    ) -> DataLoader[tuple[Tensor, int]]:
        """Loader without shuffling."""
        fork = workers > 0 and sys.platform == "linux"
        return DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=workers,
            multiprocessing_context="fork" if fork else None,
        )
