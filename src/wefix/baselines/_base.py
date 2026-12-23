"""Contract of the methods WeFix is compared with."""

from __future__ import annotations

from abc import ABC, abstractmethod
from functools import cached_property
from typing import TYPE_CHECKING, ClassVar

import torch.nn.functional as F

from wefix.benchmarks import SPLIT, ImageLoader

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

    from wefix._pipeline import SettingPipeline
    from wefix.benchmarks import LabelledImages


class BaselineInputs:
    """What a baseline may use on one setting: the model, its texts and its images.

    Embeddings are computed once and kept on the CPU. "Raw" embeddings are not
    normalised, as some methods act before the normalisation.
    """

    def __init__(self, run: SettingPipeline) -> None:
        """Bind the setting."""
        self.run = run
        self.benchmark = run.benchmark
        self._raw: dict[SPLIT, Tensor] = {}
        self._images: dict[SPLIT, LabelledImages] = {}

    @cached_property
    def classifier(self) -> Tensor:
        """Zero-shot classifier shared by all methods, (2, dim)."""
        return self.run.classifier.cpu()

    def images(self, split: SPLIT) -> LabelledImages:
        """Files and labels of a split; labels are for the metrics only."""
        if split not in self._images:
            self._images[split] = self.benchmark.evaluation(split)
        return self._images[split]

    def encode(self, images: LabelledImages) -> Tensor:
        """Raw embeddings of any image list."""
        dataset = images.dataset(self.run.model.transform)
        loader = ImageLoader.make(dataset, workers=self.run.workers)
        return self.run.model.encode_images(loader, unit=False)

    def raw(self, split: SPLIT) -> Tensor:
        """Raw image embeddings of a split."""
        if split not in self._raw:
            self._raw[split] = self.encode(self.images(split))
        return self._raw[split]

    def unit(self, split: SPLIT) -> Tensor:
        """Unit image embeddings of a split."""
        return F.normalize(self.raw(split), dim=-1)

    @cached_property
    def raw_training(self) -> Tensor:
        """Raw embeddings of the benchmark's training images."""
        return self.encode(self.benchmark.training())

    def texts(self, prompts: Sequence[str], *, unit: bool = True) -> Tensor:
        """Text embeddings from the setting's own text encoder."""
        return self.run.model.encode_texts(prompts, unit=unit).cpu()


class BaseBaseline(ABC):
    """One comparison method.

    Class attributes:
        name: Command-line name and results file.
        needs_attribute: Whether the method is told what the shortcut is (upper block of
            Tab. 1).
        tuned: Whether one setting per backbone is chosen on the validation split.
    """

    name: ClassVar[str]
    needs_attribute: ClassVar[bool]
    tuned: ClassVar[bool] = False

    @abstractmethod
    def logits(self, inputs: BaselineInputs, split: SPLIT) -> dict[str, Tensor]:
        """Class similarities of a split for every setting the method considers.

        Untuned methods return a single entry. The order of the entries breaks ties.
        """
